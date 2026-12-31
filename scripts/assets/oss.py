"""Downloads of pinned asset files: Aliyun OSS access and signing, mirrors, and the content-addressed cache."""

import hmac
import io
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path


def check_digest(content, file, origin):
    """Refuse a source file whose content differs from the digest the catalog pins."""
    actual = sha256(content).hexdigest()
    if actual != file["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {file['url']} in {origin}: "
            f"expected {file['sha256']}, found {actual}"
        )


OSS_HOST_RE = re.compile(r"^([a-z0-9][a-z0-9-]{1,61}[a-z0-9])\.oss-([a-z0-9-]+?)(-internal)?\.aliyuncs\.com$")


def oss_endpoint_info(url):
    """Parse an Aliyun OSS virtual-hosted URL into (request_url, bucket, region_id, host), applying optional
    intranet endpoint rewriting when `YMIR_OSS_USE_INTERNAL=1` or `YMIR_OSS_INTERNAL_REGION` matches."""
    parsed = urllib.parse.urlsplit(url)
    match = OSS_HOST_RE.fullmatch((parsed.hostname or "").lower())
    if not match:
        return None
    bucket, region_id, internal = match.groups()
    host = parsed.netloc
    internal_region = os.environ.get("YMIR_OSS_INTERNAL_REGION", "").strip().lower()
    use_internal = os.environ.get("YMIR_OSS_USE_INTERNAL") == "1" or (
        internal_region and internal_region == region_id
    )
    if use_internal and not internal:
        new_host = f"{bucket}.oss-{region_id}-internal.aliyuncs.com"
        host = f"{new_host}:{parsed.port}" if parsed.port else new_host
        url = urllib.parse.urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))
    return url, bucket, region_id, host


def oss_credentials():
    """Aliyun OSS credentials from environment variables (`YMIR_OSS_*` or `OSS_*`), falling back to the active
    `aliyun` CLI profile (`~/.aliyun/config.json`) unless `YMIR_OSS_NO_CLI_CONFIG=1`."""
    for ak_key, sk_key, token_key in (
        ("YMIR_OSS_ACCESS_KEY_ID", "YMIR_OSS_ACCESS_KEY_SECRET", "YMIR_OSS_SECURITY_TOKEN"),
        ("OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET", "OSS_SECURITY_TOKEN"),
    ):
        ak = os.environ.get(ak_key, "").strip()
        sk = os.environ.get(sk_key, "").strip()
        if ak and sk:
            token = os.environ.get(token_key, "").strip() or None
            return ak, sk, token
    if os.environ.get("YMIR_OSS_NO_CLI_CONFIG") == "1":
        return None
    config_path = Path.home() / ".aliyun" / "config.json"
    if not config_path.is_file():
        return None
    try:
        cfg = json.loads(config_path.read_text())
        current = cfg.get("current")
        profile = next((p for p in cfg.get("profiles", []) if p.get("name") == current), None)
        if profile and profile.get("mode") == "AK":
            ak = (profile.get("access_key_id") or "").strip()
            sk = (profile.get("access_key_secret") or "").strip()
            token = (profile.get("sts_token") or "").strip() or None
            if ak and sk:
                return ak, sk, token
    except (OSError, ValueError):
        return None
    return None


def sign_oss_v4(url, bucket, region_id, host, method="GET", headers=None, credentials=None, now=None):
    """Build Aliyun OSS V4 (`OSS4-HMAC-SHA256`) signed headers for `GET`/`HEAD` requests."""
    ak, sk, token = credentials
    moment = now or datetime.now(timezone.utc)
    date_stamp = moment.strftime("%Y%m%d")
    amz_date = moment.strftime("%Y%m%dT%H%M%SZ")
    payload_hash = "UNSIGNED-PAYLOAD"

    parsed = urllib.parse.urlsplit(url)
    # CanonicalURI includes `/{bucket}` before the object path, with each segment percent-encoded.
    raw_path = urllib.parse.unquote(parsed.path or "/")
    canonical_uri = f"/{bucket}" + urllib.parse.quote(raw_path if raw_path.startswith("/") else "/" + raw_path, safe="/")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(v, safe='')}"
        for k, v in sorted(query_pairs)
    )

    out_headers = dict(headers or {})
    out_headers["x-oss-content-sha256"] = payload_hash
    out_headers["x-oss-date"] = amz_date
    if token:
        out_headers["x-oss-security-token"] = token

    signed_map = {"host": host}
    for k, v in out_headers.items():
        lk = k.lower()
        if lk in ("content-type", "content-md5") or lk.startswith("x-oss-"):
            signed_map[lk] = str(v).strip()
    canonical_headers = "".join(f"{k}:{signed_map[k]}\n" for k in sorted(signed_map))
    additional_headers = "host"
    canonical_request = "\n".join(
        [method.upper(), canonical_uri, canonical_query, canonical_headers, additional_headers, payload_hash]
    )

    scope = f"{date_stamp}/{region_id}/oss/aliyun_v4_request"
    string_to_sign = "\n".join(
        ["OSS4-HMAC-SHA256", amz_date, scope, sha256(canonical_request.encode("utf-8")).hexdigest()]
    )

    def _hmac(key, msg):
        return hmac.new(key, msg.encode("utf-8"), sha256).digest()

    k_date = _hmac(("aliyun_v4" + sk).encode("utf-8"), date_stamp)
    k_region = _hmac(k_date, region_id)
    k_service = _hmac(k_region, "oss")
    k_signing = _hmac(k_service, "aliyun_v4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), sha256).hexdigest()

    out_headers["Authorization"] = (
        f"OSS4-HMAC-SHA256 Credential={ak}/{scope},AdditionalHeaders={additional_headers},Signature={signature}"
    )
    return out_headers


def urlopen_asset(url, method="GET", headers=None, timeout=300):
    """Open a pinned asset URL. For Aliyun OSS hosts, try anonymous access first (supporting public buckets and
    cross-account public objects); on HTTP 403 retry with Aliyun OSS V4 signing when credentials are available."""
    oss = oss_endpoint_info(url)
    target_url = oss[0] if oss else url
    req_headers = dict(headers or {})
    try:
        return urllib.request.urlopen(
            urllib.request.Request(target_url, headers=req_headers, method=method), timeout=timeout
        )
    except urllib.error.HTTPError as err:
        if err.code != 403 or not oss:
            raise
        creds = oss_credentials()
        if not creds:
            raise RuntimeError(
                f"HTTP 403 downloading private OSS asset {url}: set YMIR_OSS_ACCESS_KEY_ID and "
                "YMIR_OSS_ACCESS_KEY_SECRET (or configure aliyun CLI)."
            ) from err
        _, bucket, region_id, host = oss
        signed_headers = sign_oss_v4(target_url, bucket, region_id, host, method=method, headers=req_headers, credentials=creds)
        return urllib.request.urlopen(
            urllib.request.Request(target_url, headers=signed_headers, method=method), timeout=timeout
        )


class RemoteFile(io.RawIOBase):
    """A file at a URL, read by HTTP range requests, so that one member of a zip archive downloads alone."""

    def __init__(self, url):
        super().__init__()
        with urlopen_asset(url, method="HEAD", timeout=60) as response:
            self.url, self.size = response.geturl(), int(response.headers["Content-Length"])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (offset, self.position + offset, self.size + offset)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        span = f"bytes={self.position}-{self.position + count - 1}"
        for attempt in range(3):
            try:
                with urlopen_asset(self.url, headers={"Range": span}, timeout=300) as response:
                    if response.status != 206:
                        raise ValueError(f"{self.url} does not serve byte ranges")
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def mirror_url_for(file):
    """When `YMIR_ASSET_MIRROR` is set to a content-addressed base URL (such as
    `https://example-bucket.oss-cn-beijing.aliyuncs.com/ymir/cache`), return `<mirror>/<sha256>` unless the pinned
    URL already sits on the same host."""
    mirror = os.environ.get("YMIR_ASSET_MIRROR", "").strip().rstrip("/")
    if not mirror:
        return None
    mirror_host = urllib.parse.urlsplit(mirror).hostname
    file_host = urllib.parse.urlsplit(file["url"]).hostname
    if mirror_host and file_host and mirror_host.lower() == file_host.lower():
        return None
    return f"{mirror}/{file['sha256']}"


def fetch(file, cache):
    """A pinned source file, downloaded into the content-addressed cache on first use. When `YMIR_ASSET_MIRROR` is
    set, tries `<mirror>/<sha256>` first (falling back to the upstream URL on 404). Otherwise a zip member is read
    from the remote archive by byte ranges, and its own digest is checked."""
    path = cache / file["sha256"]
    if not path.is_file():
        content = None
        mirrored = mirror_url_for(file)
        if mirrored:
            try:
                print(f"Downloading {mirrored} (mirror for {file['url']})", file=sys.stderr)
                with urlopen_asset(mirrored, timeout=300) as response:
                    content = response.read()
                check_digest(content, file, "the mirror")
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
                content = None
        if content is None:
            member = file.get("member")
            print(f"Downloading {file['url']}" + (f" member {member}" if member else ""), file=sys.stderr)
            if member:
                with zipfile.ZipFile(io.BufferedReader(RemoteFile(file["url"]), 1 << 20)) as archive:
                    content = archive.read(member)
            else:
                with urlopen_asset(file["url"], timeout=300) as response:
                    content = response.read()
            check_digest(content, file, "the download")
        cache.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        staged.write_bytes(content)
        os.replace(staged, path)
    content = path.read_bytes()
    check_digest(content, file, str(path))
    return content
