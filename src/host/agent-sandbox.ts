import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { buildOpenAIProviderModel, type VlmModelEntry } from '../vlm/config';

export type SandboxKind = 'seatbelt' | 'bwrap' | 'unsupported';

export type SandboxModelSpec = VlmModelEntry;

export interface SandboxLaunchOptions {
  sessionId: string;
  serverPort: number;
  bridgeId: string;
  bridgeToken: string;
  repoRoots: string[];
  workspaceDir?: string;
  modelId: string;
  models?: SandboxModelSpec[];
  extensionPath: string;
  piCliPath: string;
}

export interface SandboxSession {
  kind: Exclude<SandboxKind, 'unsupported'>;
  command: string[];
  cwd: string;
  env: Record<string, string>;
  workspaceDir: string;
  metaDir: string;
  piAgentDir: string;
  repoRoot: string;
  writeModelsConfig(modelId: string, models?: SandboxModelSpec[]): void;
  cleanup(): void;
}

function escapeSeatbelt(value: string): string {
  return value.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function safeRealpath(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return resolve(path);
  }
}

export function detectSandboxKind(): SandboxKind {
  if (process.platform === 'darwin' && existsSync('/usr/bin/sandbox-exec')) return 'seatbelt';
  if (process.platform === 'linux' && Bun.which('bwrap')) return 'bwrap';
  return 'unsupported';
}

function buildYmirLightTheme() {
  return {
    name: 'ymir-light',
    vars: {
      ink: '#171717',
      muted: '#737373',
      dim: '#a3a3a3',
      border: '#d4d4d4',
      borderSoft: '#e5e5e5',
      teal: '#0f766e',
      blue: '#1d4ed8',
      green: '#17794a',
      red: '#b42318',
      yellow: '#8a5300',
      purple: '#6d28d9',
      selectedBg: '#dce3ec',
      userMsgBg: '#eceff3',
      toolPendingBg: '#f0f4f8',
      toolSuccessBg: '#e9f6ef',
      toolErrorBg: '#fceceb',
      customMsgBg: '#f3effb',
    },
    colors: {
      accent: 'ink',
      border: 'border',
      borderAccent: 'ink',
      borderMuted: 'borderSoft',
      success: 'green',
      error: 'red',
      warning: 'yellow',
      muted: 'muted',
      dim: 'dim',
      text: 'ink',
      thinkingText: 'muted',

      selectedBg: 'selectedBg',
      userMessageBg: 'userMsgBg',
      userMessageText: 'ink',
      customMessageBg: 'customMsgBg',
      customMessageText: 'ink',
      customMessageLabel: 'purple',
      toolPendingBg: 'toolPendingBg',
      toolSuccessBg: 'toolSuccessBg',
      toolErrorBg: 'toolErrorBg',
      toolTitle: 'ink',
      toolOutput: 'muted',

      mdHeading: 'ink',
      mdLink: 'blue',
      mdLinkUrl: 'muted',
      mdCode: 'teal',
      mdCodeBlock: 'ink',
      mdCodeBlockBorder: 'border',
      mdQuote: 'muted',
      mdQuoteBorder: 'border',
      mdHr: 'borderSoft',
      mdListBullet: 'muted',

      toolDiffAdded: 'green',
      toolDiffRemoved: 'red',
      toolDiffContext: 'muted',

      syntaxComment: '#737373',
      syntaxKeyword: '#1d4ed8',
      syntaxFunction: '#8a5300',
      syntaxVariable: '#171717',
      syntaxString: '#17794a',
      syntaxNumber: '#0f766e',
      syntaxType: '#6d28d9',
      syntaxOperator: '#171717',
      syntaxPunctuation: '#525252',

      thinkingOff: 'dim',
      thinkingMinimal: 'muted',
      thinkingLow: 'blue',
      thinkingMedium: 'teal',
      thinkingHigh: 'purple',
      thinkingXhigh: 'purple',

      bashMode: 'green',
    },
  };
}

function buildModelsJson(proxyBaseUrl: string, modelId: string, models?: SandboxModelSpec[]) {
  const seen = new Set<string>();
  const entries: SandboxModelSpec[] = [];
  const pushModel = (m: SandboxModelSpec) => {
    const id = m.id.trim();
    if (!id || seen.has(id)) return;
    seen.add(id);
    entries.push({ ...m, id, name: m.name?.trim() || id });
  };
  const activeId = modelId.trim();
  const activeMatch = activeId ? (models ?? []).find((m) => m.id.trim() === activeId) : undefined;
  if (activeMatch) pushModel(activeMatch);
  else if (activeId) pushModel({ id: activeId });
  for (const m of models ?? []) pushModel(m);
  if (entries.length === 0) pushModel({ id: 'default', name: 'Ymir VLM' });

  return {
    providers: {
      'ymir-vlm': {
        name: 'Ymir VLM',
        baseUrl: proxyBaseUrl,
        apiKey: 'YMIR_BRIDGE_TOKEN',
        api: 'openai-completions',
        models: entries.map((m) => buildOpenAIProviderModel(m)),
      },
    },
  };
}

function buildSeatbeltProfile(opts: {
  readRoots: string[];
  writeRoots: string[];
  serverPort: number;
}): string {
  const readClauses = opts.readRoots.map((p) => `  (subpath "${escapeSeatbelt(p)}")`).join('\n');
  const writeClauses = opts.writeRoots.map((p) => `  (subpath "${escapeSeatbelt(p)}")`).join('\n');

  return `(version 1)
(deny default)
(allow process-exec* process-fork)
(allow process-info* (target same-sandbox))
(allow signal (target same-sandbox))
(allow sysctl-read mach-lookup ipc-posix-shm* pseudo-tty)
(allow file-read*
  (subpath "/usr")
  (subpath "/bin")
  (subpath "/sbin")
  (subpath "/System")
  (subpath "/Library")
  (subpath "/opt")
  (subpath "/private/var/db")
  (subpath "/private/etc")
  (subpath "/etc")
  (subpath "/dev")
  (literal "/")
  (literal "/private")
  (literal "/private/var")
  (literal "/private/tmp")
  (literal "/tmp")
  (literal "/var")
${readClauses}
)
(allow file-read-metadata)
(allow file-write*
${writeClauses}
  (literal "/dev/null")
  (literal "/dev/zero")
  (literal "/dev/tty")
  (literal "/dev/ptmx")
  (regex #"^/dev/ttys[0-9]+$")
)
(allow file-ioctl
  (literal "/dev/tty")
  (literal "/dev/ptmx")
  (regex #"^/dev/ttys[0-9]+$")
)
(allow network-outbound (remote ip "localhost:${opts.serverPort}"))
`;
}

// Create an OS-sandboxed Pi execution layout:
// - Host repositories are strictly read-only.
// - Only the dedicated agent workspace, isolated HOME/PI_CODING_AGENT_DIR, and sandbox TMPDIR are writable.
// - Outbound network is restricted to loopback on the Ymir host server port (zero real API keys in sandbox).
export function createSandboxSession(opts: SandboxLaunchOptions): SandboxSession {
  const kind = detectSandboxKind();
  if (kind === 'unsupported') {
    throw new Error(
      process.platform === 'linux'
        ? 'Sandboxed Pi agent requires bubblewrap (`bwrap`) on Linux.'
        : `Sandboxed Pi agent is not supported on platform ${process.platform}.`,
    );
  }

  const repoRoots = [...new Set(opts.repoRoots.map((r) => safeRealpath(r)).filter((r) => existsSync(r)))];
  const primaryRepoRoot = repoRoots[0] ?? safeRealpath(process.cwd());
  const bunBin = safeRealpath(process.execPath);
  const bunDir = dirname(bunBin);

  const metaDir = safeRealpath(mkdtempSync(join(tmpdir(), `ymir-agent-meta-${opts.sessionId}-`)));
  const homeDir = join(metaDir, 'home');
  const tmpDir = join(metaDir, 'tmp');
  const piAgentDir = join(homeDir, '.pi');
  const workspaceDir = opts.workspaceDir
    ? resolve(opts.workspaceDir)
    : resolve(primaryRepoRoot, 'artifacts', 'agent-workspace', opts.sessionId);

  const themesDir = join(piAgentDir, 'themes');
  mkdirSync(workspaceDir, { recursive: true });
  mkdirSync(themesDir, { recursive: true });
  mkdirSync(tmpDir, { recursive: true });
  writeFileSync(join(themesDir, 'ymir-light.json'), JSON.stringify(buildYmirLightTheme(), null, 2) + '\n', 'utf8');

  const resolvedWorkspace = safeRealpath(workspaceDir);

  // Provide a convenient read-only symlink `repo` inside the agent workspace pointing to the active repo.
  const repoLink = join(resolvedWorkspace, 'repo');
  if (!existsSync(repoLink)) {
    try {
      symlinkSync(primaryRepoRoot, repoLink);
    } catch {
      /* ignore if symlink cannot be created */
    }
  }

  const teleopUrl = `http://127.0.0.1:${opts.serverPort}/agent/teleop/${opts.bridgeId}`;
  const vlmProxyUrl = `http://127.0.0.1:${opts.serverPort}/agent/vlm/${opts.bridgeId}/v1`;
  const effectiveModelId = opts.modelId.trim() || 'default';

  const writeModelsConfig = (modelId: string, models?: SandboxModelSpec[]) => {
    const active = modelId.trim() || 'default';
    writeFileSync(
      join(piAgentDir, 'models.json'),
      JSON.stringify(buildModelsJson(vlmProxyUrl, active, models), null, 2) + '\n',
      'utf8',
    );
    writeFileSync(
      join(piAgentDir, 'settings.json'),
      JSON.stringify(
        {
          theme: 'ymir-light',
          defaultProvider: 'ymir-vlm',
          defaultModel: active,
          defaultThinkingLevel: 'off',
          quietStartup: true,
          collapseChangelog: true,
          editorPaddingX: 1,
          enableInstallTelemetry: false,
          terminal: { showImages: false },
        },
        null,
        2,
      ) + '\n',
      'utf8',
    );
  };
  writeModelsConfig(effectiveModelId, opts.models);

  // Build minimal allowlisted PATH so standard CLI tools + bun work without leaking host secrets.
  const safePathParts = [bunDir, '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin'];
  const env: Record<string, string> = {
    PATH: [...new Set(safePathParts)].join(':'),
    HOME: homeDir,
    TMPDIR: tmpDir,
    PI_CODING_AGENT_DIR: piAgentDir,
    TERM: 'xterm-256color',
    COLORTERM: 'truecolor',
    LANG: process.env.LANG || 'en_US.UTF-8',
    YMIR_TELEOP_URL: teleopUrl,
    YMIR_VLM_PROXY_URL: vlmProxyUrl,
    YMIR_VLM_MODEL: effectiveModelId,
    YMIR_BRIDGE_TOKEN: opts.bridgeToken,
    YMIR_REPO_ROOT: primaryRepoRoot,
    YMIR_WORKSPACE_DIR: resolvedWorkspace,
  };

  const innerCmd = [
    bunBin,
    safeRealpath(opts.piCliPath),
    '--offline',
    '--provider',
    'ymir-vlm',
    '--model',
    effectiveModelId,
    '-e',
    safeRealpath(opts.extensionPath),
  ];

  let command: string[];
  if (kind === 'seatbelt') {
    const readRoots = [
      ...repoRoots,
      resolvedWorkspace,
      homeDir,
      tmpDir,
      bunDir,
    ];
    // If bun lives under ~/.bun/bin, allow reading ~/.bun without exposing the rest of $HOME.
    const realHome = safeRealpath(homedir());
    if (bunBin.startsWith(join(realHome, '.bun') + '/')) {
      readRoots.push(join(realHome, '.bun'));
    }
    const profilePath = join(metaDir, 'sandbox.sb');
    writeFileSync(
      profilePath,
      buildSeatbeltProfile({
        readRoots: [...new Set(readRoots)],
        writeRoots: [resolvedWorkspace, homeDir, tmpDir],
        serverPort: opts.serverPort,
      }),
      'utf8',
    );
    command = ['/usr/bin/sandbox-exec', '-f', profilePath, ...innerCmd];
  } else {
    // Linux bubblewrap: read-only root filesystem, masked host $HOME, writable workspace/home/tmp only.
    const realHome = safeRealpath(homedir());
    const bwrapBin = Bun.which('bwrap')!;
    const args: string[] = [
      bwrapBin,
      '--ro-bind',
      '/',
      '/',
      '--dev',
      '/dev',
      '--proc',
      '/proc',
      '--tmpfs',
      realHome,
      '--tmpfs',
      '/tmp',
    ];
    // If bun lives under host $HOME (e.g. ~/.bun/bin on CI), re-expose it read-only after masking $HOME.
    if (bunBin.startsWith(realHome + '/')) {
      const bunRoot = bunBin.startsWith(join(realHome, '.bun') + '/') ? join(realHome, '.bun') : bunDir;
      args.push('--ro-bind', bunRoot, bunRoot);
    }
    for (const r of repoRoots) {
      args.push('--ro-bind', r, r);
    }
    args.push(
      '--bind',
      resolvedWorkspace,
      resolvedWorkspace,
      '--bind',
      homeDir,
      homeDir,
      '--bind',
      tmpDir,
      tmpDir,
      '--chdir',
      resolvedWorkspace,
      '--',
      ...innerCmd,
    );
    command = args;
  }

  const cleanup = () => {
    try {
      rmSync(metaDir, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
    // Remove workspace directory only if it is completely empty (aside from our `repo` symlink).
    try {
      const entries = readdirSync(resolvedWorkspace).filter((name) => name !== 'repo');
      if (entries.length === 0) {
        rmSync(resolvedWorkspace, { recursive: true, force: true });
      }
    } catch {
      /* ignore */
    }
  };

  return {
    kind,
    command,
    cwd: resolvedWorkspace,
    env,
    workspaceDir: resolvedWorkspace,
    metaDir,
    piAgentDir,
    repoRoot: primaryRepoRoot,
    writeModelsConfig,
    cleanup,
  };
}
