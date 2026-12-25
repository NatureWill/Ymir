import * as T from 'three';

// Shared operator finishes, built once per view.
export function studioSurfaces() {
  const floor = document.createElement('canvas');
  floor.width = floor.height = 512;
  const ctx = floor.getContext('2d')!;
  const light = ctx.createRadialGradient(256, 256, 0, 256, 256, 128);
  light.addColorStop(0, '#75808a');
  light.addColorStop(0.45, '#4c5864');
  light.addColorStop(1, '#354352');
  ctx.fillStyle = light;
  ctx.fillRect(0, 0, 512, 512);
  const falloff = new T.CanvasTexture(floor);
  falloff.colorSpace = T.SRGBColorSpace;

  return {
    table_top: new T.MeshStandardMaterial({ map: ashTexture(), roughness: 0.51 }),
    floor: new T.MeshStandardMaterial({ map: falloff, roughness: 0.96 }),
  };
}

export function ashTexture() {
  const width = 1024,
    height = 512;
  const pixels = new Uint8ClampedArray(width * height * 4);
  let seed = 713;
  function noise() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296 - 0.5;
  }
  // Bend growth rings and finer fibres together. Interpolate the fibres so a
  // shallow camera angle does not turn them into broken lines.
  const grain = Float32Array.from({ length: width + 64 }, noise);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const u = 32 + x + 7 * Math.sin(x / 47 + y / 96) + 2 * Math.sin(x / 19 - y / 52);
      const k = Math.floor(u);
      const fibre = T.MathUtils.lerp(grain[k], grain[k + 1], u - k);
      const ring = Math.sin(u * 0.27 + 3 * Math.sin(u / 16) + fibre * 0.35);
      const v = fibre * 11 + noise() * 10 - 8 * ring ** 8 + 4 * Math.sin(u / 31);
      const i = (y * width + x) * 4;
      pixels[i] = 175 + v;
      pixels[i + 1] = 149 + v;
      pixels[i + 2] = 118 + v;
      pixels[i + 3] = 255;
    }
  }
  const texture = new T.DataTexture(new Uint8Array(pixels.buffer), width, height);
  texture.colorSpace = T.SRGBColorSpace;
  texture.flipY = true;
  texture.generateMipmaps = true;
  texture.magFilter = T.LinearFilter;
  texture.minFilter = T.LinearMipmapLinearFilter;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}
