import * as T from 'three';

// The decoded maps of the work surface's wood, the CC0 ambientCG Wood095. The files and where they come from are in
// assets/looks.
export interface Wood095 {
  color: HTMLImageElement;
  roughness: HTMLImageElement;
  normal: HTMLImageElement;
}
let wood: Promise<Wood095> | undefined;
// Downloads and decodes the maps once for every view of the page. A view is built from the decoded images, so the
// first frame it draws already shows the wood. A failed download is tried again on the next call.
export function loadWood095(): Promise<Wood095> {
  const image = (name: string) =>
    new T.ImageLoader().loadAsync(`./looks/wood095_${name}.jpg`).catch(() => {
      throw new Error(`Unable to load looks/wood095_${name}.jpg`);
    });
  return (wood ??= Promise.all([image('color'), image('roughness'), image('normal')]).then(
    ([color, roughness, normal]) => ({ color, roughness, normal }),
    (error) => {
      wood = undefined;
      throw error;
    },
  ));
}
// The wood as one view draws it. The view owns the material and its three textures.
function wood095Material({ color, roughness, normal }: Wood095) {
  const map = (image: HTMLImageElement) => {
    const texture = new T.Texture(image);
    texture.wrapS = texture.wrapT = T.RepeatWrapping;
    texture.repeat.set(2, 2);
    texture.anisotropy = 8;
    texture.needsUpdate = true;
    return texture;
  };
  const col = map(color);
  col.colorSpace = T.SRGBColorSpace;
  return new T.MeshStandardMaterial({
    map: col,
    roughnessMap: map(roughness),
    normalMap: map(normal),
    roughness: 0.72,
    metalness: 0.0,
  });
}

// The surfaces a view owns and keeps across scenes, built once per view. The work surface wears its material in
// every camera, the operator's and the policy's alike.
export function studioSurfaces(wood: Wood095) {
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
    table_top: wood095Material(wood),
    floor: new T.MeshStandardMaterial({ map: falloff, roughness: 0.96 }),
  };
}
