import * as T from 'three';

// The decoded maps of a look of the work surface: its base color, roughness and normal images. A workcell profile
// names the look, and its files and where they come from are in the `looks` directory the build serves.
export interface TableLook {
  color: HTMLImageElement;
  roughness: HTMLImageElement;
  normal: HTMLImageElement;
}
const looks = new Map<string, Promise<TableLook>>();
// Downloads and decodes the maps of a look once for every view of the page. A view is built from the decoded images,
// so the first frame it draws already shows the look. A failed download is tried again on the next call.
export function loadTableLook(name: string): Promise<TableLook> {
  const image = (map: string) =>
    new T.ImageLoader().loadAsync(`./looks/${name}_${map}.jpg`).catch(() => {
      throw new Error(`Unable to load looks/${name}_${map}.jpg`);
    });
  let look = looks.get(name);
  if (!look) {
    look = Promise.all([image('color'), image('roughness'), image('normal')]).then(
      ([color, roughness, normal]) => ({ color, roughness, normal }),
      (error) => {
        looks.delete(name);
        throw error;
      },
    );
    looks.set(name, look);
  }
  return look;
}
// The look as one view draws it. The view owns the material and its three textures.
function tableMaterial({ color, roughness, normal }: TableLook) {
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

// The surfaces a view owns and keeps across scenes, built once per view. The work surface wears the look's material
// in every camera, the operator's and the policy's alike, and keeps its own color where the profile names no look.
export function studioSurfaces(look?: TableLook) {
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
    ...(look && { table_top: tableMaterial(look) }),
    floor: new T.MeshStandardMaterial({ map: falloff, roughness: 0.96 }),
  };
}
