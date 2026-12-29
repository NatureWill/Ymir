import * as T from 'three';

// A decorative exterior for the operator view: the N001 shell, its camera visor and the wordmark on its chest.
// Physics and the head camera never see it. The files and where they come from are in assets/housing.
interface Slice {
  offset: number;
  count: number;
}
interface Part {
  name: string;
  material: string;
  vertices: Slice;
  normals: Slice;
  indices: Slice;
  uvs?: Slice;
}
interface Shell {
  parts: Part[];
  data: ArrayBuffer;
  wordmark: HTMLImageElement;
}
// The height of the column's top in the shell's own frame, which has its origin on the floor at the column axis, +X
// forward and +Z up.
export const columnTopM = 0.972;

// Linear color, roughness and metalness of each material the shell's parts name.
const finishes: Record<string, [color: [number, number, number], roughness: number, metalness: number]> = {
  ShellMatteWhite: [[0.7605, 0.7529, 0.7379], 0.44, 0],
  ShellMatteWhiteLogo: [[0.7605, 0.7529, 0.7379], 0.44, 0],
  Gemini336Window: [[0.014, 0.016, 0.024], 0.14, 0.08],
  Gemini336Black: [[0.025, 0.03, 0.042], 0.42, 0.32],
  Gemini336SensorBody: [[0.07, 0.072, 0.09], 0.42, 0.32],
  Gemini336Bolts: [[0.18, 0.21, 0.25], 0.35, 0.6],
  Gemini336Filter: [[0.025, 0.022, 0.048], 0.25, 0.25],
  Gemini336Rim: [[0.22, 0.25, 0.29], 0.32, 0.55],
  Gemini336Glass: [[0.022, 0.075, 0.115], 0.12, 0.15],
  Gemini336Pupil: [[0.008, 0.014, 0.026], 0.12, 0.1],
  Gemini336Projector: [[0.16, 0.28, 0.33], 0.32, 0.4],
  Gemini336Dot: [[0.08, 0.09, 0.12], 0.35, 0.35],
};

async function fetchShell(): Promise<Shell> {
  const file = async (name: string) => {
    const response = await fetch('./housing/' + name);
    if (!response.ok) throw new Error(`Unable to load housing/${name} (${response.status})`);
    return response;
  };
  const [{ parts }, data, wordmark] = await Promise.all([
    file('n001-shell.json').then((r) => r.json() as Promise<{ parts: Part[] }>),
    file('n001-shell.bin').then((r) => r.arrayBuffer()),
    new T.ImageLoader().loadAsync('./housing/n001-chest-logo.png').catch(() => {
      throw new Error('Unable to load housing/n001-chest-logo.png');
    }),
  ]);
  return { parts, data, wordmark };
}
let shell: Promise<Shell> | undefined;
// Downloads the shell once for every view of the page. A failed download is tried again on the next call.
export function loadHousing(): Promise<Shell> {
  return (shell ??= fetchShell().catch((error) => {
    shell = undefined;
    throw error;
  }));
}

// The meshes of one view, which owns their geometries, materials and texture.
export function robotHousing({ parts, data, wordmark }: Shell): T.Group {
  const group = new T.Group();
  const materials = new Map<string, T.MeshStandardMaterial>();
  const material = (name: string) => {
    let made = materials.get(name);
    if (!made) {
      const [color, roughness, metalness] = finishes[name];
      made = new T.MeshStandardMaterial({ color: new T.Color(...color), roughness, metalness });
      if (name === 'ShellMatteWhiteLogo') {
        // The front's coordinates place the unit square on the chest. Clamping carries the image's white edge over
        // the rest of the part.
        made.map = new T.Texture(wordmark);
        made.map.colorSpace = T.SRGBColorSpace;
        made.map.anisotropy = 8;
        made.map.needsUpdate = true;
      }
      materials.set(name, made);
    }
    return made;
  };
  for (const part of parts) {
    const floats = ({ offset, count }: Slice, size: number) =>
      new T.BufferAttribute(new Float32Array(data, offset, count), size);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', floats(part.vertices, 3));
    geometry.setAttribute('normal', floats(part.normals, 3));
    if (part.uvs) geometry.setAttribute('uv', floats(part.uvs, 2));
    geometry.setIndex(new T.BufferAttribute(new Uint32Array(data, part.indices.offset, part.indices.count), 1));
    const mesh = new T.Mesh(geometry, material(part.material));
    mesh.name = part.name;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return group;
}
