import * as T from 'three/webgpu';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// The count of the forms a mesh's vertices have taken, which rises each time a skin bends.
const form = (mesh: T.Mesh) => (mesh.geometry.getAttribute('position') as T.BufferAttribute).version;
// Keep the GPU shadow maps, mesh clones, and WebGPU camera projection out of the sensor scene.
export class GPUView {
  private renderer = new T.WebGPURenderer({ antialias: true, alpha: false });
  readonly canvas = this.renderer.domElement as HTMLCanvasElement;
  private camera = new T.PerspectiveCamera();
  private scene = new T.Scene();
  private meshes = new Map<T.Mesh, T.Mesh>();
  private environment?: T.RenderTarget;
  private present?: () => void;

  get device() {
    return (this.renderer.backend as unknown as { device: GPUDevice }).device;
  }
  async init(lost: (error: unknown) => void) {
    const renderer = this.renderer;
    await renderer.init();
    if (!('isWebGPUBackend' in renderer.backend)) throw new Error('WebGPU unavailable');
    renderer.onDeviceLost = lost;
    this.device.addEventListener(
      'uncapturederror',
      (event) => renderer.onDeviceLost === lost && lost((event as GPUUncapturedErrorEvent).error),
    );
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFShadowMap;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.87;
    this.canvas.className = 'gpu-view';
    this.canvas.hidden = true;
  }

  // WebGPU presents and discards its drawing buffer. Redraw before reading it.
  snapshot() {
    if (this.canvas.hidden || !this.present) return;
    this.present();
    return this.canvas.toDataURL('image/png');
  }

  clear() {
    this.present = undefined;
    for (const mesh of this.meshes.values()) mesh.geometry.dispose();
    this.meshes.clear();
    for (const child of this.scene.children) if (child instanceof T.DirectionalLight) child.shadow.dispose();
    this.scene.clear();
  }

  dispose() {
    this.clear();
    this.canvas.remove();
    this.environment?.dispose();
    this.renderer.onDeviceLost = () => {};
    const release = () => this.renderer.dispose();
    if (this.device) void this.device.queue.onSubmittedWorkDone().then(release, release);
    else release();
  }

  private prepare(source: T.Scene) {
    const scene = this.scene;
    if (this.meshes.size) return;
    this.clear();
    scene.background = source.background;
    source.traverseVisible((node) => {
      if (node instanceof T.Mesh) {
        const mesh = new T.Mesh(node.geometry.clone(), node.material);
        mesh.castShadow = node.castShadow;
        mesh.receiveShadow = node.receiveShadow;
        mesh.matrixAutoUpdate = false;
        mesh.userData.form = form(node);
        this.meshes.set(node, mesh);
        scene.add(mesh);
      } else if (node instanceof T.DirectionalLight) {
        const light = node.clone();
        scene.add(light, light.target);
      } else if (node instanceof T.HemisphereLight) scene.add(node.clone());
    });
    if (!this.environment) {
      const room = new RoomEnvironment();
      const generator = new T.PMREMGenerator(this.renderer);
      this.environment = generator.fromScene(room, 0.04);
      room.dispose();
      generator.dispose();
    }
    scene.environment = this.environment.texture;
    scene.environmentRotation.copy(source.environmentRotation);
    scene.environmentIntensity = source.environmentIntensity;
    scene.fog = source.fog;
  }

  draw(
    source: T.Scene,
    camera: T.PerspectiveCamera,
    width: number,
    height: number,
    overlay: (renderer: T.WebGPURenderer, camera: T.PerspectiveCamera) => void,
  ) {
    this.prepare(source);
    // A skin's vertices change with the frame, and this scene holds a copy of them.
    for (const [node, mesh] of this.meshes) {
      if (!node.userData.skin || mesh.userData.form === form(node)) continue;
      for (const name of ['position', 'normal']) {
        const to = mesh.geometry.getAttribute(name) as T.BufferAttribute;
        (to.array as Float32Array).set(node.geometry.getAttribute(name).array);
        to.needsUpdate = true;
      }
      mesh.userData.form = form(node);
    }
    source.updateMatrixWorld(true);
    for (const [node, mesh] of this.meshes) {
      if (mesh.matrix.equals(node.matrixWorld)) continue;
      mesh.matrix.copy(node.matrixWorld);
      mesh.matrixWorldNeedsUpdate = true;
    }
    this.camera.copy(camera, false);
    this.camera.coordinateSystem = T.WebGPUCoordinateSystem;
    this.camera.updateProjectionMatrix();
    const renderer = this.renderer;
    if (this.canvas.width !== width || this.canvas.height !== height) renderer.setSize(width, height, false);
    const present = () => {
      renderer.render(this.scene, this.camera);
      overlay(renderer, this.camera);
    };
    this.present = present;
    present();
    this.canvas.hidden = false;
  }
}
