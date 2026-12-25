import * as T from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { matrix, shapeMesh, surfaceBuffers, textureMaps } from '../render/mesh';
import type { ObjectPreview } from './protocol';

const THUMB_SIZE = 160;
const BATCH_SIZE = 10;

// Lazily renders studio-lit 3D thumbnails of catalog objects on a single tiny offscreen WebGL canvas.
export class ObjectThumbnailRenderer {
  private renderer?: T.WebGLRenderer;
  private environment?: T.WebGLRenderTarget;
  private scene?: T.Scene;
  private camera?: T.PerspectiveCamera;
  private cache = new Map<string, string>();
  private inFlight = new Map<string, Promise<string | undefined>>();
  private queue: { name: string; resolve: (url?: string) => void }[] = [];
  private flushing = false;

  constructor(private readonly fetchPreviews: (names: string[]) => Promise<ObjectPreview[]>) {}

  get(name: string): string | undefined {
    return this.cache.get(name);
  }

  request(name: string): Promise<string | undefined> {
    const cached = this.cache.get(name);
    if (cached) return Promise.resolve(cached);
    const existing = this.inFlight.get(name);
    if (existing) return existing;
    const promise = new Promise<string | undefined>((resolve) => {
      this.queue.push({ name, resolve });
      void this.flush();
    });
    this.inFlight.set(name, promise);
    return promise;
  }

  private ensureRenderer(): boolean {
    if (this.renderer) return true;
    try {
      const canvas = document.createElement('canvas');
      canvas.width = THUMB_SIZE;
      canvas.height = THUMB_SIZE;
      const renderer = new T.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
        powerPreference: 'default',
      });
      renderer.setPixelRatio(1);
      renderer.setSize(THUMB_SIZE, THUMB_SIZE, false);
      renderer.toneMapping = T.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 0.96;

      const scene = new T.Scene();
      const room = new RoomEnvironment();
      const pmrem = new T.PMREMGenerator(renderer);
      const env = pmrem.fromScene(room, 0.04);
      scene.environment = env.texture;
      room.dispose();
      pmrem.dispose();

      const key = new T.DirectionalLight(0xfffcf5, 1.55);
      key.position.set(1.6, 1.4, 2.2);
      const fill = new T.DirectionalLight(0xeef4ff, 0.55);
      fill.position.set(-1.4, -0.9, 1.1);
      const sky = new T.HemisphereLight(0xf6f8fc, 0x9aa2ab, 0.65);
      scene.add(sky, key, fill);

      const camera = new T.PerspectiveCamera(32, 1, 0.002, 20);
      camera.up.set(0, 0, 1);

      this.renderer = renderer;
      this.environment = env;
      this.scene = scene;
      this.camera = camera;
      return true;
    } catch {
      return false;
    }
  }

  private renderOne(preview: ObjectPreview): string | undefined {
    if (!preview.shapes.length || !this.ensureRenderer()) return undefined;
    const renderer = this.renderer!;
    const scene = this.scene!;
    const camera = this.camera!;

    const group = new T.Group();
    const buffers = surfaceBuffers(preview);
    const materials = new Map<string, T.Material>();
    const maps = textureMaps(preview);
    const meshes: T.Mesh[] = [];

    try {
      preview.shapes.forEach((shape, i) => {
        const mesh = shapeMesh(shape, buffers, materials, maps, false);
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        matrix(mesh.matrix, preview.poses, i * 12);
        mesh.matrixWorldNeedsUpdate = true;
        group.add(mesh);
        meshes.push(mesh);
      });
      scene.add(group);
      group.updateMatrixWorld(true);

      const box = new T.Box3().setFromObject(group);
      if (box.isEmpty()) return undefined;
      const center = new T.Vector3();
      const size = new T.Vector3();
      box.getCenter(center);
      box.getSize(size);
      const radius = Math.max(0.015, size.length() * 0.5);

      // Isometric 3/4 view looking slightly down at the object's front-right face.
      const dir = new T.Vector3(1.35, -1.05, 0.92).normalize();
      const halfFov = T.MathUtils.degToRad(camera.fov * 0.5);
      const dist = (radius / Math.sin(halfFov)) * 1.12;
      camera.position.copy(center).addScaledVector(dir, dist);
      camera.near = Math.max(0.001, dist - radius * 3);
      camera.far = dist + radius * 4;
      camera.lookAt(center);
      camera.updateProjectionMatrix();

      renderer.setClearColor(0x000000, 0);
      renderer.clear();
      renderer.render(scene, camera);
      return renderer.domElement.toDataURL('image/png');
    } catch {
      return undefined;
    } finally {
      scene.remove(group);
      for (const mesh of meshes) {
        mesh.geometry.dispose();
      }
      for (const mat of materials.values()) {
        mat.dispose();
      }
      for (const tex of maps.values()) {
        tex.dispose();
      }
    }
  }

  private async flush() {
    if (this.flushing) return;
    this.flushing = true;
    try {
      while (this.queue.length > 0) {
        const batch = this.queue.splice(0, BATCH_SIZE);
        const names = batch.map((b) => b.name);
        try {
          const previews = await this.fetchPreviews(names);
          const byName = new Map(previews.map((p) => [p.name, p]));
          for (const item of batch) {
            const preview = byName.get(item.name);
            const url = preview ? this.renderOne(preview) : undefined;
            if (url) this.cache.set(item.name, url);
            this.inFlight.delete(item.name);
            item.resolve(url);
          }
        } catch {
          for (const item of batch) {
            this.inFlight.delete(item.name);
            item.resolve(undefined);
          }
        }
      }
    } finally {
      this.flushing = false;
    }
  }

  dispose() {
    this.environment?.dispose();
    this.renderer?.dispose();
    this.renderer = undefined;
    this.environment = undefined;
    this.scene = undefined;
    this.camera = undefined;
  }
}
