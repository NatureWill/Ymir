import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { surfaceBuffers, textureMaps, shapeMesh, skinMesh, poseSkin, matrix } from '../render/mesh';
import { skinPieces } from '../render/skin';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { environmentOf, type Vec3, type Workcell } from '../sim/contract';
import type { Frame, Geometry, HandPreview, SceneGeometry, Shape } from './protocol';
import type { GPUView } from './gpu-view';
import { TeleopOverlay, type GizmoHit, type OverlayDensity } from './teleop-overlay';
import { SceneBuilderOverlay, type SceneRingState } from './scene-overlay';
import type { TeleopSide, TeleopState, TeleopTargetSide } from '../task/teleop';
import { isViewportRenderer, type ViewportRenderer } from './viewport';
import { studioSurfaces, type Wood095 } from '../render/studio';
import { columnTopM, loadHousing, robotHousing } from './robot-housing';
import type { ExposeOptions } from '../policy/natura-1/run';

// Calibrated head FOV and eye-in-hand wrist cameras for Real-Robot URDF `nominal@0.40m` T-Canvas 448×384,
// expressed as row-major 4x4 OpenGL/Three.js transforms in AR5-5 link7 frame (+X right, +Y up, -Z forward).
const NOMINAL_V16_HEAD_FOV_Y_DEG = (2 * Math.atan(486 / (2 * 466.6)) * 180) / Math.PI;
const NOMINAL_V16_WRIST_CAMERAS: readonly {
  local: T.Matrix4;
  fovYDeg: number;
  tanHalfX: number;
  tanHalfY: number;
}[] = [
  {
    local: new T.Matrix4().set(
      -0.7311204539167484,
      -0.6688108629300953,
      -0.1347401628738397,
      -0.04074056906676415,
      -0.6817436836070958,
      0.7085948560934672,
      0.18198593291709822,
      0.040987105898664965,
      -0.02623798251382416,
      0.22491189284824326,
      -0.9740257741605324,
      0.11210981053453802,
      0,
      0,
      0,
      1,
    ),
    fovYDeg: (2 * Math.atan(486 / (2 * 308.8247)) * 180) / Math.PI,
    tanHalfX: 864 / (2 * 309.0339),
    tanHalfY: 486 / (2 * 308.8247),
  },
  {
    local: new T.Matrix4().set(
      0.7247596360179491,
      -0.669874633522951,
      -0.1612186259760998,
      -0.04406223182919909,
      -0.6878394173004625,
      -0.71703699491277,
      -0.11284894299116933,
      -0.04227175183449799,
      -0.04000507476420649,
      0.19268088459667185,
      -0.9804456490311709,
      0.11370040254209843,
      0,
      0,
      0,
      1,
    ),
    fovYDeg: (2 * Math.atan(486 / (2 * 313.5252)) * 180) / Math.PI,
    tanHalfX: 864 / (2 * 313.4803),
    tanHalfY: 486 / (2 * 313.5252),
  },
];
const NATURA1_WRIST_ASPECT = 864 / 486;
const NATURA1_HEAD_FITTED_HEIGHT = 252; // fit_pad(864x486 -> 448x256): 486 * 448 // 864 = 252, y_pad = 2
const NATURA1_HEAD_PAD_Y = 2;
const TCANVAS_WIDTH = 448;
const TCANVAS_HEIGHT = 384;
const TCANVAS_WRIST_WIDTH = 224;
const TCANVAS_WRIST_FITTED_HEIGHT = 126; // fit_pad(864x486 -> 224x128): 486 * 224 // 864 = 126, y_pad = 1
const TCANVAS_WRIST_PAD_Y = 1;

export type ViewMode = 'orbit' | 'head';
export type CameraPreset = 'iso' | 'top' | 'front' | 'side';
export type ViewportInsets = { left: number; right: number };
// While poses or the viewpoint change, the operator view caps its resolution and skips ambient occlusion.
// A full-quality frame follows once they hold still. Sensor exposures and captures always render in full.
const movingPixels = 4e6,
  settleMs = 200,
  poseTolerance = 1e-5;
function differs(a: Float64Array, b: Float64Array) {
  if (a.length !== b.length) return true;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > poseTolerance) return true;
  return false;
}
// The command ghost fades in as a link's commanded pose leaves its measured one.
const ghostColor = 0xe0562f,
  ghostOpacity = 0.4,
  ghostFromM = 0.002,
  ghostFullM = 0.016;
// Laying down the ghost's depth first leaves one translucent layer where its links overlap.
const ghostDepth = new T.MeshBasicMaterial({ colorWrite: false });
export class WorkcellView {
  private renderer: T.WebGLRenderer;
  private choice: ViewportRenderer = 'webgl';
  private gpu?: GPUView;
  private starting = false;
  private unavailable = false;
  private disposed = false;
  status: 'webgl' | 'webgpu' | 'gpuLoading' | 'gpuFallback' = 'webgl';
  onRendererChange?: () => void;
  private sun = new T.DirectionalLight(0xfffcf7);
  private fill = new T.DirectionalLight(0xe8f4ff);
  private sky = new T.HemisphereLight(0xffffff, 0xb0b0b0);
  private background = new T.Color();
  private fog = new T.Fog(0, 5, 14);
  private studio: ReturnType<typeof studioSurfaces>;
  private finishes: { mesh: T.Mesh; sensor: T.Material; operator: T.Material }[] = [];
  private composer: EffectComposer;
  private renderPass: RenderPass;
  private occlusion: GTAOPass;
  private output = new OutputPass();
  private sizeKey = '';
  private scene = new T.Scene();
  private orbit = new T.PerspectiveCamera(36, 1, 0.015, 30);
  private head: T.PerspectiveCamera;
  private controls: OrbitControls;
  private resize: ResizeObserver;
  private environment: T.WebGLRenderTarget;
  // The drawn shapes in frame order: the robot, then the scene's environment and objects.
  private poseNodes: T.Object3D[] = [];
  private fixedNodes = 0;
  private fixedFinishes = 0;
  // The top of the scene's work surface, which tabletop framing keeps in view.
  private tableTopM: number;
  private objectNames: string[] = [];
  private objectShapes: T.Mesh[][] = [];
  private tableMesh?: T.Mesh;
  private sensorMount = new Set<T.Mesh>();
  // The shapes of each catalog object, in the workcell's order.
  // Shapes a joint moves, in the order of Frame.commandPoses, each with its ghost at the commanded pose.
  private links: { mesh: T.Mesh; ghost: T.Mesh; pose: number; reach: number }[] = [];
  // The robot's skins, each with the row of its first bone in a frame's poses. Each bone has a piece of the skin among
  // the links, which is never drawn: it marks, picks and previews that link as a rigid shape does.
  private skins: { mesh: T.Mesh; row: number }[] = [];
  private ghostScene = new T.Scene();
  private commandGroup = new T.Group();
  private previewGroup = new T.Group();
  private ghostOn = false;
  private teleop = new TeleopOverlay();
  private sceneOverlay = new SceneBuilderOverlay();
  private dragBaseMatrices = new Map<T.Mesh, T.Matrix4>();
  private raycaster = new T.Raycaster();
  // Pixels at the left and right of the viewport that floating panels cover. A fit centers the scene in the rest
  // and keeps that framing until the next fit, so opening or closing a panel never moves the picture.
  inset: ViewportInsets = { left: 0, right: 0 };
  // Current widths of the floating side panels, used to keep the letterboxed Head camera clear of them.
  private headInset: ViewportInsets = { left: 0, right: 0 };
  // Called after every operator frame, so overlays outside the canvas can follow the camera.
  onDraw?: () => void;
  // The decorative housing, once it has been turned on.
  private housing?: T.Group;
  // Whether the orbit view dresses the robot in the housing. It is no part of the robot, so it is off until asked for.
  private housingOn = false;
  // The torso's column, on which the housing stands.
  private column?: T.Mesh;
  private mode: ViewMode = 'orbit';
  private pending = 0;
  private settle = 0;
  private still = false;
  private dragging = false;
  private shown = { poses: new Float64Array(0), head: new Float64Array(0), command: new Float64Array(0) };
  private wristLinkMatrices: [T.Matrix4, T.Matrix4] = [new T.Matrix4(), new T.Matrix4()];
  private wristLinksReady = false;
  private wristHiddenMeshes: T.Mesh[] = [];
  private tableHalfSize?: [number, number, number];
  private lastArmLink5?: Float64Array;
  private tcanvasCanvas?: HTMLCanvasElement;
  private placed = false;
  constructor(
    private canvas: HTMLCanvasElement,
    geometry: Geometry,
    public spec: Workcell,
    // The work surface's decoded maps. The view builds its textures from them here, once, so no frame waits for one.
    wood: Wood095,
  ) {
    this.studio = studioSurfaces(wood);
    this.tableTopM = environmentOf(spec).tableTopM;
    this.renderer = new T.WebGLRenderer({
      canvas,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    // The normal pass for ambient occlusion uses the same poses as the color pass.
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.renderer.toneMapping = T.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.87;
    this.scene.background = this.background;
    this.scene.fog = this.fog;
    const room = new RoomEnvironment();
    const generator = new T.PMREMGenerator(this.renderer);
    this.environment = generator.fromScene(room, 0.04);
    this.scene.environment = this.environment.texture;
    room.dispose();
    generator.dispose();

    const sun = this.sun;
    sun.target.position.set(0.35, 0, 0.49);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {
      left: -1.45,
      right: 1.45,
      top: 1.45,
      bottom: -1.45,
      near: 0.1,
      far: 7,
    });
    sun.shadow.normalBias = 0.0008;
    sun.shadow.bias = -0.00012;

    this.scene.add(this.sky, sun, sun.target, this.fill);
    const buffers = surfaceBuffers(geometry);
    const materials = new Map<string, T.Material>(),
      maps = textureMaps(geometry);
    const place = (s: Shape, mesh: T.Mesh) => {
      // The housing is fitted to the CAD column. A package whose mast is a placeholder box has nowhere to put it.
      if (s.name === 'torso_link_visual_0' && s.kind !== 6) this.column = mesh;
      if (s.name.startsWith('head_camera_')) this.sensorMount.add(mesh);
      if (
        s.name.includes('_link7_visual_') ||
        s.name.includes('_flan_link') ||
        s.name.includes('_step_part_')
      )
        this.wristHiddenMeshes.push(mesh);
      if (s.joint !== undefined) {
        mesh.userData.joint = s.joint;
        const g = mesh.geometry;
        const ghost = new T.Mesh(
          g,
          new T.MeshLambertMaterial({ color: ghostColor, transparent: true, opacity: 0, toneMapped: false }),
        );
        ghost.matrixAutoUpdate = false;
        ghost.visible = false;
        this.commandGroup.add(ghost);
        if (!g.boundingSphere) g.computeBoundingSphere();
        const sphere = g.boundingSphere!;
        this.links.push({
          mesh,
          ghost,
          pose: this.poseNodes.length,
          reach: sphere.center.length() + sphere.radius,
        });
      }
      this.scene.add(mesh);
      this.poseNodes.push(mesh);
    };
    for (const s of geometry.shapes) place(s, shapeMesh(s, buffers, materials, maps));
    for (const skin of geometry.skins ?? []) {
      const mesh = skinMesh(skin, maps);
      this.scene.add(mesh);
      this.skins.push({ mesh, row: this.poseNodes.length });
      const pieces = skinPieces(skin, 0),
        own = surfaceBuffers({ shapes: [], surfaces: pieces.map((p) => p.surface), textures: [] });
      for (const { shape } of pieces) {
        const piece = shapeMesh(shape, own, materials, maps);
        piece.visible = false;
        place(shape, piece);
      }
    }
    this.fixedNodes = this.poseNodes.length;
    this.fixedFinishes = this.finishes.length;
    this.previewGroup.visible = false;
    this.ghostScene.add(this.commandGroup, this.previewGroup);
    this.ghostScene.add(new T.HemisphereLight(0xffffff, 0x9a9a9a, 3));
    this.orbit.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.orbit, canvas);
    this.controls.minDistance = 0.12;
    this.controls.maxDistance = 4.2;
    this.controls.maxPolarAngle = Math.PI * 0.497;
    this.controls.addEventListener('change', () => this.schedule());
    this.controls.addEventListener('start', () => (this.dragging = true));
    this.controls.addEventListener('end', () => {
      this.dragging = false;
      this.schedule();
    });
    this.head = new T.PerspectiveCamera(
      spec.camera.verticalFovDeg,
      spec.camera.width / spec.camera.height,
      0.015,
      20,
    );
    this.head.matrixAutoUpdate = false;
    this.scene.add(this.head);
    this.composer = new EffectComposer(
      this.renderer,
      new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, samples: 4 }),
    );
    // Only the geometry pass needs multisampling and depth. At Retina resolutions
    // the second full-size buffer is expensive even though it only blends fullscreen quads.
    this.composer.writeBuffer.samples = 0;
    this.composer.writeBuffer.depthBuffer = false;
    this.renderPass = new RenderPass(this.scene, this.orbit);
    this.composer.addPass(this.renderPass);
    this.occlusion = new GTAOPass(this.scene, this.orbit);
    // Fix the denoising pattern across fresh workbenches on the same GPU.
    const noise = this.occlusion.pdNoiseTexture.image.data as Uint8Array;
    let noiseSeed = 709;
    for (let i = 0; i < noise.length; i++) {
      noiseSeed = (Math.imul(noiseSeed, 1664525) + 1013904223) >>> 0;
      noise[i] = noiseSeed >>> 24;
    }
    this.occlusion.pdNoiseTexture.needsUpdate = true;
    this.occlusion.updateGtaoMaterial({
      radius: 0.1,
      distanceExponent: 1.4,
      thickness: 0.045,
      scale: 1.8,
      samples: 12,
    });

    this.composer.addPass(this.occlusion);
    this.composer.addPass(this.output);
    this.resize = new ResizeObserver(() => this.schedule());
    this.resize.observe(canvas.parentElement!);
  }
  dispose() {
    this.disposed = true;
    this.teleop.dispose();
    this.sceneOverlay.dispose();
    this.gpu?.dispose();
    this.restoreSurfaces();
    this.resize.disconnect();
    this.controls.dispose();
    clearTimeout(this.settle);
    cancelAnimationFrame(this.pending);
    for (const scene of [this.scene, this.ghostScene])
      scene.traverse((node) => {
        if (node instanceof T.DirectionalLight) node.shadow.dispose();
        if (!(node instanceof T.Mesh)) return;
        node.geometry.dispose();
        for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
          if (material instanceof T.MeshStandardMaterial) material.map?.dispose();
          material.dispose();
        }
      });
    for (const material of Object.values(this.studio)) {
      for (const map of [material.map, material.roughnessMap, material.normalMap]) map?.dispose();
      material.dispose();
    }
    this.environment.dispose();
    for (const pass of this.composer.passes) pass.dispose();
    this.composer.dispose();
    this.renderer.dispose();
  }
  fit(framing: 'workcell' | 'tabletop' = 'workcell', inset: ViewportInsets = this.inset) {
    const parent = this.canvas.parentElement!;
    const padLeft = Math.max(0, Math.min(inset.left, parent.clientWidth * 0.45));
    const padRight = Math.max(0, Math.min(inset.right, Math.max(0, parent.clientWidth - padLeft - 160)));
    this.inset = { left: padLeft, right: padRight };
    const aspect = Math.max(160, parent.clientWidth - padLeft - padRight) / Math.max(1, parent.clientHeight);
    const bounds = new T.Box3(),
      boxes: T.Box3[] = [];
    this.scene.updateMatrixWorld(true);
    this.scene.traverseVisible((mesh) => {
      if (!(mesh instanceof T.Mesh) || mesh.name === 'floor' || this.sensorMount.has(mesh)) return;
      if (framing === 'tabletop' && mesh.name.startsWith('table_')) return;
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      const box = mesh.geometry.boundingBox!.clone().applyMatrix4(mesh.matrixWorld);
      if (framing === 'tabletop') {
        box.min.z = Math.max(box.min.z, this.tableTopM - 0.05);
        if (box.isEmpty()) return;
      }
      boxes.push(box);
      bounds.union(box);
    });
    bounds.getCenter(this.controls.target);
    const direction = new T.Vector3(2.1, 1.15, 0.9).normalize();
    const right = this.orbit.up.clone().cross(direction).normalize(),
      up = direction.clone().cross(right);
    const tangent = Math.tan(T.MathUtils.degToRad(this.orbit.fov / 2));
    const corner = new T.Vector3();
    let distance = 0;
    for (const b of boxes)
      for (const x of [b.min.x, b.max.x])
        for (const y of [b.min.y, b.max.y])
          for (const z of [b.min.z, b.max.z]) {
            corner.set(x, y, z).sub(this.controls.target);
            const span = Math.max(Math.abs(corner.dot(up)), Math.abs(corner.dot(right)) / aspect);
            distance = Math.max(distance, corner.dot(direction) + (1.14 * span) / tangent);
          }
    this.controls.maxDistance = Math.max(4.2, distance * 1.5);
    this.orbit.position.copy(direction).multiplyScalar(distance).add(this.controls.target);
    this.controls.update();
    this.schedule();
  }
  // Stands the housing on the column's axis at its measured top, once the column has its pose.
  private seatHousing() {
    if (!this.housing || !this.column || !this.placed) return;
    const { min, max } = new T.Box3().setFromObject(this.column, true);
    this.housing.position.set((min.x + max.x) / 2, (min.y + max.y) / 2, max.z - columnTopM);
    this.housing.updateMatrixWorld(true);
  }
  private restoreSurfaces() {
    for (const { mesh, sensor } of this.finishes) mesh.material = sensor;
    // Task changes replace the worktop and floor but retain the robot.
    this.finishes.length = this.fixedFinishes;
  }
  // Replaces the drawn environment and objects with those of another scene. Their poses follow the robot's in each
  // frame.
  setScene(scene: SceneGeometry) {
    this.gpu?.clear();
    this.restoreSurfaces();
    for (const node of this.poseNodes.splice(this.fixedNodes)) {
      const mesh = node as T.Mesh;
      this.scene.remove(mesh);
      mesh.geometry.dispose();
      // The work surface's material and textures are the view's, which keeps them for the next scene.
      if (mesh.material === this.studio.table_top) continue;
      (mesh.material as T.MeshStandardMaterial).map?.dispose();
      (mesh.material as T.Material).dispose();
    }
    const buffers = surfaceBuffers(scene),
      materials = new Map<string, T.Material>(),
      maps = textureMaps(scene);
    this.objectNames = scene.objects;
    this.objectShapes = scene.objects.map(() => []);
    this.tableMesh = undefined;
    this.tableHalfSize = undefined;
    this.tableTopM = scene.tableTopM;
    this.teleop.setTableTop(scene.tableTopM);
    this.sceneOverlay.setTableTop(scene.tableTopM);
    this.dragBaseMatrices.clear();
    for (const s of scene.shapes) {
      const mesh = shapeMesh(s, buffers, materials, maps, s.object !== undefined);
      if (s.object === undefined && s.name === 'table_top') {
        this.tableMesh = mesh;
        this.tableHalfSize = [s.size[0], s.size[1], s.size[2]];
        // The work surface wears the view's wood in every camera, so the operator and the policy see one grain.
        (mesh.material as T.Material).dispose();
        mesh.material = this.studio.table_top;
      }
      if (s.object === undefined && (s.name === 'table_top' || s.name === 'floor'))
        this.finishes.push({ mesh, sensor: mesh.material, operator: this.studio[s.name] });
      if (s.object !== undefined) {
        mesh.userData.objectName = scene.objects[s.object];
        this.objectShapes[s.object].push(mesh);
      }
      this.scene.add(mesh);
      this.poseNodes.push(mesh);
    }
    this.schedule();
  }
  // Shows the objects a task declares. The others wait out of the scene, so every view and fit omits them.
  showObjects(names: string[]) {
    this.gpu?.clear();
    this.objectNames.forEach((name, i) => {
      for (const shape of this.objectShapes[i]) shape.visible = names.includes(name);
    });
    this.schedule();
  }
  setRenderer(choice: ViewportRenderer) {
    if (choice === 'webgl') {
      this.gpu?.dispose();
      this.gpu = undefined;
    }
    this.choice = choice;
    this.unavailable = false;
    this.schedule();
  }
  private reportRenderer(status: WorkcellView['status']) {
    if (this.status === status) return;
    this.status = status;
    this.onRendererChange?.();
  }
  private fallback(error: unknown) {
    if (this.disposed) return;
    console.warn('Falling back to WebGL', error);
    this.unavailable = true;
    this.gpu?.dispose();
    this.gpu = undefined;
    this.schedule();
  }
  private async startGPU() {
    if (this.starting) return;
    this.starting = true;
    let gpu: GPUView | undefined;
    try {
      if (!navigator.gpu) throw new Error('WebGPU unavailable');
      const { GPUView } = await import('./gpu-view');
      if (this.disposed) return;
      gpu = new GPUView();
      await gpu.init((error) => {
        if (this.gpu === gpu) this.fallback(error);
      });
      if (this.disposed || this.choice === 'webgl') return gpu.dispose();
      this.canvas.after(gpu.canvas);
      this.gpu = gpu;
      this.schedule(this.still);
    } catch (error) {
      gpu?.dispose();
      this.fallback(error);
    } finally {
      this.starting = false;
    }
  }
  setHeadInset(inset: ViewportInsets) {
    const left = Math.max(0, inset.left);
    const right = Math.max(0, inset.right);
    if (this.headInset.left === left && this.headInset.right === right) return;
    this.headInset = { left, right };
    if (this.mode === 'head') this.schedule();
  }
  setMode(mode: ViewMode) {
    this.mode = mode;
    this.controls.enabled = mode === 'orbit';
    this.schedule();
  }
  // One-click canonical camera viewpoints so agents can inspect XY (top), YZ (front), XZ (side), or 3/4 cleanly.
  setCameraPreset(preset: CameraPreset) {
    this.mode = 'orbit';
    this.controls.enabled = true;
    const z = this.tableTopM;
    if (preset === 'iso') {
      this.fit('tabletop', this.inset);
      return;
    }
    if (preset === 'top') {
      // Slightly behind center so +X (forward) points up on screen and +Y (left hand) points left on screen.
      this.controls.target.set(0.52, 0, z + 0.04);
      this.orbit.position.set(0.46, 0, z + 0.95);
    } else if (preset === 'front') {
      this.controls.target.set(0.5, 0, z + 0.14);
      this.orbit.position.set(1.42, 0, z + 0.28);
    } else if (preset === 'side') {
      this.controls.target.set(0.52, 0, z + 0.14);
      this.orbit.position.set(0.52, -1.02, z + 0.24);
    }
    this.controls.update();
    this.schedule();
  }
  setControlsEnabled(enabled: boolean) {
    this.controls.enabled = enabled && this.mode === 'orbit';
  }
  setTeleop(state: TeleopState | undefined, selected: TeleopTargetSide) {
    if (!state && !this.teleop.enabled) return;
    this.teleop.update(state, selected);
    this.schedule();
  }
  setTeleopDensity(density: OverlayDensity) {
    this.teleop.setDensity(density);
    this.schedule();
  }
  // Place the FK hand at the drafted end frame. This operator overlay never enters a sensor exposure.
  previewHand(target?: HandPreview) {
    const group = this.previewGroup;
    group.visible = !!target;
    if (target) {
      const transform = ({ axes, center }: HandPreview['start']) => new T.Matrix4()
        .makeBasis(new T.Vector3(...axes[0]), new T.Vector3(...axes[1]), new T.Vector3(...axes[2]))
        .setPosition(...center);
      group.matrixAutoUpdate = false;
      group.matrix.copy(transform(target.end)).multiply(transform(target.start).invert());
      group.matrixWorldNeedsUpdate = true;
      if (group.userData.side !== target.side) {
        group.clear();
        group.userData.material?.dispose();
        group.userData.side = target.side;
        const material = new T.MeshLambertMaterial({
          color: target.side === 'left' ? 0x469aff : 0xff842d, transparent: true, opacity: 0.58, toneMapped: false,
        });
        group.userData.material = material;
        this.links.forEach(({ mesh }, i) => {
          if (!target.slots.includes(mesh.userData.joint)) return;
          const copy = new T.Mesh(mesh.geometry, material);
          copy.matrixAutoUpdate = false;
          copy.userData.pose = i;
          group.add(copy);
        });
      }
      for (const mesh of group.children) {
        matrix(mesh.matrix, target.poses, 12 * mesh.userData.pose);
        mesh.matrixWorldNeedsUpdate = true;
      }
    }
    this.schedule();
  }
  setTeleopHighlight(hovered?: GizmoHit, dragging?: GizmoHit) {
    this.teleop.setHighlight(hovered, dragging);
    this.schedule();
  }
  setTeleopHover(surface?: { point: Vec3; hover: Vec3; side: TeleopSide; object?: string }) {
    this.teleop.setHover(surface);
    this.schedule();
  }
  setSceneOverlay(state?: SceneRingState) {
    this.sceneOverlay.setState(state);
    this.schedule();
  }
  setSceneHandleHover(hovered: boolean) {
    this.sceneOverlay.setHandleHover(hovered);
    this.schedule();
  }
  setOrbitEnabled(enabled: boolean) {
    this.controls.enabled = enabled && this.mode === 'orbit';
  }
  pickSceneTarget(clientX: number, clientY: number): { kind: 'yaw-handle' | 'object'; name: string } | undefined {
    const raycaster = this.pointerRay(clientX, clientY);
    const yawName = this.sceneOverlay.pickYawHandle(raycaster);
    if (yawName) return { kind: 'yaw-handle', name: yawName };
    const targets: T.Object3D[] = [];
    for (const group of this.objectShapes) for (const mesh of group) if (mesh.visible) targets.push(mesh);
    const hit = raycaster.intersectObjects(targets, false)[0];
    const name = hit?.object.userData.objectName as string | undefined;
    return name ? { kind: 'object', name } : undefined;
  }
  pickTablePoint(clientX: number, clientY: number): Vec3 | undefined {
    const raycaster = this.pointerRay(clientX, clientY);
    const plane = new T.Plane(new T.Vector3(0, 0, 1), -this.tableTopM);
    const hit = new T.Vector3();
    if (!raycaster.ray.intersectPlane(plane, hit)) return undefined;
    return [hit.x, hit.y, this.tableTopM];
  }
  private dragMeshes(names: string | string[]) {
    return (Array.isArray(names) ? names : [names]).flatMap((name) => this.objectShapes[this.objectNames.indexOf(name)] ?? []);
  }
  beginObjectDrag(names: string | string[]) {
    this.dragBaseMatrices.clear();
    for (const mesh of this.dragMeshes(names)) this.dragBaseMatrices.set(mesh, mesh.matrix.clone());
  }
  previewObjectDrag(names: string | string[], originPos: Vec3, nextPos: Vec3, deltaYawRad: number) {
    if (!this.dragBaseMatrices.size) return;
    const toOrigin = new T.Matrix4().makeTranslation(-originPos[0], -originPos[1], -originPos[2]);
    const rot = new T.Matrix4().makeRotationZ(deltaYawRad);
    const toNext = new T.Matrix4().makeTranslation(nextPos[0], nextPos[1], nextPos[2]);
    const delta = toNext.multiply(rot).multiply(toOrigin);
    for (const mesh of this.dragMeshes(names)) {
      const base = this.dragBaseMatrices.get(mesh);
      if (!base) continue;
      mesh.matrix.copy(delta).multiply(base);
      mesh.matrixWorldNeedsUpdate = true;
    }
    this.schedule();
  }
  endObjectDrag(revert = false) {
    if (revert) {
      for (const [mesh, base] of this.dragBaseMatrices) {
        mesh.matrix.copy(base);
        mesh.matrixWorldNeedsUpdate = true;
      }
      this.schedule();
    }
    this.dragBaseMatrices.clear();
  }
  private pointerRay(clientX: number, clientY: number) {
    const box = this.canvas.getBoundingClientRect();
    const point = new T.Vector2(
      ((clientX - box.left) / box.width) * 2 - 1,
      1 - ((clientY - box.top) / box.height) * 2,
    );
    this.scene.updateMatrixWorld();
    this.camera.updateMatrixWorld();
    this.raycaster.setFromCamera(point, this.camera);
    return this.raycaster;
  }
  pickTeleopGizmo(clientX: number, clientY: number): GizmoHit | undefined {
    if (!this.teleop.enabled) return;
    return this.teleop.pick(this.pointerRay(clientX, clientY));
  }
  pickTeleopSurface(
    clientX: number,
    clientY: number,
    hoverHeightM: number,
  ): { point: Vec3; hover: Vec3; object?: string } | undefined {
    const raycaster = this.pointerRay(clientX, clientY);
    const targets: T.Object3D[] = [];
    for (const group of this.objectShapes) for (const mesh of group) if (mesh.visible) targets.push(mesh);
    if (this.tableMesh?.visible) targets.push(this.tableMesh);
    const hit = raycaster.intersectObjects(targets, false)[0];
    if (hit) {
      const name = hit.object.userData.objectName as string | undefined;
      if (name) {
        // Hover safely above the top of the clicked object (or the hit point, whichever is higher).
        const idx = this.objectNames.indexOf(name);
        let topZ = hit.point.z;
        if (idx >= 0) {
          const box = new T.Box3();
          for (const mesh of this.objectShapes[idx]) if (mesh.visible) box.expandByObject(mesh);
          if (!box.isEmpty()) topZ = Math.max(topZ, box.max.z);
        }
        const point: Vec3 = [hit.point.x, hit.point.y, hit.point.z];
        const hover: Vec3 = [hit.point.x, hit.point.y, topZ + hoverHeightM];
        return { point, hover, object: name };
      }
      const z = Math.max(this.tableTopM, hit.point.z);
      return { point: [hit.point.x, hit.point.y, z], hover: [hit.point.x, hit.point.y, z + hoverHeightM] };
    }
    // Fallback to tabletop plane if clicking just outside the table mesh.
    const plane = new T.Plane(new T.Vector3(0, 0, 1), -this.tableTopM);
    const out = new T.Vector3();
    if (!raycaster.ray.intersectPlane(plane, out)) return;
    const x = Math.min(1.05, Math.max(0.15, out.x));
    const y = Math.min(0.75, Math.max(-0.75, out.y));
    return { point: [x, y, this.tableTopM], hover: [x, y, this.tableTopM + hoverHeightM] };
  }
  teleopDragPoint(clientX: number, clientY: number, kind: 'xy' | 'z', anchor: Vec3): Vec3 | undefined {
    const raycaster = this.pointerRay(clientX, clientY);
    const origin = new T.Vector3(anchor[0], anchor[1], anchor[2]);
    const plane = new T.Plane();
    if (kind === 'xy') {
      plane.setFromNormalAndCoplanarPoint(new T.Vector3(0, 0, 1), origin);
    } else {
      // Vertical plane passing through anchor and facing the camera horizontally.
      const dir = new T.Vector3();
      this.camera.getWorldDirection(dir);
      dir.z = 0;
      if (dir.lengthSq() < 1e-6) dir.set(1, 0, 0);
      dir.normalize();
      plane.setFromNormalAndCoplanarPoint(dir, origin);
    }
    const hit = new T.Vector3();
    if (!raycaster.ray.intersectPlane(plane, hit)) return;
    return [hit.x, hit.y, hit.z];
  }
  projectPoint(point: Vec3): { x: number; y: number } | undefined {
    const camera = this.camera;
    camera.updateMatrixWorld();
    const p = new T.Vector3(point[0], point[1], point[2]).project(camera);
    if (p.z > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) return;
    return { x: ((p.x + 1) / 2) * this.canvas.clientWidth, y: ((1 - p.y) / 2) * this.canvas.clientHeight };
  }
  // Show each link's commanded pose over the measured robot in the operator view.
  setGhost(on: boolean) {
    this.ghostOn = on;
    this.schedule();
  }
  // Dresses the orbit view in the decorative housing, or shows the robot as its package states it. Every
  // frame drawn after the returned promise resolves shows it.
  async setHousing(on: boolean) {
    this.housingOn = on;
    if (on && this.column && !this.housing) {
      const shell = await loadHousing();
      // Another call may have dressed the view meanwhile, or another station replaced it.
      if (this.disposed) return;
      if (!this.housing) {
        this.housing = robotHousing(shell);
        this.housing.visible = false;
        this.scene.add(this.housing);
        this.seatHousing();
      }
    }
    this.gpu?.clear();
    this.schedule();
  }
  private get camera() {
    return this.mode === 'orbit' ? this.orbit : this.head;
  }
  // The joint that moves the link under a pointer position, in client coordinates.
  pick(clientX: number, clientY: number): number | undefined {
    const box = this.canvas.getBoundingClientRect();
    const point = new T.Vector2(
      ((clientX - box.left) / box.width) * 2 - 1,
      1 - ((clientY - box.top) / box.height) * 2,
    );
    this.scene.updateMatrixWorld();
    this.raycaster.setFromCamera(point, this.camera);
    const hit = this.raycaster.intersectObjects(
      this.links.map((link) => link.mesh),
      false,
    )[0];
    return hit?.object.userData.joint;
  }
  // Where a joint's first link appears, in CSS pixels from the canvas corner. Undefined when off screen.
  project(joint: number): { x: number; y: number } | undefined {
    const link = this.links.find((l) => l.mesh.userData.joint === joint);
    if (!link) return;
    this.scene.updateMatrixWorld();
    const camera = this.camera;
    camera.updateMatrixWorld();
    const p = new T.Vector3().setFromMatrixPosition(link.mesh.matrixWorld).project(camera);
    if (p.z > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) return;
    return { x: ((p.x + 1) / 2) * this.canvas.clientWidth, y: ((1 - p.y) / 2) * this.canvas.clientHeight };
  }
  private tick = 0;
  private requested = 0;
  private delivery = 0;
  lastFrame?: import('./viewport').Presentation;
  private presented(canvas: HTMLCanvasElement, start: number, queue?: GPUQueue) {
    const frame = {
      tick: this.tick,
      backend: this.status,
      width: canvas.width,
      height: canvas.height,
      prepareMs: performance.now() - start,
    };
    const request = this.requested;
    const submitted = performance.now();
    const id = ++this.delivery;
    const ready = () => {
      const queueMs = queue ? performance.now() - submitted : undefined;
      // Two submissions can finish before the same refresh. Only the
      // newest one becomes visible.
      this.visibleFrame = Math.max(id, this.visibleFrame);
      requestAnimationFrame(() => {
        if (this.disposed || id !== this.visibleFrame) return;
        const time = performance.now();
        this.lastFrame = {
          ...frame,
          queueMs,
          time,
          latencyMs: time - request,
        };
        window.dispatchEvent(new CustomEvent('ymir-present', { detail: this.lastFrame }));
      });
    };
    if (queue) void queue.onSubmittedWorkDone().then(ready, () => {});
    else ready();
  }
  private visibleFrame = 0;
  apply(frame: Frame) {
    const advanced = this.tick !== frame.sample.tick;
    this.tick = frame.sample.tick;
    for (let i = 0; i < this.poseNodes.length; i++) {
      const node = this.poseNodes[i];
      matrix(node.matrix, frame.poses, i * 12);
      node.matrixWorldNeedsUpdate = true;
    }
    matrix(this.head.matrix, frame.head, 0);
    this.head.matrixWorldNeedsUpdate = true;
    this.lastArmLink5 = frame.armLink5;
    if (frame.wrists && frame.wrists.length >= 24) {
      matrix(this.wristLinkMatrices[0], frame.wrists, 0);
      matrix(this.wristLinkMatrices[1], frame.wrists, 12);
      this.wristLinksReady = true;
    }
    const measured = frame.poses,
      commanded = frame.commandPoses;
    this.links.forEach(({ ghost, pose, reach }, k) => {
      matrix(ghost.matrix, commanded, k * 12);
      ghost.matrixWorldNeedsUpdate = true;
      let shift = 0,
        turn = 0;
      for (let i = 0; i < 12; i++) {
        const d = commanded[k * 12 + i] - measured[pose * 12 + i];
        if (i < 3) shift += d * d;
        else turn += d * d;
      }
      // For a small rotation the matrices differ by sqrt(2) times its angle.
      const gap = Math.sqrt(shift) + Math.sqrt(turn / 2) * reach;
      const fade = Math.min(1, Math.max(0, (gap - ghostFromM) / (ghostFullM - ghostFromM)));
      (ghost.material as T.MeshLambertMaterial).opacity = ghostOpacity * fade * fade * (3 - 2 * fade);
      ghost.visible = fade > 0;
    });
    if (!this.placed) {
      this.placed = true;
      this.seatHousing();
      this.fit('tabletop');
    }
    // A workcell at rest keeps the frame already on screen.
    const changed = differs(frame.poses, this.shown.poses) || differs(frame.head, this.shown.head);
    if (changed) for (const { mesh, row } of this.skins) poseSkin(mesh, frame.poses, row);
    if (advanced && changed) window.dispatchEvent(new CustomEvent('ymir-pose', { detail: this.tick }));
    if (
      changed ||
      (frame.done && this.lastFrame?.tick !== this.tick) ||
      (this.ghostOn && differs(frame.commandPoses, this.shown.command))
    ) {
      this.shown = {
        poses: frame.poses.slice(),
        head: frame.head.slice(),
        command: frame.commandPoses.slice(),
      };
      this.schedule();
    }
  }
  private schedule(still = false) {
    this.requested = performance.now();
    clearTimeout(this.settle);
    this.still = still;
    if (!this.pending)
      this.pending = requestAnimationFrame(() => {
        this.pending = 0;
        this.draw();
      });
  }
  private draw() {
    const start = performance.now();
    const stage = this.canvas.parentElement!,
      w = stage.clientWidth,
      h = stage.clientHeight;
    if (!w || !h) return;
    const orbit = this.mode === 'orbit';
    const leftClear = orbit ? 0 : Math.min(this.headInset.left, Math.max(0, w - 160));
    const rightClear = orbit ? 0 : Math.min(this.headInset.right, Math.max(0, w - leftClear - 160));
    const availW = Math.max(1, w - leftClear - rightClear);
    const vw = orbit ? w : Math.min(availW, h * this.head.aspect),
      vh = orbit ? h : vw / this.head.aspect;
    this.canvas.style.width = vw + 'px';
    this.canvas.style.height = vh + 'px';
    this.canvas.style.left = orbit ? '' : `${Math.round(leftClear + (availW - vw) / 2)}px`;
    this.canvas.style.right = orbit ? '' : 'auto';
    // The optical axis sits at the center of the area the floating panels leave free.
    const delta = this.inset.left - this.inset.right;
    const fullW = w + Math.abs(delta);
    this.orbit.aspect = fullW / h;
    if (delta > 0) this.orbit.setViewOffset(fullW, h, 0, 0, w, h);
    else if (delta < 0) this.orbit.setViewOffset(fullW, h, -delta, 0, w, h);
    else this.orbit.clearViewOffset();
    this.orbit.updateProjectionMatrix();
    const ratio = Math.min(devicePixelRatio, 2);
    clearTimeout(this.settle);
    if (!this.still && !this.dragging) this.settle = window.setTimeout(() => this.schedule(true), settleMs);
    const wantsGPU = orbit && this.choice !== 'webgl';
    const scale = this.still ? ratio : Math.min(ratio, Math.sqrt(movingPixels / (vw * vh)));
    if (wantsGPU && this.gpu) {
      try {
        this.prepare(true);
        this.reportRenderer('webgpu');
        this.gpu.draw(
          this.scene,
          this.orbit,
          Math.round(vw * scale),
          Math.round(vh * scale),
          (renderer, camera) => this.overlay(renderer, camera),
        );
        this.presented(this.gpu.canvas, start, this.gpu.device.queue);
        this.onDraw?.();
        return;
      } catch (error) {
        this.fallback(error);
      }
    }
    if (this.gpu) this.gpu.canvas.hidden = true;
    if (wantsGPU && !this.unavailable) void this.startGPU();
    this.reportRenderer(
      wantsGPU ? (this.unavailable ? 'gpuFallback' : 'gpuLoading') : 'webgl',
    );
    this.render(this.camera, Math.round(vw), Math.round(vh), scale, this.still);
    this.presented(this.canvas, start);
    this.onDraw?.();
  }
  // Keep Orbit, Head, and Wrist views visually unified (same background, lighting, and surface materials).
  // The housing shows in the orbit view alone, and only when it is turned on, so interior cameras never clip the
  // exterior shell. It stands in place of the camera's own mount there.
  private prepare(operator: boolean) {
    const dressed = operator && this.housingOn && !!this.housing;
    if (this.housing) this.housing.visible = dressed;
    for (const mesh of this.sensorMount) mesh.visible = !dressed;
    const { scene, sun, fill, sky } = this;
    for (const finish of this.finishes) finish.mesh.material = finish.sensor;
    this.background.set(0xe5e5e5);
    this.fog.color.copy(this.background);
    this.fog.far = 14;
    scene.environmentRotation.x = 0;
    scene.environmentIntensity = 0.4;
    sky.position.set(0, 1, 0);
    sky.intensity = 0.5;
    sun.position.set(-0.7, -1.0, 3.4);
    fill.position.set(1.4, 1.8, 1.9);
    sun.color.set(0xfffcf7);
    fill.color.set(0xe8f4ff);
    sun.intensity = 2.35;
    sun.shadow.radius = 3;
    sun.shadow.intensity = 1;
    fill.intensity = 0.58;
    this.occlusion.blendIntensity = 0.55;
  }
  private render(
    camera: T.PerspectiveCamera,
    w: number,
    h: number,
    ratio: number,
    occlusion = true,
    sensor = false,
    updateShadows = true,
  ) {
    const operator = !sensor && camera !== this.head;
    this.prepare(operator);
    const key = [w, h, ratio].join('/');
    if (this.sizeKey !== key) {
      this.renderer.setPixelRatio(ratio);
      this.renderer.setSize(w, h, false);
      this.composer.setPixelRatio(ratio);
      this.composer.setSize(w, h);
      this.sizeKey = key;
    }
    this.renderPass.camera = camera;
    this.occlusion.camera = camera;
    this.occlusion.enabled = occlusion;
    // Undo the GTAO pass's buffer swap so geometry always draws into the MSAA target.
    this.output.needsSwap = occlusion;
    this.renderer.shadowMap.needsUpdate = updateShadows;
    this.composer.render();
    if (!sensor && (operator || this.teleop.enabled || this.sceneOverlay.enabled)) this.overlay(this.renderer, camera);
  }
  private hasGhost() {
    return this.ghostOn && this.links.some((link) => link.ghost.visible);
  }
  private overlay(
    renderer: T.WebGLRenderer | import('three/webgpu').WebGPURenderer,
    camera: T.PerspectiveCamera,
  ) {
    // The ghost, teleop gizmos and scene-builder rings are operator overlays drawn over the finished frame with their own depth.
    // Policy observations never include them.
    this.commandGroup.visible = this.hasGhost();
    const drawGhost = this.commandGroup.visible || this.previewGroup.visible;
    if (drawGhost || this.teleop.enabled || this.sceneOverlay.enabled) {
      renderer.autoClear = false;
      if (drawGhost) {
        renderer.clearDepth();
        this.ghostScene.overrideMaterial = ghostDepth;
        renderer.render(this.ghostScene, camera);
        this.ghostScene.overrideMaterial = null;
        renderer.render(this.ghostScene, camera);
      }
      if (this.teleop.enabled) {
        renderer.clearDepth();
        renderer.render(this.teleop.scene, camera);
      }
      if (this.sceneOverlay.enabled) {
        renderer.clearDepth();
        renderer.render(this.sceneOverlay.scene, camera);
      }
      renderer.autoClear = true;
    }
  }
  async orbitCapture(
    backend: string,
    width: number,
    height: number,
    pose?: { eye: Vec3; lookAt: Vec3 },
  ) {
    if (!isViewportRenderer(backend)) throw Error('Expected an explicit orbit renderer');
    this.prepare(true);
    const camera = this.orbit.clone();
    if (pose) {
      camera.position.fromArray(pose.eye);
      camera.lookAt(...pose.lookAt);
    }
    camera.clearViewOffset();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    const tick = this.tick;
    camera.updateMatrixWorld();
    const projection = {
      name: 'operator',
      width,
      height,
      verticalFovDeg: camera.fov,
      worldFromCameraColumnMajor: camera.matrixWorld.toArray(),
      renderer: backend === 'webgl' ? 'ymir-orbit@1' : backend,
    };
    if (backend === 'webgl') {
      this.render(camera, width, height, 1);
      const png = this.canvas.toDataURL('image/png');
      this.draw();
      return { tick, png, projection };
    }
    const { GPUView } = await import('./gpu-view');
    const gpu = new GPUView();
    try {
      let fail: (e: unknown) => void = () => {};
      const lost = new Promise<never>((_, reject) => {
        fail = reject;
      });
      await gpu.init((error) => fail(error));
      gpu.draw(this.scene, camera, width, height, () => {});
      await Promise.race([gpu.device.queue.onSubmittedWorkDone(), lost]);
      const png = gpu.snapshot();
      if (!png || png === 'data:,') throw Error('Could not read the WebGPU canvas');
      return { tick, png, projection };
    } finally {
      gpu.dispose();
    }
  }
  snapshot() {
    if (this.mode === 'orbit' && this.gpu && !this.pending) {
      const png = this.gpu.snapshot();
      if (png) return png;
    }
    return this.capture(this.mode).png;
  }
  // Tabletop near-plane clearance + 360-deg forearm link5 anti-clipping guard so low/folded wrist poses
  // match training views without clipping into the tabletop or forearm.
  private applyNominalWristGuards(camMatrix: T.Matrix4, side: number, nearM: number) {
    const e = camMatrix.elements;
    let cx = e[12],
      cy = e[13],
      cz = e[14];
    const cfg = NOMINAL_V16_WRIST_CAMERAS[side];
    if (this.tableMesh && this.tableHalfSize) {
      this.tableMesh.updateMatrixWorld();
      const te = this.tableMesh.matrixWorld.elements;
      const sx = te[12],
        sy = te[13],
        sz = te[14];
      const rx0 = te[0], rx1 = te[1], rx2 = te[2];
      const ry0 = te[4], ry1 = te[5], ry2 = te[6];
      const nx = te[8], ny = te[9], nz = te[10];
      const dx = cx - sx,
        dy = cy - sy,
        dz = cz - sz;
      const lx = rx0 * dx + rx1 * dy + rx2 * dz;
      const ly = ry0 * dx + ry1 * dy + ry2 * dz;
      const lz = nx * dx + ny * dy + nz * dz;
      const [hx, hy, hz] = this.tableHalfSize;
      const beyond = Math.max(Math.abs(lx) - hx, Math.abs(ly) - hy, 0);
      const weight = Math.max(0, Math.min(1, 1 - beyond / 0.035));
      if (weight > 0 && lz >= -hz - 0.035) {
        const ax0 = nx * e[0] + ny * e[1] + nz * e[2];
        const ax1 = nx * e[4] + ny * e[5] + nz * e[6];
        const ax2 = nx * e[8] + ny * e[9] + nz * e[10];
        const cornerDrop = ax2 + Math.abs(ax0) * cfg.tanHalfX + Math.abs(ax1) * cfg.tanHalfY;
        const needed = hz + 0.001 + nearM * Math.max(0, cornerDrop) - lz;
        if (needed > 0) {
          cx += nx * needed * weight;
          cy += ny * needed * weight;
          cz += nz * needed * weight;
        }
      }
    }
    const l5 = this.lastArmLink5;
    if (l5 && l5.length >= 24) {
      const o = side * 12;
      const t5x = l5[o], t5y = l5[o + 1], t5z = l5[o + 2];
      const r00 = l5[o + 3], r01 = l5[o + 4], r02 = l5[o + 5];
      const r10 = l5[o + 6], r11 = l5[o + 7], r12 = l5[o + 8];
      const r20 = l5[o + 9], r21 = l5[o + 10], r22 = l5[o + 11];
      const dx = cx - t5x,
        dy = cy - t5y,
        dz = cz - t5z;
      let p5x = r00 * dx + r10 * dy + r20 * dz;
      let p5y = r01 * dx + r11 * dy + r21 * dz;
      const p5z = r02 * dx + r12 * dy + r22 * dz;
      if (p5z >= -0.147 && p5z <= 0.022) {
        const rXy = Math.hypot(p5x, p5y);
        const boxRatio = Math.max(Math.abs(p5x) / 0.052, Math.abs(p5y) / 0.061);
        if (rXy < 0.065 || boxRatio < 1.0) {
          if (rXy < 1e-6) {
            p5x = 0;
            p5y = side === 0 ? 0.065 : -0.065;
          } else {
            const scale = Math.max(0.065 / rXy, boxRatio > 1e-6 ? 1.0 / boxRatio : 1.0);
            p5x *= scale;
            p5y *= scale;
          }
          cx = t5x + r00 * p5x + r01 * p5y + r02 * p5z;
          cy = t5y + r10 * p5x + r11 * p5y + r12 * p5z;
          cz = t5z + r20 * p5x + r21 * p5y + r22 * p5z;
        }
      }
    }
    e[12] = cx;
    e[13] = cy;
    e[14] = cz;
  }
  natura1Exposure(options?: ExposeOptions): { jpeg: string; camera: number[] } {
    if (!options?.tcanvas) return this.headExposure(options?.scale ?? 1);
    if (!this.wristLinksReady)
      throw new Error('Calibrated wrist link7 transforms unavailable in current frame');
    if (!this.tcanvasCanvas) {
      this.tcanvasCanvas = document.createElement('canvas');
      this.tcanvasCanvas.width = TCANVAS_WIDTH;
      this.tcanvasCanvas.height = TCANVAS_HEIGHT;
    }
    const ctx = this.tcanvasCanvas.getContext('2d', { willReadFrequently: true })!;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, TCANVAS_WIDTH, TCANVAS_HEIGHT);
    const prevAspect = this.head.aspect;
    const prevFov = this.head.fov;
    this.head.aspect = NATURA1_WRIST_ASPECT;
    this.head.fov = NOMINAL_V16_HEAD_FOV_Y_DEG;
    this.head.updateProjectionMatrix();
    try {
      this.render(this.head, TCANVAS_WIDTH, NATURA1_HEAD_FITTED_HEIGHT, 1, true, true);
      ctx.drawImage(this.canvas, 0, NATURA1_HEAD_PAD_Y, TCANVAS_WIDTH, NATURA1_HEAD_FITTED_HEIGHT);
    } finally {
      this.head.aspect = prevAspect;
      this.head.fov = prevFov;
      this.head.updateProjectionMatrix();
    }
    const camera = this.head.matrixWorld.toArray();
    const prevVis = this.wristHiddenMeshes.map((m) => m.visible);
    for (const m of this.wristHiddenMeshes) m.visible = false;
    try {
      for (let side = 0; side < 2; side++) {
        const cfg = NOMINAL_V16_WRIST_CAMERAS[side];
        const nearM = 0.015;
        const cam = new T.PerspectiveCamera(cfg.fovYDeg, NATURA1_WRIST_ASPECT, nearM, 5.0);
        cam.matrixAutoUpdate = false;
        cam.matrix.copy(this.wristLinkMatrices[side]).multiply(cfg.local);
        this.applyNominalWristGuards(cam.matrix, side, nearM);
        cam.matrixWorldNeedsUpdate = true;
        cam.updateMatrixWorld(true);
        // Shadow map was just updated by the head render at this exact tick; skip redundant GTAO/shadow passes on 126px wrist thumbnails.
        this.render(cam, TCANVAS_WRIST_WIDTH, TCANVAS_WRIST_FITTED_HEIGHT, 1, false, true, false);
        ctx.drawImage(
          this.canvas,
          side * TCANVAS_WRIST_WIDTH,
          256 + TCANVAS_WRIST_PAD_Y,
          TCANVAS_WRIST_WIDTH,
          TCANVAS_WRIST_FITTED_HEIGHT,
        );
      }
    } finally {
      this.wristHiddenMeshes.forEach((m, i) => (m.visible = prevVis[i]));
    }
    const jpeg = this.tcanvasCanvas.toDataURL('image/jpeg', 0.95).split(',')[1];
    if (this.gpu && !this.gpu.canvas.hidden) this.prepare(true);
    else this.schedule(this.still);
    return { jpeg, camera };
  }
  headExposure(scale = 1) {
    const { width, height } = this.spec.camera;
    const s = Number.isFinite(scale) && scale > 0 ? Math.min(4, scale) : 1;
    this.render(this.head, Math.max(1, Math.round(width * s)), Math.max(1, Math.round(height * s)), 1, true, true);
    const jpeg = this.canvas.toDataURL('image/jpeg', 0.9).split(',')[1];
    const camera = this.head.matrixWorld.toArray();
    // A visible WebGPU canvas keeps its own pixels. Restore the shared scene
    // without interrupting the Orbit idle timer.
    if (this.gpu && !this.gpu.canvas.hidden) this.prepare(true);
    else this.schedule(this.still);
    return { jpeg, camera };
  }
  wristExposure(eye: Vec3, lookAt: Vec3, up: Vec3, fovDeg = 68) {
    const width = 448;
    const height = 336;
    const cam = new T.PerspectiveCamera(fovDeg, width / height, 0.01, 20);
    cam.position.fromArray(eye);
    cam.up.fromArray(up);
    cam.lookAt(lookAt[0], lookAt[1], lookAt[2]);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);
    this.render(cam, width, height, 1, true, true);
    const jpeg = this.canvas.toDataURL('image/jpeg', 0.88).split(',')[1];
    if (this.gpu && !this.gpu.canvas.hidden) this.prepare(true);
    else this.schedule(this.still);
    return { jpeg };
  }
  renderPosesPng(
    posesData: number[],
    headData: number[],
    width: number,
    height: number,
    wrist?: { eye: Vec3; lookAt: Vec3; up: Vec3; fovDeg: number },
  ) {
    const poses = Float64Array.from(posesData),
      head = Float64Array.from(headData);
    for (let i = 0; i < this.poseNodes.length; i++) {
      const node = this.poseNodes[i];
      matrix(node.matrix, poses, i * 12);
      node.matrixWorldNeedsUpdate = true;
    }
    for (const { mesh, row } of this.skins) poseSkin(mesh, poses, row);
    matrix(this.head.matrix, head, 0);
    this.head.matrixWorldNeedsUpdate = true;
    this.scene.updateMatrixWorld(true);
    if (wrist) {
      const cam = new T.PerspectiveCamera(wrist.fovDeg, width / height, 0.01, 20);
      cam.position.fromArray(wrist.eye);
      cam.up.fromArray(wrist.up);
      cam.lookAt(wrist.lookAt[0], wrist.lookAt[1], wrist.lookAt[2]);
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld(true);
      this.render(cam, width, height, 1, true, true);
    } else {
      const prevAspect = this.head.aspect;
      this.head.aspect = width / height;
      this.head.updateProjectionMatrix();
      this.head.updateMatrixWorld(true);
      try {
        this.render(this.head, width, height, 1, true, true);
      } finally {
        this.head.aspect = prevAspect;
        this.head.updateProjectionMatrix();
      }
    }
    const png = this.canvas.toDataURL('image/png').split(',')[1];
    if (this.gpu && !this.gpu.canvas.hidden) this.prepare(true);
    else this.schedule(this.still);
    return png;
  }
  capture(mode: ViewMode, pose?: { eye: Vec3; lookAt: Vec3 }) {
    const stage = this.canvas.parentElement!;
    const { width, height } =
      mode === 'head' ? this.spec.camera : { width: stage.clientWidth, height: stage.clientHeight };
    const camera = mode === 'head' ? this.head : this.orbit.clone();
    if (mode === 'orbit' && pose) {
      camera.position.fromArray(pose.eye);
      camera.lookAt(...pose.lookAt);
    }
    camera.clearViewOffset();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    this.render(camera, width, height, 1);
    const png = this.canvas.toDataURL('image/png');
    const projection = {
      name: mode === 'head' ? 'head_rgb' : 'operator',
      width,
      height,
      verticalFovDeg: camera.fov,
      worldFromCameraColumnMajor: camera.matrixWorld.toArray(),
      renderer: mode === 'orbit' ? 'ymir-orbit@1' : 'ymir-studio@1',
    };
    this.draw();
    return { png, projection };
  }
}
