import * as T from 'three';
import type { Vec3 } from '../sim/contract';

export interface SceneRingState {
  name?: string;
  positionM: Vec3;
  radiusM: number;
  yawRad?: number;
  valid: boolean;
  // Outside the arms' reach zone. A hint only: the placement stays valid.
  outsideReach?: boolean;
  containerTarget?: { positionM: Vec3; radiusM: number };
}

const COLOR_SELECTED = 0x2563eb;
const COLOR_VALID = 0x16a34a;
const COLOR_INVALID = 0xdc2626;
const COLOR_HANDLE_HOVER = 0x1d4ed8;
const COLOR_OUTSIDE_REACH = 0xd97706;

type BoundsXY = [[number, number], [number, number]];
const DASH_WIDTH_M = 0.0035;
const DASH_M = 0.026;
const GAP_M = 0.014;

// A dashed rectangle as flat quads on z = 0, one dash along each side of each corner. Line materials draw dashes and
// widths differently in WebGL and WebGPU, and a mesh draws the same in both. No quads overlap, so opacity is even.
function dashedRectGeometry([[x0, y0], [x1, y1]]: BoundsXY) {
  const positions: number[] = [];
  const quad = (ax: number, ay: number, bx: number, by: number) =>
    positions.push(ax, ay, 0, bx, ay, 0, bx, by, 0, ax, ay, 0, bx, by, 0, ax, by, 0);
  const half = DASH_WIDTH_M / 2;
  // Dashes start and end at the outer corners, and the gaps stretch to fit a whole number between them.
  const dashes = (from: number, to: number): [number, number][] => {
    const count = Math.round((to - from + GAP_M) / (DASH_M + GAP_M));
    if (count < 2) return [[from, to]];
    const step = (to - from - DASH_M) / (count - 1);
    return Array.from({ length: count }, (_, i) => [from + i * step, from + i * step + DASH_M]);
  };
  for (const y of [y0, y1]) for (const [a, b] of dashes(x0 - half, x1 + half)) quad(a, y - half, b, y + half);
  for (const x of [x0, x1])
    for (const [a, b] of dashes(y0 - half, y1 + half))
      quad(x - half, Math.max(a, y0 + half), x + half, Math.min(b, y1 - half));
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  return geometry;
}

function makeRingGeometry(inner: number, outer: number, segments = 64) {
  return new T.RingGeometry(inner, outer, segments);
}

// Lightweight 3D tabletop reach-zone guide, selection ring, yaw rotation knob, and container-drop indicator for Scene Builder.
export class SceneBuilderOverlay {
  readonly scene = new T.Scene();
  readonly group = new T.Group();
  enabled = false;
  private tableTopM = 0.5;
  private selectionGroup = new T.Group();
  private ringMat = new T.MeshBasicMaterial({
    color: COLOR_SELECTED,
    transparent: true,
    opacity: 0.85,
    side: T.DoubleSide,
    depthWrite: false,
  });
  private ringMesh: T.Mesh;
  private fillMat = new T.MeshBasicMaterial({
    color: COLOR_SELECTED,
    transparent: true,
    opacity: 0.12,
    side: T.DoubleSide,
    depthWrite: false,
  });
  private fillMesh: T.Mesh;

  private stemMat = new T.MeshBasicMaterial({
    color: COLOR_SELECTED,
    transparent: true,
    opacity: 0.9,
    side: T.DoubleSide,
    depthWrite: false,
  });
  private stemMesh: T.Mesh;

  private handleMat = new T.MeshBasicMaterial({
    color: COLOR_SELECTED,
    transparent: true,
    opacity: 0.96,
    side: T.DoubleSide,
    depthWrite: false,
  });
  private handleMesh: T.Mesh;
  private handleHitMesh: T.Mesh;

  private containerGroup = new T.Group();
  private containerRingMesh: T.Mesh;
  private containerFillMesh: T.Mesh;

  private reachBounds?: BoundsXY;
  private reachMat = new T.MeshBasicMaterial({
    color: COLOR_SELECTED,
    transparent: true,
    opacity: 0.55,
    side: T.DoubleSide,
    depthWrite: false,
  });
  private reachMesh = new T.Mesh(new T.BufferGeometry(), this.reachMat);

  private selectedName?: string;
  private handleHovered = false;

  constructor() {
    this.group.renderOrder = 20;
    this.group.visible = false;

    this.ringMesh = new T.Mesh(makeRingGeometry(0.92, 1.0), this.ringMat);
    this.fillMesh = new T.Mesh(new T.CircleGeometry(0.92, 48), this.fillMat);
    this.stemMesh = new T.Mesh(new T.PlaneGeometry(1, 0.0045), this.stemMat);
    this.handleMesh = new T.Mesh(new T.CircleGeometry(0.014, 24), this.handleMat);
    // Larger invisible disc around the knob makes grabbing rotation effortless.
    this.handleHitMesh = new T.Mesh(
      new T.CircleGeometry(0.028, 16),
      new T.MeshBasicMaterial({ visible: false, side: T.DoubleSide }),
    );
    this.handleHitMesh.userData.sceneYawHandle = true;
    this.handleMesh.userData.sceneYawHandle = true;

    this.selectionGroup.add(this.fillMesh, this.ringMesh, this.stemMesh, this.handleMesh, this.handleHitMesh);
    this.selectionGroup.visible = false;

    const containerRingMat = new T.MeshBasicMaterial({
      color: COLOR_VALID,
      transparent: true,
      opacity: 0.92,
      side: T.DoubleSide,
      depthWrite: false,
    });
    const containerFillMat = new T.MeshBasicMaterial({
      color: COLOR_VALID,
      transparent: true,
      opacity: 0.16,
      side: T.DoubleSide,
      depthWrite: false,
    });
    this.containerRingMesh = new T.Mesh(makeRingGeometry(0.9, 1.04), containerRingMat);
    this.containerFillMesh = new T.Mesh(new T.CircleGeometry(0.9, 48), containerFillMat);
    this.containerGroup.add(this.containerFillMesh, this.containerRingMesh);
    this.containerGroup.visible = false;

    this.reachMesh.visible = false;
    this.group.add(this.reachMesh, this.selectionGroup, this.containerGroup);
    this.scene.add(this.group);
  }

  setTableTop(tableTopM: number) {
    this.tableTopM = tableTopM;
    this.reachMesh.position.z = tableTopM + 0.0016;
  }

  // The dashed guide around the arms' reach zone. It stays until it is cleared, whatever is selected.
  setReachZone(bounds?: BoundsXY) {
    if (String(bounds) !== String(this.reachBounds)) {
      this.reachBounds = bounds;
      this.reachMesh.geometry.dispose();
      this.reachMesh.geometry = bounds ? dashedRectGeometry(bounds) : new T.BufferGeometry();
      this.reachMesh.position.z = this.tableTopM + 0.0016;
    }
    this.reachMesh.visible = Boolean(bounds);
    this.updateVisibility();
  }

  // Only the operator's Orbit camera draws the reach guide. The Head camera never does, in the viewport or a capture.
  showReachZone(shown: boolean) {
    this.reachMesh.visible = shown && Boolean(this.reachBounds);
  }

  private updateVisibility() {
    this.group.visible = Boolean(this.reachBounds || this.selectionGroup.visible);
    this.enabled = this.group.visible;
  }

  setHandleHover(hovered: boolean) {
    if (this.handleHovered === hovered) return;
    this.handleHovered = hovered;
    const scale = hovered ? 1.24 : 1;
    this.handleMesh.scale.set(scale, scale, 1);
    if (hovered) this.handleMat.color.setHex(COLOR_HANDLE_HOVER);
  }

  setState(state?: SceneRingState) {
    if (!state) {
      this.selectionGroup.visible = false;
      this.containerGroup.visible = false;
      this.selectedName = undefined;
      this.updateVisibility();
      return;
    }
    this.selectionGroup.visible = true;
    this.updateVisibility();
    this.selectedName = state.name;

    const r = Math.max(0.036, state.radiusM);
    const z = this.tableTopM + 0.0022;
    this.selectionGroup.position.set(state.positionM[0], state.positionM[1], z);
    this.ringMesh.scale.set(r, r, 1);
    this.fillMesh.scale.set(r, r, 1);

    const color = !state.valid
      ? COLOR_INVALID
      : state.outsideReach
        ? COLOR_OUTSIDE_REACH
        : state.containerTarget
          ? COLOR_VALID
          : COLOR_SELECTED;
    this.ringMat.color.setHex(color);
    this.fillMat.color.setHex(color);
    this.stemMat.color.setHex(color);
    this.handleMat.color.setHex(this.handleHovered && state.valid ? COLOR_HANDLE_HOVER : color);

    const showHandle = state.yawRad !== undefined && Boolean(state.name);
    this.stemMesh.visible = showHandle;
    this.handleMesh.visible = showHandle;
    this.handleHitMesh.visible = showHandle;
    if (showHandle) {
      const yaw = state.yawRad!;
      const stemLen = 0.032;
      const knobDist = r + stemLen;
      const c = Math.cos(yaw);
      const s = Math.sin(yaw);
      this.stemMesh.scale.set(stemLen, 1, 1);
      this.stemMesh.position.set(c * (r + stemLen * 0.5), s * (r + stemLen * 0.5), 0.0005);
      this.stemMesh.rotation.set(0, 0, yaw);
      this.handleMesh.position.set(c * knobDist, s * knobDist, 0.001);
      this.handleHitMesh.position.set(c * knobDist, s * knobDist, 0.0015);
    }

    if (state.containerTarget) {
      const cr = Math.max(0.05, state.containerTarget.radiusM);
      this.containerGroup.visible = true;
      this.containerGroup.position.set(state.containerTarget.positionM[0], state.containerTarget.positionM[1], z + 0.0008);
      this.containerRingMesh.scale.set(cr, cr, 1);
      this.containerFillMesh.scale.set(cr, cr, 1);
    } else {
      this.containerGroup.visible = false;
    }
  }

  pickYawHandle(raycaster: T.Raycaster): string | undefined {
    if (!this.selectionGroup.visible || !this.handleHitMesh.visible || !this.selectedName) return undefined;
    this.group.updateMatrixWorld(true);
    const hits = raycaster.intersectObject(this.handleHitMesh, false);
    return hits.length > 0 ? this.selectedName : undefined;
  }

  dispose() {
    this.reachMesh.geometry.dispose();
    this.reachMat.dispose();
    this.ringMesh.geometry.dispose();
    this.fillMesh.geometry.dispose();
    this.stemMesh.geometry.dispose();
    this.handleMesh.geometry.dispose();
    this.handleHitMesh.geometry.dispose();
    this.containerRingMesh.geometry.dispose();
    this.containerFillMesh.geometry.dispose();
    this.ringMat.dispose();
    this.fillMat.dispose();
    this.stemMat.dispose();
    this.handleMat.dispose();
    (this.handleHitMesh.material as T.Material).dispose();
    (this.containerRingMesh.material as T.Material).dispose();
    (this.containerFillMesh.material as T.Material).dispose();
  }
}
