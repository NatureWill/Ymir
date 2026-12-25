import * as T from 'three';
import type { Vec3 } from '../sim/contract';
import type { TeleopHandState, TeleopSide, TeleopState, TeleopTargetSide } from '../task/teleop';

export type GizmoKind = 'xy' | 'z' | 'rot-bend' | 'rot-sway' | 'rot-twist';
export type OverlayDensity = 'off' | 'minimal' | 'full';

export interface GizmoHit {
  side: TeleopSide | 'coop';
  kind: GizmoKind;
}

const COLORS: Record<TeleopSide, number> = { left: 0x2563eb, right: 0xea580c };
const COOP_COLOR = 0x0d9488;
const UNREACHABLE_COLOR = 0xdc2626;
const HELD_COLOR = 0x16a34a;
const TOUCH_COLOR = 0xd97706;
const ROT_COLORS = {
  'rot-bend': 0xef4444,
  'rot-sway': 0x10b981,
  'rot-twist': 0x3b82f6,
} as const;

interface HandGizmo {
  side: TeleopSide;
  root: T.Group;
  target: T.Group;
  sphere: T.Mesh;
  ring: T.Mesh;
  zHandle: T.Group;
  zHit: T.Mesh;
  zShaft: T.Mesh;
  zCone: T.Mesh;
  rotGroup: T.Group;
  rotRings: Record<'rot-bend' | 'rot-sway' | 'rot-twist', { mesh: T.Mesh; mat: T.MeshBasicMaterial }>;
  axisLine: T.Line;
  dropLine: T.Line;
  footRing: T.Mesh;
  tetherLine: T.Line;
  sphereMat: T.MeshBasicMaterial;
  ringMat: T.MeshBasicMaterial;
  zMat: T.MeshBasicMaterial;
  dropMat: T.LineBasicMaterial;
  footMat: T.MeshBasicMaterial;
  tetherMat: T.LineBasicMaterial;
}

interface CoopGizmo {
  root: T.Group;
  sphere: T.Mesh;
  ring: T.Mesh;
  zHandle: T.Group;
  bar: T.Line;
  sphereMat: T.MeshBasicMaterial;
  ringMat: T.MeshBasicMaterial;
  zMat: T.MeshBasicMaterial;
}

function makeLine(color: number, opacity: number) {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3));
  const material = new T.LineBasicMaterial({ color, transparent: true, opacity, depthTest: false });
  const line = new T.Line(geometry, material);
  line.frustumCulled = false;
  return { line, material };
}

function setLinePoints(line: T.Line, a: Vec3, b: Vec3) {
  const pos = line.geometry.getAttribute('position') as T.BufferAttribute;
  pos.setXYZ(0, a[0], a[1], a[2]);
  pos.setXYZ(1, b[0], b[1], b[2]);
  pos.needsUpdate = true;
}

export class TeleopOverlay {
  readonly scene = new T.Scene();
  private readonly hands: Record<TeleopSide, HandGizmo>;
  private readonly coop: CoopGizmo;
  private readonly hoverGroup = new T.Group();
  private readonly hoverFoot: T.Mesh;
  private readonly hoverBall: T.Mesh;
  private readonly hoverStem: T.Line;
  private readonly hoverMat: T.MeshBasicMaterial;
  private readonly hoverStemMat: T.LineBasicMaterial;
  private readonly pickables: T.Object3D[] = [];
  enabled = false;
  private density: OverlayDensity = 'minimal';
  private hovered: GizmoHit | undefined;
  private dragging: GizmoHit | undefined;
  private lastState: TeleopState | undefined;
  private selected: TeleopTargetSide = 'left';
  private tableTopM = 0.5;

  constructor() {
    this.hands = {
      left: this.createHand('left'),
      right: this.createHand('right'),
    };
    this.coop = this.createCoop();
    this.hoverMat = new T.MeshBasicMaterial({
      color: COLORS.left,
      transparent: true,
      opacity: 0.72,
      depthTest: false,
      side: T.DoubleSide,
    });
    this.hoverFoot = new T.Mesh(new T.RingGeometry(0.009, 0.011, 28), this.hoverMat);
    this.hoverBall = new T.Mesh(
      new T.SphereGeometry(0.004, 12, 10),
      new T.MeshBasicMaterial({
        color: COLORS.left,
        transparent: true,
        opacity: 0.5,
        depthTest: false,
      }),
    );
    const stem = makeLine(COLORS.left, 0.45);
    this.hoverStem = stem.line;
    this.hoverStemMat = stem.material;
    this.hoverGroup.add(this.hoverFoot, this.hoverBall, this.hoverStem);
    this.hoverGroup.visible = false;
    this.scene.add(this.hoverGroup);
  }

  private createHand(side: TeleopSide): HandGizmo {
    const color = COLORS[side];
    const root = new T.Group();
    const target = new T.Group();

    // Tiny pinpoint center dot + invisible hit sphere so it never occludes grasped objects or fingertips.
    const sphereMat = new T.MeshBasicMaterial({ color, transparent: true, opacity: 0.55, depthTest: false });
    const sphere = new T.Mesh(new T.SphereGeometry(0.0036, 14, 10), sphereMat);
    sphere.userData = { teleop: { side, kind: 'xy' } satisfies GizmoHit };
    const xyHit = new T.Mesh(
      new T.SphereGeometry(0.013, 12, 10),
      new T.MeshBasicMaterial({ visible: false }),
    );
    xyHit.userData = sphere.userData;
    sphere.add(xyHit);

    // Hairline hollow reticle ring so you see straight through to the fingertips & object.
    const ringMat = new T.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.42,
      side: T.DoubleSide,
      depthTest: false,
    });
    const ring = new T.Mesh(new T.RingGeometry(0.0125, 0.0143, 36), ringMat);
    ring.userData = { teleop: { side, kind: 'xy' } satisfies GizmoHit };

    const zHandle = new T.Group();
    const zMat = new T.MeshBasicMaterial({ color, transparent: true, opacity: 0.55, depthTest: false });
    const zShaft = new T.Mesh(new T.CylinderGeometry(0.0011, 0.0011, 0.036, 8), zMat);
    zShaft.rotation.x = Math.PI / 2;
    zShaft.position.z = 0.032;
    const zCone = new T.Mesh(new T.ConeGeometry(0.0044, 0.012, 12), zMat);
    zCone.rotation.x = Math.PI / 2;
    zCone.position.z = 0.054;
    const zHit = new T.Mesh(
      new T.CylinderGeometry(0.014, 0.014, 0.056, 10),
      new T.MeshBasicMaterial({ visible: false }),
    );
    zHit.rotation.x = Math.PI / 2;
    zHit.position.z = 0.04;
    zHit.userData = { teleop: { side, kind: 'z' } satisfies GizmoHit };
    zShaft.userData = zHit.userData;
    zCone.userData = zHit.userData;
    zHandle.add(zShaft, zCone, zHit);

    // 3 orthogonal hairline 3D rotation rings around the active pivot (shown only in Full density).
    const rotGroup = new T.Group();
    const makeRing = (kind: 'rot-bend' | 'rot-sway' | 'rot-twist', radius: number) => {
      const mat = new T.MeshBasicMaterial({
        color: ROT_COLORS[kind],
        transparent: true,
        opacity: 0.3,
        depthTest: false,
      });
      const mesh = new T.Mesh(new T.TorusGeometry(radius, 0.0012, 8, 44), mat);
      const hit = new T.Mesh(
        new T.TorusGeometry(radius, 0.0075, 6, 28),
        new T.MeshBasicMaterial({ visible: false }),
      );
      const data = { teleop: { side, kind } satisfies GizmoHit };
      mesh.userData = data;
      hit.userData = data;
      mesh.add(hit);
      if (kind === 'rot-bend') mesh.rotation.y = Math.PI / 2;
      else if (kind === 'rot-sway') mesh.rotation.x = Math.PI / 2;
      rotGroup.add(mesh);
      this.pickables.push(mesh, hit);
      return { mesh, mat };
    };
    const rotRings = {
      'rot-bend': makeRing('rot-bend', 0.032),
      'rot-sway': makeRing('rot-sway', 0.036),
      'rot-twist': makeRing('rot-twist', 0.028),
    };

    const { line: axisLine } = makeLine(0xffffff, 0.45);
    target.add(sphere, ring, zHandle, rotGroup, axisLine);

    const drop = makeLine(color, 0.32);
    const footMat = new T.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.32,
      side: T.DoubleSide,
      depthTest: false,
    });
    const footRing = new T.Mesh(new T.RingGeometry(0.0075, 0.0092, 28), footMat);
    const tether = makeLine(0xffffff, 0.32);

    root.add(target, drop.line, footRing, tether.line);
    root.visible = false;
    this.scene.add(root);
    this.pickables.push(sphere, xyHit, ring, zHit, zShaft, zCone);

    return {
      side,
      root,
      target,
      sphere,
      ring,
      zHandle,
      zHit,
      zShaft,
      zCone,
      rotGroup,
      rotRings,
      axisLine,
      dropLine: drop.line,
      footRing,
      tetherLine: tether.line,
      sphereMat,
      ringMat,
      zMat,
      dropMat: drop.material,
      footMat,
      tetherMat: tether.material,
    };
  }

  private createCoop(): CoopGizmo {
    const root = new T.Group();
    const sphereMat = new T.MeshBasicMaterial({ color: COOP_COLOR, transparent: true, opacity: 0.6, depthTest: false });
    const sphere = new T.Mesh(new T.SphereGeometry(0.0042, 14, 10), sphereMat);
    sphere.userData = { teleop: { side: 'coop', kind: 'xy' } satisfies GizmoHit };
    const xyHit = new T.Mesh(
      new T.SphereGeometry(0.014, 12, 10),
      new T.MeshBasicMaterial({ visible: false }),
    );
    xyHit.userData = sphere.userData;
    sphere.add(xyHit);

    const ringMat = new T.MeshBasicMaterial({
      color: COOP_COLOR,
      transparent: true,
      opacity: 0.45,
      side: T.DoubleSide,
      depthTest: false,
    });
    const ring = new T.Mesh(new T.RingGeometry(0.014, 0.016, 32), ringMat);
    ring.userData = { teleop: { side: 'coop', kind: 'xy' } satisfies GizmoHit };

    const zHandle = new T.Group();
    const zMat = new T.MeshBasicMaterial({ color: COOP_COLOR, transparent: true, opacity: 0.58, depthTest: false });
    const zShaft = new T.Mesh(new T.CylinderGeometry(0.0012, 0.0012, 0.036, 8), zMat);
    zShaft.rotation.x = Math.PI / 2;
    zShaft.position.z = 0.032;
    const zCone = new T.Mesh(new T.ConeGeometry(0.0046, 0.012, 12), zMat);
    zCone.rotation.x = Math.PI / 2;
    zCone.position.z = 0.054;
    const zHit = new T.Mesh(
      new T.CylinderGeometry(0.014, 0.014, 0.056, 10),
      new T.MeshBasicMaterial({ visible: false }),
    );
    zHit.rotation.x = Math.PI / 2;
    zHit.position.z = 0.04;
    zHit.userData = { teleop: { side: 'coop', kind: 'z' } satisfies GizmoHit };
    zShaft.userData = zHit.userData;
    zCone.userData = zHit.userData;
    zHandle.add(zShaft, zCone, zHit);

    const bar = makeLine(COOP_COLOR, 0.35).line;
    const handleGroup = new T.Group();
    handleGroup.name = 'coop-handle';
    handleGroup.add(sphere, ring, zHandle);
    root.add(handleGroup, bar);
    root.visible = false;
    this.scene.add(root);
    this.pickables.push(sphere, xyHit, ring, zHit, zShaft, zCone);

    return { root, sphere, ring, zHandle, bar, sphereMat, ringMat, zMat };
  }

  setDensity(density: OverlayDensity) {
    this.density = density;
    if (this.lastState) this.update(this.lastState, this.selected);
  }

  setTableTop(tableTopM: number) {
    this.tableTopM = tableTopM;
    if (this.lastState) this.update(this.lastState, this.selected);
  }

  setHighlight(hovered?: GizmoHit, dragging?: GizmoHit) {
    this.hovered = hovered;
    this.dragging = dragging;
    if (this.lastState) this.update(this.lastState, this.selected);
  }

  setHover(surface?: { point: Vec3; hover: Vec3; side: TeleopSide; object?: string }) {
    if (!this.enabled || this.density === 'off' || !surface || this.dragging) {
      this.hoverGroup.visible = false;
      return;
    }
    const color = surface.object ? 0x111827 : COLORS[surface.side];
    this.hoverMat.color.setHex(COLORS[surface.side]);
    this.hoverMat.opacity = surface.object ? 0.65 : 0.45;
    (this.hoverBall.material as T.MeshBasicMaterial).color.setHex(COLORS[surface.side]);
    this.hoverStemMat.color.setHex(color);
    this.hoverFoot.position.set(surface.point[0], surface.point[1], surface.point[2] + 0.0015);
    this.hoverBall.position.set(surface.hover[0], surface.hover[1], surface.hover[2]);
    setLinePoints(this.hoverStem, [surface.point[0], surface.point[1], surface.point[2] + 0.0015], surface.hover);
    this.hoverGroup.visible = true;
  }

  update(state: TeleopState | undefined, selected: TeleopTargetSide) {
    this.lastState = state;
    this.selected = selected;
    this.enabled = !!state;
    if (!state || this.density === 'off') {
      this.hands.left.root.visible = false;
      this.hands.right.root.visible = false;
      this.coop.root.visible = false;
      this.hoverGroup.visible = false;
      return;
    }
    const showRot = this.density === 'full';
    this.updateHand(this.hands.left, state.left, selected === 'left' || selected === 'both', showRot && selected === 'left');
    this.updateHand(this.hands.right, state.right, selected === 'right' || selected === 'both', showRot && selected === 'right');

    const showCoop = selected === 'both';
    this.coop.root.visible = showCoop;
    if (showCoop) {
      const l = state.left.target;
      const r = state.right.target;
      const mid: Vec3 = [(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5, (l[2] + r[2]) * 0.5];
      const handle = this.coop.root.getObjectByName('coop-handle')!;
      handle.position.set(mid[0], mid[1], mid[2]);
      setLinePoints(this.coop.bar, l, r);
      const activeDrag = this.dragging?.side === 'coop' ? this.dragging.kind : undefined;
      const activeHover = this.hovered?.side === 'coop' ? this.hovered.kind : undefined;
      this.coop.sphere.scale.setScalar(activeDrag === 'xy' || activeHover === 'xy' ? 1.45 : 1);
      this.coop.zHandle.visible = this.density === 'full' || activeDrag === 'z' || activeHover === 'z';
      this.coop.zHandle.scale.setScalar(activeDrag === 'z' || activeHover === 'z' ? 1.15 : 1);
    }
  }

  private updateHand(g: HandGizmo, hand: TeleopHandState, isSelected: boolean, showRotRings: boolean) {
    g.root.visible = true;
    const [tx, ty, tz] = hand.target;
    const [ax, ay, az] = hand.actual;
    g.target.position.set(tx, ty, tz);

    const baseColor = !hand.reachable ? UNREACHABLE_COLOR : COLORS[g.side];
    const activeDrag = this.dragging?.side === g.side ? this.dragging.kind : undefined;
    const activeHover = this.hovered?.side === g.side ? this.hovered.kind : undefined;

    const xyEmphasized = activeDrag === 'xy' || activeHover === 'xy';
    const zEmphasized = activeDrag === 'z' || activeHover === 'z';
    const interacting = Boolean(activeDrag || activeHover);
    // Auto-fade when touching/holding an object so grasp contact stays 100% unobstructed.
    const fade = !interacting && (hand.contact || hand.held) ? 0.42 : 1;

    const sphereColor = !hand.reachable
      ? UNREACHABLE_COLOR
      : hand.held
        ? HELD_COLOR
        : hand.contact
          ? TOUCH_COLOR
          : baseColor;
    g.sphereMat.color.setHex(sphereColor);
    g.sphereMat.opacity = (xyEmphasized ? 0.92 : isSelected ? 0.62 : 0.35) * fade;
    g.sphere.scale.setScalar(xyEmphasized ? 1.45 : isSelected ? 1 : 0.85);

    g.ringMat.color.setHex(baseColor);
    g.ringMat.opacity = (xyEmphasized ? 0.88 : isSelected ? 0.45 : 0.2) * fade;
    g.ring.scale.setScalar(xyEmphasized ? 1.15 : 1);

    // Show Z arrow only in Full mode or when hovering/dragging it, keeping Minimal uncluttered.
    g.zHandle.visible = this.density === 'full' || zEmphasized;
    g.zMat.color.setHex(zEmphasized ? 0x111827 : baseColor);
    g.zMat.opacity = (zEmphasized ? 0.95 : isSelected ? 0.55 : 0.3) * fade;
    g.zHandle.scale.setScalar(zEmphasized ? 1.15 : isSelected ? 1 : 0.85);

    // Orient the 3 rotation rings to the hand's working axes (Full mode only).
    g.rotGroup.visible = showRotRings;
    if (showRotRings) {
      const m = new T.Matrix4().makeBasis(
        new T.Vector3(...hand.axes[0]),
        new T.Vector3(...hand.axes[1]),
        new T.Vector3(...hand.axes[2]),
      );
      g.rotGroup.quaternion.setFromRotationMatrix(m);
      for (const kind of ['rot-bend', 'rot-sway', 'rot-twist'] as const) {
        const em = activeDrag === kind || activeHover === kind;
        g.rotRings[kind].mat.opacity = em ? 0.92 : 0.26 * fade;
        g.rotRings[kind].mesh.scale.setScalar(em ? 1.1 : 1);
      }
    }

    const axis = hand.axes[0];
    g.axisLine.visible = this.density === 'full' || xyEmphasized;
    if (g.axisLine.visible) {
      setLinePoints(
        g.axisLine,
        [-axis[0] * 0.016, -axis[1] * 0.016, -axis[2] * 0.016],
        [axis[0] * 0.016, axis[1] * 0.016, axis[2] * 0.016],
      );
    }

    const floorZ = Math.min(this.tableTopM, tz);
    setLinePoints(g.dropLine, [tx, ty, tz], [tx, ty, floorZ + 0.001]);
    g.dropMat.color.setHex(baseColor);
    g.dropMat.opacity = (isSelected ? 0.32 : 0.16) * fade;
    g.footRing.position.set(tx, ty, floorZ + 0.0015);
    g.footMat.color.setHex(baseColor);
    g.footMat.opacity = (isSelected ? 0.35 : 0.16) * fade;

    const dist = Math.hypot(tx - ax, ty - ay, tz - az);
    g.tetherLine.visible = dist > 0.008;
    if (g.tetherLine.visible) {
      setLinePoints(g.tetherLine, [ax, ay, az], [tx, ty, tz]);
      g.tetherMat.color.setHex(!hand.reachable ? UNREACHABLE_COLOR : 0xffffff);
      g.tetherMat.opacity = !hand.reachable ? 0.78 : 0.32;
    }
  }

  pick(raycaster: T.Raycaster): GizmoHit | undefined {
    if (!this.enabled || this.density === 'off') return;
    this.scene.updateMatrixWorld(true);
    const visiblePickables = this.pickables.filter((o) => {
      let cur: T.Object3D | null = o;
      while (cur) {
        if (!cur.visible) return false;
        cur = cur.parent;
      }
      return true;
    });
    const hits = raycaster.intersectObjects(visiblePickables, false);
    for (const hit of hits) {
      const info = hit.object.userData.teleop as GizmoHit | undefined;
      if (info) return info;
    }
  }

  dispose() {
    this.scene.traverse((node) => {
      if (node instanceof T.Mesh || node instanceof T.Line) {
        node.geometry.dispose();
        const mats = Array.isArray(node.material) ? node.material : [node.material];
        for (const m of mats) m.dispose();
      }
    });
  }
}
