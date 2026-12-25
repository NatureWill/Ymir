// Shared by the serve command and the workbench URL. Sensor rendering is independent.
export const viewportRenderers = ['webgl', 'webgpu'] as const;
export type ViewportRenderer = (typeof viewportRenderers)[number];
export function isViewportRenderer(value: unknown): value is ViewportRenderer {
  return viewportRenderers.some((name) => name === value);
}

export interface Presentation {
  tick: number;
  backend: string;
  width: number;
  height: number;
  prepareMs: number;
  latencyMs: number;
  queueMs?: number;
  time: number;
}
