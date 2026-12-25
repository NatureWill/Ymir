import { expect, test } from 'bun:test';
import { isViewportRenderer, viewportRenderers } from '../src/web/viewport';

test('viewport rendering accepts only Three.js browser renderers', () => {
  expect(isViewportRenderer('webgl')).toBe(true);
  expect(isViewportRenderer('webgpu')).toBe(true);
  expect(isViewportRenderer('path')).toBe(false);
  expect(isViewportRenderer('auto')).toBe(false);
  expect(viewportRenderers).toEqual(['webgl', 'webgpu']);
});
