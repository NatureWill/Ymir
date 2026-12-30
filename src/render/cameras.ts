import type { TCanvas, Workcell, WristCameras } from '../sim/contract';

// The calibration of the nominal station at its 0.40 m mount, which a view falls back to for a workcell package
// prepared before its manifest stated the wrist cameras and the composite observation. A package states its own
// from the robot description of its workcell profile.
export const nominalWristCameras: WristCameras = {
  imageSize: [864, 486],
  left: {
    body: 'AR5-5_08L-W4C6C11_link7',
    focalLengthPx: [309.0339, 308.8247],
    bodyFromCamera: [
      -0.7311204539167484, -0.6688108629300953, -0.1347401628738397, -0.04074056906676415,
      -0.6817436836070958, 0.7085948560934672, 0.18198593291709822, 0.040987105898664965,
      -0.02623798251382416, 0.22491189284824326, -0.9740257741605324, 0.11210981053453802,
      0, 0, 0, 1,
    ],
  },
  right: {
    body: 'AR5-5_08R-W4C1C9-ZY2_link7',
    focalLengthPx: [313.4803, 313.5252],
    bodyFromCamera: [
      0.7247596360179491, -0.669874633522951, -0.1612186259760998, -0.04406223182919909,
      -0.6878394173004625, -0.71703699491277, -0.11284894299116933, -0.04227175183449799,
      -0.04000507476420649, 0.19268088459667185, -0.9804456490311709, 0.11370040254209843,
      0, 0, 0, 1,
    ],
  },
  hiddenParts: ['_link7_visual_', '_flan_link', '_step_part_'],
};
export const nominalTCanvas: TCanvas = {
  width: 448,
  height: 384,
  head: { imageSize: [864, 486], focalLengthPx: 466.6, height: 256, fittedHeight: 252, padY: 2 },
  wrist: { width: 224, fittedHeight: 126, padY: 1 },
};
// The wrist cameras and the composite observation of a workcell: its manifest's, or the nominal calibration.
export const wristCamerasOf = (spec: Pick<Workcell, 'wristCameras'>) => spec.wristCameras ?? nominalWristCameras;
export const tcanvasOf = (spec: Pick<Workcell, 'tcanvas'>) => spec.tcanvas ?? nominalTCanvas;
// The vertical field of view, in degrees, of a pinhole camera with a vertical focal length in pixels of an image
// `height` pixels high.
export const verticalFovDeg = (height: number, focalLengthPx: number) =>
  (2 * Math.atan(height / (2 * focalLengthPx)) * 180) / Math.PI;
