// What the teachers know of the workcell's hands. Postures are in the hand's joint order: the thumb's four joints
// from the palm outward, then for the index, middle, ring and little finger the flexion and abduction at the knuckle
// and the two joints beyond it. Every value is a constant in radians, so Bun and a browser issue the same targets.
export interface Hand {
  // The two ends of the precision grip's synergy. OPEN preshapes the grip from above. PINCH is where the thumb,
  // index and middle pads first hold a 50 mm block.
  open: number[];
  pinch: number[];
  // What a digit adds per unit of closure past its first touch.
  press: number[];
  // Where all five digits close to around a round object.
  around: number[];
  // The loose curl of an idle hand.
  rest: number[];
  // Gap between the thumb's and a finger's tip frames at pad contact, beyond the width they hold.
  padM: number;
  // The contain teacher's clasp around a bottle's neck: its open and closed ends and what a digit adds per unit of
  // closure past its first touch.
  clasp: { spread: number[]; wrap: number[]; press: number[] };
  // The hook the hammer and two-handed lift teachers take a handle with, open and hooked.
  hook: { open: number[]; hook: number[] };
  // The two-handed lift teacher's hand under a pot's grip bar, before and after it curls round the bar.
  cup: { cup: number[]; grip: number[] };
  // The hand that points its index fingertip down to nudge a piece or press a part.
  point: number[];
  // The piano teacher's hand hovering over the keys.
  hover: number[];
}
const radians = (degrees: number[]) => degrees.map((d) => (d * Math.PI) / 180);

// The workcell's Wuji v2 hand.
// PINCH follows the posture measured in the grasps of a model policy route that stacks 50 mm blocks, with the index finger
// curled further so that its pad meets the face beside the middle finger's.
// OPEN opens the way a person preshapes a precision grip from above: the thumb swings out, and the knuckles extend
// while the finger joints stay bent, so the pads keep facing each other, part by like amounts and arch over the
// block's edge. The ring and little finger are spread enough to stay clear of each other.
// In PRESS the thumb keeps closing along the synergy. A finger curls its two outer joints, which presses the pad
// against the face and keeps the rest of the finger off the object's top edge.
// AROUND draws the ring and little finger in beside the middle finger, as that model policy route holds a can.
const wujiPinch = radians([47, -29, 11, 2, 24, -7, 36, 30, 33, -10, 33, 35, 28, -6, 32, 33, 22, -4, 20, 25]);
// The hook's fingers, the same at each of the four.
const fingers = (mcp: number, pip: number, dip: number) => [mcp, 0, pip, dip, mcp, 0, pip, dip, mcp, 0, pip, dip, mcp, 0, pip, dip];
export const wuji: Hand = {
  open: radians([26, -48, 36, 10, 0, -2, 48, 38, 5, -4, 44, 36, 2, -5, 40, 33, 0, -5, 25, 25]),
  pinch: wujiPinch,
  press: radians([21, 19, -25, -8, 4, 0, 16, 10, 4, 0, 16, 10, 4, 0, 16, 10, 4, 0, 16, 10]),
  around: [...wujiPinch.slice(0, 12), ...radians([34, -11, 38, 35, 34, -17, 45, 10])],
  rest: radians([30, -34, 22, 6, 16, -4, 28, 18, 20, -4, 32, 26, 20, -4, 32, 26, 16, -4, 24, 22]),
  padM: 0.0115,
  // The clasp's SPREAD opens the hand wider than the precision grip's OPEN: the thumb swings further out and the
  // knuckles extend while the finger joints stay bent, so the pads keep facing the neck. WRAP is the closed end:
  // the thumb as the precision grip holds a block, the ring and little finger drawn in beside the middle one as a
  // hand closes around a can. In PRESS the thumb keeps closing along the synergy, and a finger flexes at its
  // knuckle, its strongest joint, and curls its two outer joints, which presses the pad against the neck.
  clasp: {
    spread: radians([16, -56, 34, 10, -12, -2, 46, 36, -10, -4, 42, 34, -10, -5, 38, 32, -10, -5, 26, 24]),
    wrap: radians([47, -29, 11, 2, 24, -7, 36, 30, 33, -10, 33, 35, 34, -11, 38, 35, 34, -17, 45, 10]),
    press: radians([21, 19, -25, -8, 12, 0, 12, 8, 12, 0, 12, 8, 12, 0, 12, 8, 12, 0, 12, 8]),
  },
  // The thumb of the hook stays as the precision grip holds a block. OPEN reaches the four fingers out and down
  // beyond a handle's far side, nearly straight. HOOK hangs them from the knuckles and curls them under the
  // handle, as a person carries a bucket by its bail: the middle phalanges rise a little from the proximal ones
  // toward the fingertips, so the handle settles into the corner at the PIP joints. A load there pulls along the
  // proximal phalanges instead of turning the knuckles, and the corner holds the handle by normal force, which
  // does not creep as a friction pinch does.
  hook: {
    open: radians([47, -29, 11, 2, ...fingers(20, 10, 5)]),
    hook: radians([47, -29, 11, 2, ...fingers(50, 115, 30)]),
  },
  // Under a pot's grip bar the hand is palm up and its fingers rise through the loop between the bar and the pot.
  // CUP holds the middle phalanges upright to rise past the bar's inner side, with the thumb back out of the way.
  // GRIP curls them loosely round the bar's inner side, so that the bar settles onto the knuckles and the proximal
  // phalanges, which carry it by normal force, and lays the thumb above the bar along it. The index knuckle stands
  // higher than the others in that pose, so the other three fingers flex more at the knuckle to bring their PIP
  // corners level with the index finger's, and less at the PIP joint so their tips clear the bar. The fingers
  // close together a little, because four fingers side by side are about as wide as the loop.
  cup: {
    cup: radians([-20, 0, 0, 0, 50, 10, 110, -5, 70, 4, 95, 0, 66, -6, 95, 0, 64, -15, 95, 0]),
    grip: radians([20, 0, 0, 0, 50, 10, 105, 15, 70, 4, 95, 10, 66, -6, 95, 10, 64, -15, 95, 10]),
  },
  // The pointing hand's index finger bends gently so that, with the back of the hand tilted 45 degrees toward the
  // fingers, its last joint points almost straight down. The other fingers curl into the palm and the thumb tucks
  // against them, more than 30 mm above the index tip.
  point: radians([40, -10, 40, 40, 10, 0, 15, 10, 70, -5, 90, 60, 70, -5, 90, 60, 70, -7, 90, 60]),
  // Over the keys the fingers are only slightly curled, so that bending a knuckle moves the fingertip mostly down:
  // a more curled finger swings back along the key instead. The thumb lies beside the index finger at the height
  // of the finger pads, about 50 mm closer to the wrist than the fingertips.
  hover: radians([60, 15, -20, 0, 15, 0, 35, 21, 15, 0, 35, 21, 15, 0, 35, 21, 15, 0, 35, 21]),
};
