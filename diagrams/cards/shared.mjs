// Positions and blocks that every card shares, so that the same part sits in
// the same place on each of them and two cards can be read side by side.

import { BOX_H, Card, W } from '../kit.mjs';

/** Height of every model card. */
export const H = 560;

/** Top of each lane. */
export const LANE = {
  input: 64,
  encoder: 132,
  head: 282,
  output: 352,
  train: 448,
};

/** Rows inside the encoder lane. */
export const ENC = {
  name: LANE.encoder + 31, // name of a network; up to two lines of details under it
  box: LANE.encoder + 62, // top of the boxes
  across: LANE.encoder + 138, // the line that says what crosses frames
};

/** Left edge of the first box in the encoder lane. */
export const X0 = 20;

/** Rows inside the other lanes. */
export const IN = { pic: LANE.input + 30, text: LANE.input + 38 };
export const HEAD = { box: LANE.head + 26, sub: LANE.head + 61 };
export const OUT = { glyph: LANE.output + 34, rule: LANE.output + 82 };

/** The frame of a card: header and the five lanes. */
export function card({ id, title, meta, family, notRun, alt, name }) {
  const c = new Card({ id, title, meta, family, notRun, h: H, alt, name });
  c.lane(LANE.input, 'input');
  c.lane(LANE.encoder, 'encoder');
  c.lane(LANE.head, 'head');
  c.lane(LANE.output, 'output');
  c.lane(LANE.train, 'training');
  return c;
}

/**
 * The input lane. pic: 'one' (a frame), 'noise' (a frame and noise),
 * 'many' (a stack), 'clip-noise' (a stack and noise), 'set' (frames in no
 * order). `ref` marks the first frame
 * as the reference. `lines` describe it; `pills` are extra inputs, one row
 * per entry: a string (optional input), { text, need: true } (one the model
 * cannot do without), or an array of those side by side.
 */
export function input(
  c,
  { pic = 'one', ref = false, lines = [], pills = [], sign = '+' },
) {
  const y = IN.pic;
  let textX = 76;
  if (pic === 'one') c.frame(18, y);
  else if (pic === 'noise') {
    c.frame(18, y);
    c.sign(60, y + 15.5, sign);
    c.noise(68, y);
    textX = 116;
  } else if (pic === 'many') {
    c.frames(18, y + 2, { ref });
    textX = 80;
  } else if (pic === 'clip-noise') {
    c.frames(18, y + 2, { ref });
    c.sign(70, y + 17.5, sign);
    c.noise(78, y + 2);
    textX = 126;
  } else if (pic === 'set') {
    c.set(18, y);
    textX = 80;
  }
  const [first, ...rest] = lines;
  if (first) c.text(textX, IN.text, first, { kind: 'label' });
  if (rest.length) c.text(textX, IN.text + 13, rest, { kind: 'sub' });
  // Pills sit at the right, from the top of the picture down.
  let row = LANE.input + 24;
  for (const entry of pills) {
    let right = W - 18;
    for (const p of (Array.isArray(entry) ? entry : [entry]).reverse()) {
      const { text, need = false } = typeof p === 'string' ? { text: p } : p;
      right -= c.pill(right, row, text, { need, anchor: 'end' }) + 5;
    }
    row += 21;
  }
}

/** The line under the encoder that says what crosses between frames. */
export function across(c, text) {
  c.text(18, ENC.across, 'across frames', { kind: 'tag' });
  c.text(108, ENC.across, text, { kind: 'note' });
}

/** A connector between two boxes of the encoder lane that run one after the other. */
export function chain(c, x1, x2) {
  const y = ENC.box + BOX_H / 2;
  c.add('edges', `<path class="dd-e" d="M${x1} ${y}H${x2}"/>`);
}

/** Slot centres of the output strip. */
export const SLOT = [45, 99, 153, 207, 261, 315];

/**
 * The output lane: items are [kind, label] with label a string or two lines.
 * `at` gives slot positions other than the first ones; `rule` is a line under
 * the strip, e.g. how to get meters.
 */
export function outputs(c, items, { at, rule } = {}) {
  items.forEach(([kind, label], i) => {
    c.out(at ? at[i] : SLOT[i], OUT.glyph, kind, label);
  });
  if (rule) c.text(18, OUT.rule, rule, { kind: 'note' });
}

/**
 * The training lane: three pills for the kinds of labels, a count of
 * datasets, then the data and the loss in words.
 */
export function training(c, { kinds, count, data, loss }) {
  const y = LANE.train + 8;
  const end = c.kinds(84, y, kinds);
  if (count) c.text(end + 4, y + 10.8, count, { kind: 'sub', tone: 'bright' });
  c.facts(LANE.train + 38, [
    ['data', data],
    ['loss', loss],
  ]);
}
