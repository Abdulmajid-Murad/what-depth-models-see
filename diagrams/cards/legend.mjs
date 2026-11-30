import { Card, ORIGINS, P, glyph } from '../kit.mjs';

// The key to the other cards, drawn with the same parts so that it cannot
// drift from them.

const TEXT = 84;
/** Height of the two keys: a little taller than a model card. */
const LH = 596;

export function legendNetworks() {
  const c = new Card({
    id: 'legend-networks',
    title: 'Reading the cards',
    meta: 'key, 1 of 2: networks',
    name: 'Key to the architecture cards: networks and marks',
    h: LH,
    alt:
      'Each network is a row of cells, one cell per layer, at the same scale on every card. The outline color ' +
      'says where its weights came from: DINOv2 green, DINOv2 with registers teal, DINOv3 gold, a ViT trained ' +
      'on ImageNet tan, Stable Diffusion 2 pink, Stable Video Diffusion violet, the Qwen image-edit model' +
      'orange, FLUX red, and a random start white. Solid cells were trained, hollow cells are frozen, hollow ' +
      'cells with a strip at the bottom are frozen with LoRA adapters. A blue band under a cell marks a layer ' +
      'that sees all frames; a hollow band one in which only camera and register tokens cross frames. A tick ' +
      'and a number mark a layer the head reads, counted from 1; a bracket marks two layers read together. A ' +
      'loop arrow means the part runs again. A dashed line through a network marks where features of another ' +
      'network join. A question mark means the source does not say, and the likely case is drawn.',
  });

  c.lane(64, 'where the weights came from');
  let y = 102;
  for (const [origin, label] of Object.entries(ORIGINS)) {
    c.swatch(18, y - 10.5, { origin });
    c.text(
      TEXT,
      y,
      origin === 'scratch' ? 'random start (here, or in VGGT)' : label,
      {
        kind: 'note',
        tone: 'bright',
      },
    );
    y += 18;
  }

  c.lane(264, 'what training did to them');
  y = 302;
  for (const [treat, label] of [
    ['tuned', 'solid: trained (fine-tuned, or new)'],
    ['frozen', 'hollow: frozen'],
    ['lora', 'strip: frozen, with LoRA adapters'],
  ]) {
    c.swatch(18, y - 10.5, { origin: 'dinov2', treat });
    c.text(TEXT, y, label, { kind: 'note', tone: 'bright' });
    y += 18;
  }

  c.lane(358, 'marks');
  c.stack('ex', 18, 384, {
    layers: 8,
    origin: 'dinov2',
    cross: [5, 7],
    register: [3],
    taps: [{ at: 5, span: 2 }, 8],
  });
  c.text(
    TEXT,
    388,
    [
      'one cell is one layer, the first on the left',
      'blue band: the layer sees all frames',
      'hollow band: only camera and register tokens',
      'tick: the head reads this layer, from 1',
      'bracket: two layers read together',
    ],
    { kind: 'note', tone: 'bright', lh: 13.5 },
  );

  y = 476;
  c.head('h1', 18, y - 15, 44, 'head');
  c.text(TEXT, y, 'a head, trained with the model', {
    kind: 'note',
    tone: 'bright',
  });
  y += 26;
  c.head('h2', 18, y - 15, 44, 'VAE', { origin: 'sd2', treat: 'frozen' });
  c.text(TEXT, y, 'a decoder taken from the base model', {
    kind: 'note',
    tone: 'bright',
  });
  y += 26;
  c.head('h3', 18, y - 15, 30, '');
  c.loop('h3', '×3');
  c.text(TEXT, y, 'runs again: steps or iterations', {
    kind: 'note',
    tone: 'bright',
  });
  y += 24;
  c.swatch(18, y - 10.5, { origin: 'scratch' });
  c.add(
    'marks',
    `<path class="dd-fuse" d="M${18 + 2 + 4 * P} ${y - 13}V${y + 6}"/>`,
  );
  c.text(TEXT, y, 'another network’s features join here', {
    kind: 'note',
    tone: 'bright',
  });
  y += 24;
  c.badge(28, y - 3.5);
  c.text(TEXT, y, 'not stated; the likely case is drawn', {
    kind: 'note',
    tone: 'bright',
  });
  return c;
}

export function legendOutputs() {
  const c = new Card({
    id: 'legend-outputs',
    title: 'Reading the cards',
    meta: 'key, 2 of 2: inputs, outputs, training',
    name: 'Key to the architecture cards: inputs, outputs and training',
    h: LH,
    alt:
      'Inputs: a picture is one frame; a stack is several frames, a clip or a set of views; a dashed outline ' +
      'marks the reference frame; scattered pictures are frames in any order; a frame and a field of dots is ' +
      'a frame with noise that the model removes. A dashed pill is an optional input, a solid pill one the ' +
      'model needs. Outputs: amber tiles are depth up to scale and shift: disparity 1/z, depth z, log depth; ' +
      'green tiles are metric: meters m, inverse depth times focal f/z, depth over focal z/f. Blue glyphs are ' +
      'geometry: point map, rays, normals; lilac ones the camera: focal length or field of view, pose; gray ' +
      'ones are extras: confidence, sky, valid pixels, tracks. Training: lit pills say which labels were used: ' +
      'synthetic, real, or labels from a teacher network.',
  });

  c.lane(64, 'input');
  const pic = { w: 26, h: 18 };
  let y = 108;
  const row = (draw, text, step = 26) => {
    draw(y);
    c.text(TEXT, y, text, { kind: 'note', tone: 'bright' });
    y += step;
  };
  row((at) => c.frame(18, at - 13, pic), 'one frame', 32);
  row((at) => c.frames(18, at - 9, pic), 'several frames: a clip or views', 32);
  row(
    (at) => c.frames(18, at - 9, { ...pic, ref: true }),
    'dashed outline: the reference frame',
    32,
  );
  row(
    (at) => {
      c.frame(18, at - 17, { w: 20, h: 14, back: true });
      c.frame(30, at - 11, { w: 20, h: 14 });
      c.frame(42, at - 16, { w: 20, h: 14 });
    },
    'frames in any order',
    28,
  );
  row(
    (at) => {
      c.frame(18, at - 13, pic);
      c.noise(48, at - 13, pic);
    },
    'a frame and noise the model removes',
    26,
  );
  row((at) => c.pill(18, at - 11.5, 'focal'), 'optional input', 22);
  row((at) => c.pill(18, at - 11.5, 'focal', { need: true }), 'needed input');

  c.lane(310, 'output');
  const left = [
    ['disp', 'disparity'],
    ['depth', 'depth'],
    ['log', 'log depth'],
    ['meters', 'meters'],
    ['finv', 'inverse depth × focal'],
    ['zf', 'depth ÷ focal'],
    ['conf', 'confidence'],
    ['sky', 'sky'],
  ];
  const right = [
    ['points', 'point map'],
    ['rays', 'a ray per pixel'],
    ['normals', 'normals'],
    ['focal', 'focal, field of view'],
    ['pose', 'camera pose'],
    ['mask', 'valid pixels'],
    ['tracks', 'point tracks'],
  ];
  left.forEach(([kind, text], i) => {
    const at = 348 + i * 19;
    c.add('nodes', glyph(kind, 28, at - 3.5));
    c.text(44, at, text, { kind: 'note', tone: 'bright' });
  });
  right.forEach(([kind, text], i) => {
    const at = 348 + i * 19;
    c.add('nodes', glyph(kind, 196, at - 3.5));
    c.text(212, at, text, { kind: 'note', tone: 'bright' });
  });
  c.text(
    18,
    510,
    [
      'amber: up to scale and shift (z: up to scale)',
      'green: meters, or meters once the focal is known',
    ],
    { kind: 'note', lh: 13 },
  );

  c.lane(530, 'training');
  c.kinds(TEXT, 538, { synthetic: true, real: true, teacher: true });
  c.text(
    18,
    568,
    [
      'lit: the labels it learned from; synthetic: rendered,',
      'real: sensors, stereo or SfM, teacher: another network',
    ],
    { kind: 'note', lh: 13 },
  );
  return c;
}
