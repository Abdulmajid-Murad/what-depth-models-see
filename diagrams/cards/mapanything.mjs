import {
  ENC,
  HEAD,
  X0,
  across,
  card,
  input,
  outputs,
  training,
} from './shared.mjs';
import { NAME2, X2, tokenizer } from './multiview.mjs';

const odd = (from, to) =>
  Array.from({ length: (to - from) / 2 + 1 }, (_, i) => from + 2 * i);

export default function mapanything() {
  const c = card({
    id: 'mapanything',
    title: 'MapAnything',
    meta: 'multi-view, metric · 1.23B · Jan 2026',
    family: 'E',
    alt:
      'Any number of frames, 518 pixels; the first is the reference. Optional intrinsics, poses and depth ' +
      'are encoded and added to the tokens. The first 24 layers of a DINOv2 ViT-G/14, width 1536, ' +
      'fine-tuned, encode each frame; 16 more layers, started from layers 25 to 40 of the same ViT-G, ' +
      'alternate: layers 1, 3 up to 15 see all frames and a scale token. A DPT head reads the encoder output ' +
      'and multi-view layers 8, 12 and 16 for rays, depth, confidence and a mask; a pose head and an MLP on ' +
      'the scale token complete metric depth and cameras. The Apache weights were trained on 6 datasets, ' +
      'Spring among them; the other weights on 13.',
  });
  input(c, {
    pic: 'many',
    ref: true,
    lines: ['N frames', 'the first is the reference', '518 px'],
    pills: [['intrinsics', 'poses'], ['depth']],
  });
  tokenizer(c, {
    origin: 'dinov2',
    name: 'DINOv2 ViT-G/14',
    sub: ['layers 1–24 · 1536', 'fine-tuned'],
    taps: [24],
  });
  c.names(NAME2, ENC.name, 'multi-view, 16 layers', [
    'from ViT-G layers 25–40',
    'fine-tuned',
  ]);
  c.stack('mv', X2, ENC.box, {
    layers: 16,
    origin: 'dinov2',
    treat: 'tuned',
    cross: odd(1, 15),
    taps: [8, 12, 16],
  });
  across(c, 'every 2nd multi-view layer sees all frames');
  c.head('dpt', X0, HEAD.box, 172, 'DPT: rays, depth, conf., mask');
  c.head('pose', X0 + 178, HEAD.box, 66, 'pose head');
  c.head('scale', X0 + 250, HEAD.box, 70, 'scale MLP');
  c.text(X0 + 250, HEAD.sub, 'scale token', { kind: 'sub' });
  outputs(c, [
    ['meters', 'depth'],
    ['rays', 'rays'],
    ['pose', 'pose'],
    ['conf', 'confidence'],
    ['mask', 'mask'],
  ]);
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '6 sets',
    data: [
      'Apache weights: 6 sets, Spring and ScanNet++',
      'among them; the other weights: 13 sets',
    ],
    loss: [
      'log-space losses on points, rays, pose, depth,',
      'scale; normals and gradients on synthetic',
    ],
  });
  return c;
}
