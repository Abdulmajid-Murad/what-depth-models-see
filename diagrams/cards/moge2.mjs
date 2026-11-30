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

/** The heads of MoGe-2, which MoGe-3 keeps. Returns the right edge. */
export function mogeHeads(c) {
  c.head('neck', X0, HEAD.box, 150, 'conv neck, 3 heads');
  c.head('scale', X0 + 156, HEAD.box, 70, 'scale MLP');
  c.text(X0, HEAD.sub, 'on the summed taps', { kind: 'sub' });
  c.text(X0 + 156, HEAD.sub, 'class token', { kind: 'sub' });
  return X0 + 226;
}

export const MOGE_OUT = [
  ['points', 'points'],
  ['meters', 'depth'],
  ['focal', 'intrinsics'],
  ['normals', 'normals'],
  ['mask', 'mask'],
];

export default function moge2() {
  const c = card({
    id: 'moge2',
    title: 'MoGe-2 ViT-L',
    meta: 'single image, metric · 331M · Jun 2025',
    family: 'B',
    alt:
      'One frame, aspect kept, at about 3600 tokens. A DINOv2 ViT-L/14, 24 layers, fine-tuned; layers 6, 12, ' +
      '18 and 24 are projected and summed into one map. A convolutional neck with three heads gives an ' +
      'affine-invariant point map, normals and a mask; an MLP on the class token gives the metric scale. ' +
      'Outputs: points and depth in meters, intrinsics, normals, mask. Trained on 24 datasets, 16 synthetic; ' +
      'the depth of the real ones was cleaned by a MoGe trained on synthetic data only.',
  });
  input(c, {
    lines: ['one frame', 'aspect kept, 3600 tokens'],
    pills: ['field of view'],
  });
  c.names(
    X0,
    ENC.name,
    'DINOv2 ViT-L/14',
    '24 layers · width 1024 · fine-tuned',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'tuned',
    taps: [6, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  mogeHeads(c);
  outputs(c, MOGE_OUT);
  training(c, {
    kinds: { synthetic: true, real: true, teacher: true },
    count: '24 sets',
    data: [
      '16 synthetic, 3 LiDAR, 5 SfM sets; real depth',
      'filtered by a MoGe trained on synthetic data',
    ],
    loss: [
      'affine-invariant point losses (global, local),',
      'log scale, normal, mask',
    ],
  });
  return c;
}
