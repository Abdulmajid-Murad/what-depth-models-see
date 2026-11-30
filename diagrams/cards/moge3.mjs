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
import { MOGE_OUT, mogeHeads } from './moge2.mjs';

export default function moge3() {
  const c = card({
    id: 'moge3',
    title: 'MoGe-3 ViT-L',
    meta: 'single image, metric · 370M · Aug 2026',
    family: 'B',
    alt:
      'MoGe-2 with a refiner. One frame, aspect kept, at about 3600 tokens. The DINOv2 ViT-L/14 of MoGe-2, ' +
      '24 layers, fine-tuned further, read at layers 6, 12, 18 and 24. The MoGe-2 heads give a first point ' +
      'map; a sparse 3D U-Net then refines its log depth on a shell of voxels, three times by default, and ' +
      'the last step is the output. Outputs as MoGe-2: metric points and depth, intrinsics, normals, mask. Trained ' +
      'on 25 datasets, 17 synthetic; the refiner learns from synthetic data only.',
  });
  input(c, {
    lines: ['one frame', 'aspect kept, 3600 tokens'],
    pills: ['field of view'],
  });
  c.names(
    X0,
    ENC.name,
    'DINOv2 ViT-L/14, from MoGe-2',
    '24 layers · width 1024 · fine-tuned',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'tuned',
    taps: [6, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  c.head('neck', X0, HEAD.box, 108, 'MoGe-2 heads');
  c.head('ref', X0 + 128, HEAD.box, 140, 'sparse 3D U-Net refiner');
  c.link('neck.r', 'ref.l');
  c.loop('ref', '×3');
  c.text(X0, HEAD.sub, 'as in MoGe-2', { kind: 'sub' });
  c.text(X0 + 128, HEAD.sub, 'log-depth voxel shell', {
    kind: 'sub',
  });
  outputs(c, MOGE_OUT);
  training(c, {
    // the real sets carry depth completed by a teacher, as in MoGe-2 (configs/train/v3.json: depth_completed)
    kinds: { synthetic: true, real: true, teacher: true },
    count: '25 sets',
    data: [
      '17 synthetic, 8 real sets; the refiner learns',
      'from synthetic data only',
    ],
    loss: [
      'point losses (global, local), edge angle,',
      'scale, normal, mask; at every step',
    ],
  });
  return c;
}
