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
import { every2 } from './multiview.mjs';

export default function da3() {
  const c = card({
    id: 'da3',
    title: 'DA3 Large 1.1',
    meta: 'multi-view · 411M · Dec 2025',
    family: 'E',
    alt:
      'One frame or many, long side 504 pixels; with three or more the model picks a reference frame. ' +
      'Optional camera poses and intrinsics enter as camera tokens. A plain DINOv2 ViT-L/14, 24 layers, ' +
      'heavily fine-tuned: layers 1 to 9 see one frame, then layers 10, 12 up to 24 see all frames. A dual ' +
      'DPT head reads layers 12, 16, 20 and 24, each joined with the layer before, and gives depth with ' +
      'confidence and a ray map; a camera decoder gives the cameras. Depth comes with one unknown scale. ' +
      'Trained on 22 datasets; the depth of the real ones comes from the Depth Anything 3 teacher.',
  });
  input(c, {
    pic: 'many',
    ref: true,
    lines: ['1 to N frames', 'long side 504 px', 'a reference frame is picked'],
    pills: ['poses, intrinsics'],
  });
  c.names(X0, ENC.name, 'DINOv2 ViT-L/14', [
    '24 layers · width 1024 · fine-tuned',
    'camera token from layer 9',
  ]);
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'tuned',
    cross: every2(10, 24),
    taps: [12, 16, 20, 24].map((at) => ({ at, span: 2 })),
  });
  across(c, 'layers 10, 12 … 24 see all frames');
  c.head('dpt', X0, HEAD.box, 150, 'dual DPT: depth and rays');
  c.head('cam', X0 + 156, HEAD.box, 92, 'camera decoder');
  c.text(X0, HEAD.sub, 'each tap: a global layer and the one before', {
    kind: 'sub',
  });
  outputs(c, [
    ['depth', ['depth', 'one scale']],
    ['conf', 'confidence'],
    ['rays', 'rays'],
    ['pose', 'pose'],
    ['focal', ['field', 'of view']],
  ]);
  training(c, {
    kinds: { synthetic: true, real: true, teacher: true },
    count: '22 sets',
    data: [
      '15 synthetic, 7 real sets; real depth from the',
      'DA3 teacher (20 synthetic sets, Spring too)',
    ],
    loss: ['depth with confidence, rays, points, camera,', 'gradient'],
  });
  return c;
}
