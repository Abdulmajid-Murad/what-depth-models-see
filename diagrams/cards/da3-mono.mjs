import { stackW } from '../kit.mjs';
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

export default function da3Mono() {
  const c = card({
    id: 'da3-mono',
    title: 'DA3 Mono Large',
    meta: 'single image, relative · 334M · Nov 2025',
    family: 'A',
    alt:
      'One frame, long side 504 pixels. A ViT-L/14 of the DINOv2 design, 24 layers, feeds a DPT head from ' +
      'layers 5, 12, 18 and 24, plus a sky head. By its weights it started from DINOv2 Large. The output is ' +
      'depth, not disparity, up to scale and shift, and a sky mask. It is a student of the Depth Anything 3 ' +
      'teacher, which was trained on 20 synthetic datasets, Spring among them.',
  });
  input(c, { lines: ['one frame', 'long side 504 px'] });
  c.names(X0, ENC.name, 'DINOv2 ViT-L/14', [
    '24 layers · width 1024 · trained',
    'from DINOv2 L (by its weights)',
  ]);
  const enc = c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'tuned',
    taps: [5, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  c.head('dpt', X0, HEAD.box, stackW(24), 'DPT, width 256');
  c.head('sky', X0 + stackW(24) + 6, HEAD.box, 64, 'sky head');
  c.text(X0, HEAD.sub, 'depth = exp(output)', { kind: 'sub' });
  outputs(c, [
    ['depth', 'depth'],
    ['sky', 'sky'],
  ]);
  training(c, {
    kinds: { teacher: true },
    data: [
      'images labeled by the DA3 teacher (set not',
      'stated); teacher: 20 synthetic sets, Spring too',
    ],
    loss: [
      'gradient, global-local, normal, sky, object',
      '(the teacher’s loss)',
    ],
  });
  return c;
}
