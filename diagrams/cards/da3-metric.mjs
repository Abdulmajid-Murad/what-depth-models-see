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

export default function da3Metric() {
  const c = card({
    id: 'da3-metric',
    title: 'DA3 Metric Large',
    meta: 'single image, metric · 334M · Nov 2025',
    family: 'B',
    alt:
      'The network of DA3 Mono Large, trained for metric depth. One frame, long side 504 pixels. A ViT-L/14 ' +
      'of the DINOv2 design, 24 layers, fine-tuned, feeds a DPT head from layers 5, 12, 18 and 24, plus a sky ' +
      'head; by its weights it started from DINOv2 Large. The output is depth in a canonical camera with ' +
      'focal 300 pixels: meters are focal times output over 300, with the focal length in pixels of the ' +
      'resized input. Trained on 14 real metric datasets, with ' +
      'labels from the Depth Anything 3 teacher aligned to the ground truth.',
  });
  input(c, {
    lines: ['one frame', 'long side 504 px'],
    pills: [{ text: 'focal, for meters', need: true }],
  });
  c.names(X0, ENC.name, 'DINOv2 ViT-L/14', [
    '24 layers · width 1024 · fine-tuned',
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
  c.text(X0, HEAD.sub, 'the network of DA3 Mono', { kind: 'sub' });
  outputs(
    c,
    [
      ['zf', ['depth', '÷ focal']],
      ['sky', 'sky'],
    ],
    { rule: 'meters = focal (px of its input) × output / 300' },
  );
  training(c, {
    kinds: { real: true, teacher: true },
    count: '14 sets',
    data: [
      'real metric sets (13 named); labels from the',
      'DA3 teacher, aligned to the ground truth',
    ],
    loss: ['depth, gradient, sky mask'],
  });
  return c;
}
