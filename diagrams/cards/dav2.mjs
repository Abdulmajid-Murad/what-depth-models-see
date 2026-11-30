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

export default function dav2() {
  const c = card({
    id: 'dav2',
    title: 'Depth Anything V2 Large',
    meta: 'single image, relative · 335M · Jun 2024',
    family: 'A',
    alt:
      'One frame, resized so that its short side is 518 pixels. A DINOv2 ViT-L/14 encoder, 24 layers, ' +
      'fine-tuned, feeds a DPT head from layers 5, 12, 18 and 24. The output is disparity, up to scale and ' +
      'shift. The model is a student trained on 62 million real images labeled by a larger Depth Anything V2 ' +
      'teacher, which was trained on synthetic images only.',
  });
  input(c, { lines: ['one frame', 'short side 518 px'] });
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
    taps: [5, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  c.head('dpt', X0, HEAD.box, stackW(24), 'DPT, width 256');
  c.text(X0, HEAD.sub, 'bilinear upsampling', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']]);
  training(c, {
    // the released students learned from the teacher's labels only (on real images): legend, 'the labels it learned from'
    kinds: { teacher: true },
    count: '8 sets',
    data: [
      '62M real images, labeled by a DAv2 ViT-G teacher',
      'trained on 595K synthetic images (5 sets)',
    ],
    loss: [
      'scale-shift invariant, gradient matching,',
      'feature alignment to DINOv2',
    ],
  });
  return c;
}
