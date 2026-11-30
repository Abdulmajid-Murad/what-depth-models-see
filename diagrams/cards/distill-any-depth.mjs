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

export default function distillAnyDepth() {
  const c = card({
    id: 'distill-any-depth',
    title: 'Distill Any Depth Large',
    meta: 'single image, relative · 335M · Mar 2025',
    family: 'A',
    alt:
      'The network of Depth Anything V2 Large, trained again from its weights on other labels. One frame. ' +
      'A DINOv2 ViT-L/14 encoder, 24 layers, fine-tuned, feeds a DPT head from layers 5, 12, 18 and 24. The ' +
      'output is disparity. Trained on 200,000 unlabeled SA-1B images labeled by two teachers, GenPercept and ' +
      'Depth Anything V2, with distillation losses on shared and local crops, feature alignment and gradients.',
  });
  input(c, { lines: ['one frame'] });
  c.names(
    X0,
    ENC.name,
    'DINOv2 ViT-L/14, from DAv2-L',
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
  c.text(X0, HEAD.sub, 'the head of DAv2-L', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']]);
  training(c, {
    kinds: { real: true, teacher: true },
    count: '1 set',
    data: [
      '200K SA-1B images, labeled by two teachers:',
      'GenPercept (diffusion) and DAv2',
    ],
    loss: [
      'distillation on shared and local crops,',
      'feature alignment, gradient preservation',
    ],
  });
  return c;
}
