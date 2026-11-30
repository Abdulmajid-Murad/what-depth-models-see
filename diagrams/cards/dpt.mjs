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

export default function dpt() {
  const c = card({
    id: 'dpt',
    title: 'DPT-Large (MiDaS 3.0)',
    meta: 'single image, relative · 342M · 2021',
    family: 'A',
    alt:
      'The ancestor of most heads in this post. One frame at 384 pixels. A ViT-L/16 trained on ImageNet, ' +
      '24 layers, fine-tuned, feeds a DPT head from layers 6, 12, 18 and 24; the class token is projected ' +
      'into the patch tokens. The output is disparity, up to scale and shift. Trained on about 1.4 million ' +
      'images from 10 datasets, with a scale- and shift-invariant loss and gradient matching.',
  });
  input(c, { lines: ['one frame', '384 px'] });
  c.names(
    X0,
    ENC.name,
    'ViT-L/16 from ImageNet',
    '24 layers · width 1024 · fine-tuned',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'imagenet',
    treat: 'tuned',
    taps: [6, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  c.head('dpt', X0, HEAD.box, stackW(24), 'DPT, width 256');
  c.text(X0, HEAD.sub, 'class token projected in', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']]);
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '10 sets',
    data: [
      'MIX 6: about 1.4M images from stereo, SfM,',
      'RGB-D and 2 synthetic sets',
    ],
    loss: [
      'scale-shift invariant on disparity (trimmed),',
      'gradient matching',
    ],
  });
  return c;
}
