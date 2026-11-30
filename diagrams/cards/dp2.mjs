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

// The focal-length estimator is a separate network.
const XF = 245;

const odd = (from, to) =>
  Array.from({ length: (to - from) / 2 + 1 }, (_, i) => from + 2 * i);

export default function dp2() {
  const c = card({
    id: 'dp2',
    title: 'Depth Pro 2 L',
    meta: 'image and video, metric · 334M · Nov 2026',
    family: 'BD',
    alt:
      'One frame or a clip at native size, padded to a multiple of 32. A DINOv3 ViT-L/16, 24 layers, ' +
      'fine-tuned. The first 9 layers see one frame; from layer 10 every second layer sees the patches of all ' +
      'frames as one sequence, without any frame order. A DPT head with transposed convolutions reads layers ' +
      '6, 12, 18 and 24 and gives inverse depth times focal for each frame. A separate DINOv3 ViT-S/16 ' +
      'estimates the field of view. Sizes S, B, L and H+ have 24, 97, 334 and 872 million parameters. Video ' +
      'runs in windows of 16 frames that overlap by 4, or as a stream that looks back 15 frames. Trained on ' +
      '19 datasets, 17 synthetic, without pseudo-labels.',
  });
  input(c, {
    pic: 'many',
    lines: [
      '1 to N frames',
      'native size, padded to ×32',
      'video: windows of 16, or a stream',
    ],
    pills: ['focal'],
  });
  c.names(X0, ENC.name, 'DINOv3 ViT-L/16', [
    '24 layers · width 1024 · fine-tuned',
    'sizes S, B, L, H+: 24M to 872M',
  ]);
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov3',
    treat: 'tuned',
    cross: odd(10, 24),
    taps: [6, 12, 18, 24],
  });
  c.names(XF, ENC.name, 'focal estimator', ['DINOv3 ViT-S/16', 'fine-tuned']);
  c.stack('fov', XF, ENC.box, {
    layers: 12,
    origin: 'dinov3',
    treat: 'tuned',
    taps: [3, 6, 9, 12],
  });
  across(c, 'layers 10, 12 … 24 see all frames; no order');
  c.head('dpt', X0, HEAD.box, stackW(24), 'DPT, width 256');
  c.head('fovh', XF, HEAD.box, 76, 'FOV head');
  c.text(X0, HEAD.sub, 'transposed convolutions', { kind: 'sub' });
  c.text(XF, HEAD.sub, 'per frame', { kind: 'sub' });
  outputs(
    c,
    [
      ['finv', ['inverse depth', '× focal']],
      ['focal', ['field', 'of view']],
    ],
    { at: [54, XF + 38], rule: 'meters = focal (px) / (width × output)' },
  );
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '19 sets',
    data: [
      '17 synthetic sets, phone video with time-of-flight',
      'depth, Waymo; focal: 92M photos with EXIF',
    ],
    loss: [
      'trimmed L1 (metric), trimmed scale-shift L1,',
      'gradients, multi-view consistency',
    ],
  });
  return c;
}
