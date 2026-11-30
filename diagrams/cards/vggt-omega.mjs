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

// Aggregator block b (0-based) is a frame layer (2b+1, 1-based) and a layer
// across frames (2b+2). In blocks 2, 6, 9, 14 and 20 the layer across frames
// links only the camera and register tokens; in the others it is global.
const REGISTER_BLOCKS = [2, 6, 9, 14, 20];
const register = REGISTER_BLOCKS.map((b) => 2 * b + 2);
const global = Array.from({ length: 24 }, (_, b) => b)
  .filter((b) => !REGISTER_BLOCKS.includes(b))
  .map((b) => 2 * b + 2);

export default function vggtOmega() {
  const c = card({
    id: 'vggt-omega',
    title: 'VGGT-Ω 1B',
    meta: 'multi-view · 1.14B · May 2026',
    family: 'E',
    alt:
      'Any number of frames; the first is the reference; about 512 pixels, or 416 for the checkpoint used for ' +
      'numbers. A DINOv3 ViT-L/16, fine-tuned, turns each frame into tokens. A new aggregator of 24 pairs of ' +
      'layers follows: one layer sees one frame, the next looks across frames, globally in 19 pairs and only ' +
      'between camera and register tokens in 5. One dense head, a DPT with pixel shuffle, reads pairs 5, 12, ' +
      '18 and 24 for depth and confidence; a camera head reads the camera and 16 register tokens. Depth comes ' +
      'with one unknown scale. Trained on about 30 public sets, internal sets and some 800,000 internet ' +
      'scenes labeled by structure from motion, with a self-supervised stage on video.',
  });
  input(c, {
    pic: 'many',
    ref: true,
    lines: [
      'N frames',
      'the first is the reference',
      '512 px (416 for numbers)',
    ],
  });
  tokenizer(c, {
    origin: 'dinov3',
    name: 'DINOv3 ViT-L',
    sub: ['patch 16, per frame', 'fine-tuned'],
  });
  c.names(NAME2, ENC.name, 'aggregator, new', [
    '24 × (frame + across) · 16 registers',
    'the 416 checkpoint starts from VGGT',
  ]);
  c.stack('agg', X2, ENC.box, {
    layers: 48,
    origin: 'scratch',
    treat: 'new',
    cross: global,
    register,
    taps: [10, 24, 36, 48].map((at) => ({ at, span: 2 })),
  });
  across(c, '19 global; 5 hollow: special tokens only');
  c.head('dense', X0, HEAD.box, 190, 'dense head: DPT + pixel shuffle');
  c.head('cam', X0 + 196, HEAD.box, 88, 'camera head');
  c.text(X0, HEAD.sub, 'depth and confidence; no point head', { kind: 'sub' });
  c.text(X0 + 196, HEAD.sub, 'one pass', { kind: 'sub' });
  outputs(c, [
    ['depth', ['depth', 'one scale']],
    ['conf', 'confidence'],
    ['pose', 'pose'],
    ['focal', ['field', 'of view']],
  ]);
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '30+ sets',
    data: [
      'public and internal sets; ~800K web scenes',
      'labeled by SfM; a self-supervised stage on video',
    ],
    loss: [
      'camera L1; depth and points with uncertainty',
      'and gradients; matching',
    ],
  });
  return c;
}
