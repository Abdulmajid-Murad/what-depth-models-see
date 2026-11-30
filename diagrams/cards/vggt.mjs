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
import { NAME2, X2, every2, tokenizer } from './multiview.mjs';

export default function vggt() {
  const c = card({
    id: 'vggt',
    title: 'VGGT-1B',
    meta: 'multi-view · 1.26B · Mar 2025',
    family: 'E',
    alt:
      'Any number of frames; the first is the reference. A DINOv2 ViT-L/14 with registers, fine-tuned, turns ' +
      'each frame into tokens. A new aggregator of 24 pairs of layers follows: in each pair one layer sees ' +
      'one frame and the next sees all tokens of all frames, 48 layers in all. Two DPT heads read pairs 5, ' +
      '12, 18 and 24 (aggregator layers 10, 24, 36 and 48 with the layer before each) for depth with ' +
      'confidence and for a point map; a camera head reads the camera tokens; a track head follows points. ' +
      'Depth comes with one unknown scale for the whole set. Trained on 17 named datasets, real and synthetic.',
  });
  input(c, {
    pic: 'many',
    ref: true,
    lines: ['N frames', 'the first is the reference', 'width 518 px'],
  });
  tokenizer(c, {
    origin: 'dinov2r',
    name: 'DINOv2-reg ViT-L',
    sub: ['patch 14, per frame', 'fine-tuned'],
  });
  c.names(NAME2, ENC.name, 'aggregator, new', [
    '24 × (frame layer + global layer)',
    'camera + 4 register tokens a frame',
  ]);
  c.stack('agg', X2, ENC.box, {
    layers: 48,
    origin: 'scratch',
    treat: 'new',
    cross: every2(2, 48),
    taps: [10, 24, 36, 48].map((at) => ({ at, span: 2 })),
  });
  across(c, 'every 2nd aggregator layer sees all frames');
  c.head('depth', X0, HEAD.box, 74, 'DPT: depth');
  c.head('points', X0 + 80, HEAD.box, 80, 'DPT: points');
  c.head('cam', X0 + 166, HEAD.box, 80, 'camera head');
  c.head('track', X0 + 252, HEAD.box, 70, 'track head');
  c.text(X0 + 166, HEAD.sub, 'camera tokens', { kind: 'sub' });
  outputs(c, [
    ['depth', ['depth', 'one scale']],
    ['conf', 'confidence'],
    ['points', 'points'],
    ['pose', 'pose'],
    ['focal', ['field', 'of view']],
    ['tracks', 'tracks'],
  ]);
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '17 named',
    data: [
      'real and synthetic 3D sets; labels from sensors,',
      'SfM and renderers',
    ],
    loss: [
      'camera (Huber); depth and points with',
      'uncertainty and gradients; tracks',
    ],
  });
  return c;
}
