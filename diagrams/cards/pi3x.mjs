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

export default function pi3x() {
  const c = card({
    id: 'pi3x',
    title: 'π³X',
    meta: 'multi-view · 1.36B · Dec 2025',
    family: 'E',
    alt:
      'Any number of frames in any order, with no reference frame, up to 255,000 pixels each; optional poses, ' +
      'intrinsics and depth. A DINOv2 ViT-L/14 with registers taken from VGGT, fine-tuned, turns each frame ' +
      'into tokens. A decoder of 36 layers, which π³ took from VGGT, follows: every second layer sees all ' +
      'frames. Its last two layers feed four heads, each a small per-frame decoder: points, confidence, ' +
      'camera, and a metric token that gives an approximate metric scale. Training data are not stated for ' +
      'π³X; π³ was trained on 15 real and synthetic sets.',
  });
  input(c, {
    pic: 'set',
    lines: [
      'N frames, any order',
      'no reference frame',
      'up to 255K pixels each',
    ],
    pills: [['poses', 'intrinsics'], ['depth']],
  });
  tokenizer(c, {
    origin: 'dinov2r',
    name: 'DINOv2-reg ViT-L',
    sub: ['patch 14, from VGGT', 'fine-tuned'],
  });
  c.names(NAME2, ENC.name, 'decoder, from VGGT', [
    '36 layers · width 1024',
    'through π³; fine-tuned',
  ]);
  c.stack('dec', X2, ENC.box, {
    layers: 36,
    origin: 'scratch',
    treat: 'tuned',
    cross: every2(2, 36),
    taps: [{ at: 36, span: 2 }],
  });
  across(c, 'every 2nd decoder layer sees all frames');
  c.head('pts', X0, HEAD.box, 62, 'points');
  c.head('conf', X0 + 68, HEAD.box, 76, 'confidence');
  c.head('cam', X0 + 150, HEAD.box, 64, 'camera');
  c.head('metric', X0 + 220, HEAD.box, 82, 'metric token');
  c.text(X0, HEAD.sub, 'each a small per-frame decoder, then conv or MLP', {
    kind: 'sub',
  });
  outputs(c, [
    ['points', ['points', '≈ meters']],
    ['conf', 'confidence'],
    ['pose', 'pose'],
    ['rays', 'rays'],
  ]);
  training(c, {
    kinds: {},
    count: 'not stated',
    data: [
      'not stated for π³X; π³: 15 real and synthetic',
      'sets, ScanNet and ScanNet++ among them',
    ],
    loss: [
      'π³: point L1 after a scale fit, normal,',
      'confidence, relative pose; π³X: not stated',
    ],
  });
  return c;
}
