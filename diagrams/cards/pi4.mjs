import { BOX_H } from '../kit.mjs';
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

// From the released code and weights (yyfz/Pi4 at ee0d1f0, yyfz233/Pi4):
// the encoder keeps 18 layers of a ViT-L/16 and hands on layers 12 and 18;
// the geometry decoder is one frame layer and one global layer, run 16
// times with the same weights, then one readout layer per frame. A second
// decoder of the same shape, run 8 times, feeds the tracker and the mask of
// moving objects, and runs only when a query frame is given. The paper
// (arXiv 2611.23144) names DINOv3 as the encoder's start and does not say
// where the decoder's weights start: drawn as new, with a question mark.
export default function pi4() {
  const c = card({
    id: 'pi4',
    title: 'π⁴',
    meta: 'multi-view · 499M · Nov 2026',
    family: 'E',
    alt:
      'Any number of frames in any order, with no reference frame, long side 512 pixels; optionally the ' +
      'index of a query frame, for tracking. A DINOv3 ViT-L/16, cut to its first 18 layers and fine-tuned, ' +
      'turns each frame into tokens; layers 12 and 18 are handed on. A decoder of only two layers follows, ' +
      'one that sees one frame and one that sees all frames; the pair runs 16 times with the same weights, ' +
      'then one more layer reads each frame out. Where its weights start is not stated; it is drawn as new. ' +
      'Convolutional heads give points and confidence for each frame, and a sparse 3D U-Net refines the ' +
      'points; a camera head gives the pose, and a metric head one scale to meters for the whole set. With ' +
      'a query frame, a second decoder of the same shape runs 8 times and feeds a tracker and a mask of ' +
      'moving objects. Trained on 60 real and synthetic sets, Spring among them, and on internet videos ' +
      'labeled by an earlier checkpoint of the model.',
  });
  input(c, {
    pic: 'set',
    lines: ['N frames, any order', 'no reference frame', 'long side 512 px'],
    pills: ['query frame'],
  });
  tokenizer(c, {
    origin: 'dinov3',
    name: 'DINOv3 ViT-L',
    sub: ['18 of its 24 layers', 'patch 16; fine-tuned'],
    layers: 18,
    taps: [12, 18],
  });
  c.names(NAME2, ENC.name, 'looped decoder, new', [
    'a frame layer, then a global layer',
    'run 16 times · then 1 readout layer',
  ]);
  c.stack('dec', X2, ENC.box, {
    layers: 2,
    origin: 'scratch',
    treat: 'new',
    cross: [2],
  });
  c.badge(X2 - 2, ENC.box + BOX_H + 2);
  c.loop('dec', '×16');
  across(c, 'the global layer sees all frames, 16 times');
  c.head('pts', X0, HEAD.box, 52, 'points');
  c.head('ref', X0 + 64, HEAD.box, 56, 'refiner');
  c.link('pts.r', 'ref.l');
  c.head('cam', X0 + 128, HEAD.box, 58, 'camera');
  c.head('met', X0 + 192, HEAD.box, 48, 'scale');
  c.head('mot', X0 + 246, HEAD.box, 76, 'motion branch');
  c.text(
    X0,
    HEAD.sub,
    'refiner: sparse 3D U-Net · motion: 2nd looped decoder, ×8',
    { kind: 'sub' },
  );
  outputs(
    c,
    [
      ['points', ['points', '≈ meters']],
      ['conf', 'confidence'],
      ['pose', 'pose'],
      ['tracks', 'tracks'],
    ],
    { rule: 'one scale to meters per set · tracks need a query frame' },
  );
  training(c, {
    kinds: { synthetic: true, real: true, teacher: true },
    count: '60 sets',
    data: [
      'real and synthetic, Spring among them; internet',
      'videos labeled by an earlier checkpoint',
    ],
    loss: [
      'points, their gradients, camera, rays, matching,',
      'metric scale; tracks, visibility, moving mask',
    ],
  });
  return c;
}
