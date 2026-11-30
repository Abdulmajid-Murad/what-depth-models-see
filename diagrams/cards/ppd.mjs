import { BOX_H, P, cellX } from '../kit.mjs';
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

// The generator, and the frozen encoder whose last layer it reads.
const XS = 196;

export default function ppd() {
  const c = card({
    id: 'ppd',
    title: 'Pixel-Perfect Depth',
    meta: 'generative, relative · 500M · Sep 2025',
    family: 'C',
    alt:
      'One frame, scaled to the area of 1024 by 768 pixels, and a field of noise, both in pixels: there is no ' +
      'VAE. A diffusion transformer trained from scratch, 24 layers, the first 12 on patches of 16 pixels and ' +
      'the last 12 on patches of 8. After its layer 12 it reads the last layer of the frozen Depth Anything V2 ' +
      'Large encoder. It removes the noise in 4 steps of flow matching. A linear layer turns tokens into 8 by ' +
      '8 pixel patches of log depth, up to scale and shift. Trained on 125,000 synthetic images from 5 sets.',
  });
  input(c, {
    pic: 'noise',
    lines: ['frame + noise, in pixels', 'area of 1024 × 768'],
  });
  c.names(X0, ENC.name, 'DiT, new', [
    '24 layers · width 1024',
    'patch 16, then 8 from layer 13',
  ]);
  c.stack('dit', X0, ENC.box, {
    layers: 24,
    origin: 'scratch',
    treat: 'new',
    taps: [24],
    fusedAfter: 12,
  });
  c.loop('dit', '×4');
  c.names(XS, ENC.name, 'DAv2-L encoder', ['DINOv2 ViT-L/14', 'frozen']);
  c.stack('sem', XS, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'frozen',
  });
  // The last layer of the frozen encoder joins the generator after its layer 12.
  const y = ENC.box + BOX_H + 8;
  const from = cellX(XS, 24);
  const to = X0 + 2 + 12 * P;
  c.link([from, ENC.box + BOX_H], [to, ENC.box + BOX_H + 1], {
    via: [
      [from, y],
      [to, y],
    ],
  });
  c.text(146, y + 13, 'its last layer, in after layer 12', { kind: 'sub' });
  across(c, 'none: one frame at a time');
  c.head('lin', X0, HEAD.box, 106, 'linear to pixels');
  c.text(X0, HEAD.sub, 'patches of 8 × 8; no VAE', { kind: 'sub' });
  outputs(c, [['log', 'log depth']]);
  training(c, {
    kinds: { synthetic: true },
    count: '5 sets',
    data: [
      '125K synthetic images; the frozen encoder',
      'brings the training of DAv2-L',
    ],
    loss: ['flow matching (MSE on velocity),', 'gradient matching'],
  });
  return c;
}
