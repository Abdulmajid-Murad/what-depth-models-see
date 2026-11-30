import { stackW } from '../kit.mjs';
import {
  ENC,
  HEAD,
  across,
  card,
  input,
  outputs,
  training,
} from './shared.mjs';

// Three ViT-L encoders side by side; they run in parallel, not one after the other.
const XS = [16, 127, 238];

export default function depthpro() {
  const c = card({
    id: 'depthpro',
    title: 'Depth Pro',
    meta: 'single image, metric · 952M · Oct 2024',
    family: 'B',
    alt:
      'One frame, squashed to 1536 by 1536 pixels and cut into 35 tiles of 384 pixels at three scales. Three ' +
      'ViT-L/16 encoders started from DINOv2 and were fine-tuned: a patch encoder for the tiles, read at ' +
      'layers 6, 12 and 24; an image encoder for the whole image at 384 pixels; and a field-of-view encoder. ' +
      'A multi-resolution DPT-like decoder of width 256 with transposed convolutions gives inverse depth times ' +
      'focal; a field-of-view head gives the focal length. Meters are focal over width times output. Trained ' +
      'on 21 datasets, synthetic and real; no teacher is named.',
  });
  input(c, {
    lines: [
      'one frame',
      'squashed to 1536 × 1536',
      '35 tiles of 384, 3 scales',
    ],
    pills: ['focal'],
  });
  const names = [
    ['patch encoder', 'on the 35 tiles'],
    ['image encoder', 'whole image, 384'],
    ['FOV encoder', 'for the focal'],
  ];
  const taps = [[6, 12, 24], [24], [24]];
  XS.forEach((x, i) => {
    c.names(x, ENC.name, names[i][0], ['DINOv2 ViT-L/16', names[i][1]]);
    c.stack(`e${i}`, x, ENC.box, {
      layers: 24,
      origin: 'dinov2',
      treat: 'tuned',
      taps: taps[i],
    });
  });
  across(c, 'none: one frame at a time');
  c.head(
    'dec',
    XS[0],
    HEAD.box,
    XS[1] + stackW(24) - XS[0],
    'decoder, width 256, DPT-like',
  );
  c.head('fov', XS[2], HEAD.box, stackW(24), 'FOV head');
  c.text(XS[0], HEAD.sub, 'merges tiles; transposed convolutions', {
    kind: 'sub',
  });
  c.text(XS[2], HEAD.sub, '+ decoder features', { kind: 'sub' });
  outputs(
    c,
    [
      ['finv', ['inverse depth', '× focal']],
      ['focal', ['field', 'of view']],
    ],
    { at: [54, XS[2] + 53], rule: 'meters = focal (px) / (width × output)' },
  );
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '21 sets',
    data: [
      'synthetic and real sets, no teacher named;',
      'the FOV head also learns from photos',
    ],
    loss: [
      'L1 on inverse depth, gradients; then on',
      'synthetic only: L1, L2, gradients · FOV: L2',
    ],
  });
  return c;
}
