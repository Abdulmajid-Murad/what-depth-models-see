import { BOX_H, cellX } from '../kit.mjs';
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

export default function metric3dV2() {
  const c = card({
    id: 'metric3d-v2',
    title: 'Metric3D v2 ViT-L',
    meta: 'single image, metric · 412M · Jan 2024',
    family: 'B',
    alt:
      'One frame, fitted into 616 by 1064 pixels and padded. A DINOv2 ViT-L/14 with 4 registers, 24 layers, ' +
      'fine-tuned. The decoder reads only the last layer, four times, and the class token: a DPT-style ' +
      'reassembly, then a ConvGRU that refines depth and normals 8 times. Outputs: depth in a canonical ' +
      'camera with focal 1000 pixels, normals and confidence; meters need the focal length. Trained on 18 ' +
      'datasets, 16 real and 2 synthetic.',
  });
  input(c, {
    lines: ['one frame', 'fit into 616 × 1064, padded'],
    pills: [{ text: 'focal, for meters', need: true }],
  });
  c.names(
    X0,
    ENC.name,
    'DINOv2-reg ViT-L/14',
    '24 layers · width 1024 · 4 registers · fine-tuned',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2r',
    treat: 'tuned',
    taps: [24],
    tapText: '24, read 4 times',
  });
  c.badge(cellX(X0, 24) + 50, ENC.box + BOX_H + 25);
  across(c, 'none: one frame at a time');
  c.head('dec', X0, HEAD.box, 150, 'DPT-style + ConvGRU');
  c.loop('dec', '×8');
  c.text(X0, HEAD.sub, 'refines depth and normals together', { kind: 'sub' });
  outputs(
    c,
    [
      ['zf', ['depth', '÷ focal']],
      ['normals', 'normals'],
      ['conf', 'confidence'],
    ],
    { rule: 'meters = output × focal (px) / 1000' },
  );
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '18 sets',
    data: [
      'about 16M images, 16 real and 2 synthetic sets,',
      'all mapped to one canonical camera',
    ],
    loss: [
      'SILog, virtual normal, pair-wise normal,',
      'random-proposal normalization; normal losses',
    ],
  });
  return c;
}
