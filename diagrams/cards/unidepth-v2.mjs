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

export default function unidepthV2() {
  const c = card({
    id: 'unidepth-v2',
    title: 'UniDepth V2 ViT-L',
    meta: 'single image, metric · 354M · Feb 2025',
    family: 'B',
    alt:
      'One frame, padded to an aspect ratio between 0.5 and 2.5 and resized to 0.2 to 0.6 megapixels. A ' +
      'ViT-L/14 that by its weights continues Depth Anything V2 Large (itself from DINOv2), 24 layers, ' +
      'fine-tuned at a tenth of the learning rate, read at layers 6, 12, 18 and ' +
      '24. A camera head turns the class tokens into intrinsics and a ray per pixel; a depth head of its own ' +
      'design, conditioned on the rays, gives log distance and confidence. A known camera can replace the ' +
      'predicted rays. Outputs are metric: depth, points, intrinsics, rays and confidence. Trained on 23 ' +
      'public datasets, 16 million images.',
  });
  input(c, {
    lines: ['one frame', '0.2 to 0.6 MP, padded', 'to aspect 0.5 to 2.5'],
    pills: ['camera'],
  });
  c.names(
    X0,
    ENC.name,
    'ViT-L/14 from Depth Anything V2 L',
    '24 layers · width 1024 · fine-tuned, LR ÷ 10',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'tuned',
    taps: [6, 12, 18, 24],
  });
  across(c, 'none: one frame at a time');
  c.head('cam', X0, HEAD.box, 92, 'camera head');
  c.head('depth', X0 + 118, HEAD.box, 140, 'depth head, on the rays');
  c.link('cam.r', 'depth.l');
  c.text(X0, HEAD.sub, 'class tokens', { kind: 'sub' });
  c.text(X0 + 118, HEAD.sub, 'patch tokens; not DPT', { kind: 'sub' });
  outputs(c, [
    ['meters', 'depth'],
    ['points', 'points'],
    ['focal', 'intrinsics'],
    ['rays', 'rays'],
    ['conf', 'confidence'],
  ]);
  training(c, {
    kinds: { synthetic: true, real: true },
    count: '23 sets',
    data: ['16M images from 23 public sets'],
    loss: [
      'SILog, edge-guided scale-shift invariant,',
      'geometric invariance, camera rays, confidence',
    ],
  });
  return c;
}
