import {
  ENC,
  HEAD,
  across,
  card,
  input,
  outputs,
  training,
} from './shared.mjs';
import { X1, vaeEncoder } from './diffusion.mjs';

export default function marigoldV2() {
  const c = card({
    id: 'marigold-v2',
    title: 'Marigold V2',
    meta: 'generative, relative · 20B + LoRA · Sep 2026',
    family: 'C',
    alt:
      'One frame at native resolution. The frozen VAE of Qwen-Image-Edit-2509 encodes it; its diffusion ' +
      'transformer, 60 layers and about 20 billion parameters, frozen and stored in 4 bits, carries LoRA adapters of rank 128 ' +
      'and maps the image latent to the depth latent in one pass. The VAE decoder, fine-tuned in a second ' +
      'stage, gives log depth, up to scale and shift. Trained on about 74,000 synthetic images from Hypersim ' +
      'and Virtual KITTI 2.',
  });
  input(c, { lines: ['one frame', 'native resolution'] });
  vaeEncoder(c, { origin: 'edit', name: 'Qwen' });
  c.names(X1, ENC.name, 'Qwen-Image-Edit MMDiT', [
    '60 layers · frozen, in 4 bits',
    'LoRA rank 128 · one pass',
  ]);
  c.stack('dit', X1, ENC.box, {
    layers: 60,
    origin: 'edit',
    treat: 'lora',
    taps: [60],
  });
  across(c, 'none: one frame at a time');
  c.head('dec', X1, HEAD.box, 130, 'Qwen VAE decoder', {
    origin: 'edit',
    treat: 'tuned',
  });
  c.text(X1, HEAD.sub, 'fine-tuned in stage 2', { kind: 'sub' });
  outputs(c, [['log', 'log depth']], { at: [X1 + 65] });
  training(c, {
    kinds: { synthetic: true },
    count: '2 sets',
    data: ['74K synthetic images: Hypersim, Virtual KITTI 2'],
    loss: [
      'flow on latents, L1, gradient, DINOv3 features',
      'of the depth map; then Sinkhorn matching',
    ],
  });
  return c;
}
