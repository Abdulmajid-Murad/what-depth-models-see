import {
  ENC,
  HEAD,
  across,
  card,
  input,
  outputs,
  training,
} from './shared.mjs';
import { VAE, X1, vaeEncoder } from './diffusion.mjs';

export default function lotus2() {
  const c = card({
    id: 'lotus-2',
    title: 'Lotus-2',
    meta: 'generative, relative · 12B + 2 LoRAs · Oct 2025',
    family: 'C',
    alt:
      'One frame, without noise. The FLUX VAE encodes it; whether it was trained is not stated. The FLUX.1 ' +
      'dev diffusion transformer, about 12 billion parameters, frozen, with a LoRA of rank 128 and 359 ' +
      'million parameters, predicts the depth ' +
      'latent in one step; a local continuity module removes grid artifacts before the VAE decoder. A second ' +
      'LoRA, the detail sharpener, then runs 10 Euler steps. The output is disparity, up to scale and shift. ' +
      'Trained on 59,000 synthetic images from Hypersim and Virtual KITTI.',
  });
  input(c, { lines: ['one frame', 'no noise'] });
  vaeEncoder(c, { origin: 'flux', name: 'FLUX' });
  c.badge(VAE.x + VAE.w - 3, ENC.box - 8);
  c.names(X1, ENC.name, 'FLUX.1 [dev] DiT', [
    'frozen · LoRA rank 128',
    '1 step; a 2nd LoRA sharpens in 10',
  ]);
  c.blob('dit', X1, ENC.box, 150, { origin: 'flux', treat: 'lora' });
  across(c, 'none: one frame at a time');
  c.head('lcm', X1, HEAD.box, 54, 'LCM');
  c.head('dec', X1 + 70, HEAD.box, 120, 'FLUX VAE decoder', {
    origin: 'flux',
    treat: 'frozen',
  });
  c.link('lcm.r', 'dec.l');
  c.text(X1, HEAD.sub, 'local continuity module', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']], { at: [X1 + 130] });
  training(c, {
    kinds: { synthetic: true },
    count: '2 sets',
    data: ['59K synthetic images: Hypersim, Virtual KITTI'],
    loss: [
      'clean-data loss; the sharpener learns a flow',
      'from its coarse output to the ground truth',
    ],
  });
  return c;
}
