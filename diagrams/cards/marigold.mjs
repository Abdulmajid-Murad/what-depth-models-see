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

export default function marigold() {
  const c = card({
    id: 'marigold',
    title: 'Marigold v1.1',
    meta: 'generative, relative · 950M · May 2025',
    family: 'C',
    alt:
      'One frame, long side 768 pixels, and a field of noise. The frozen Stable Diffusion 2 VAE encodes the ' +
      'frame; the SD 2 U-Net, fine-tuned, with its input layer doubled to take the image and the noisy depth ' +
      'latents together, removes the noise in 4 steps by default, or in 1 step run 10 times for benchmark ' +
      'numbers. The frozen VAE decoder turns the latent into depth; the runs are merged by a median. The ' +
      'output is depth in 0 to 1, up to scale and shift. Trained on 74,000 synthetic images from Hypersim and ' +
      'Virtual KITTI with the diffusion loss.',
  });
  input(c, { pic: 'noise', lines: ['frame + noise', 'long side 768 px'] });
  vaeEncoder(c, { origin: 'sd2', name: 'SD 2' });
  c.names(X1, ENC.name, 'SD 2 U-Net', [
    '866M · fine-tuned · input for 2 latents',
    '4 steps; for numbers 1 step × 10 runs',
  ]);
  c.blob('unet', X1, ENC.box, 130, {
    origin: 'sd2',
    treat: 'tuned',
    shape: 'unet',
  });
  c.loop('unet', '×4');
  across(c, 'none: one frame at a time');
  c.head('dec', X1, HEAD.box, 130, 'SD 2 VAE decoder', {
    origin: 'sd2',
    treat: 'frozen',
  });
  c.text(X1, HEAD.sub, 'mean of 3 channels; median of runs', { kind: 'sub' });
  outputs(c, [['depth', ['depth', 'in 0 to 1']]], { at: [X1 + 65] });
  training(c, {
    kinds: { synthetic: true },
    count: '2 sets',
    data: ['74K synthetic images: Hypersim, Virtual KITTI'],
    loss: ['diffusion loss on latents (v-prediction, MSE)'],
  });
  return c;
}
