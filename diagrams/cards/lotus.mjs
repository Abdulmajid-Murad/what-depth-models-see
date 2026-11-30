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

export default function lotus() {
  const c = card({
    id: 'lotus',
    title: 'Lotus-G',
    meta: 'generative, relative · 951M · Jan 2025',
    family: 'C',
    alt:
      'One frame, long side 768 pixels, and a field of noise. The frozen Stable Diffusion 2 VAE encodes the ' +
      'frame; the SD 2 U-Net, fine-tuned, predicts the clean depth latent in a single step at the last time ' +
      'step, switched by a task embedding between depth and rebuilding the image. The frozen VAE decoder gives ' +
      'disparity, up to scale and shift. This is version 2.1 of the disparity model. Trained on 59,000 ' +
      'synthetic images from Hypersim and Virtual KITTI.',
  });
  input(c, { pic: 'noise', lines: ['frame + noise', 'long side 768 px'] });
  vaeEncoder(c, { origin: 'sd2', name: 'SD 2' });
  c.names(X1, ENC.name, 'SD 2 U-Net', [
    '867M · fine-tuned',
    'one step at t = 1000; a task switch',
  ]);
  c.blob('unet', X1, ENC.box, 130, {
    origin: 'sd2',
    treat: 'tuned',
    shape: 'unet',
  });
  across(c, 'none: one frame at a time');
  c.head('dec', X1, HEAD.box, 130, 'SD 2 VAE decoder', {
    origin: 'sd2',
    treat: 'frozen',
  });
  c.text(X1, HEAD.sub, 'version 2.1, disparity', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']], { at: [X1 + 65] });
  training(c, {
    kinds: { synthetic: true },
    count: '2 sets',
    data: ['59K synthetic images: Hypersim, Virtual KITTI'],
    loss: [
      'MSE on the clean depth latent, and on',
      'rebuilding the image (detail preserver)',
    ],
  });
  return c;
}
