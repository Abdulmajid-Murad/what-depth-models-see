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

export default function depthcrafter() {
  const c = card({
    id: 'depthcrafter',
    title: 'DepthCrafter',
    meta: 'video, relative · 1.52B · Sep 2024',
    family: 'D',
    alt:
      'A clip and a field of noise, in windows of up to 110 frames that overlap by 25, long side up to 1024 ' +
      'pixels. The frozen Stable Video Diffusion VAE encodes the frames. The SVD U-Net, 1.52 billion ' +
      'parameters, fine-tuned, with its input widened to take the video and the noisy depth latents ' +
      'together, removes the noise in 5 steps; a frozen CLIP image encoder guides it with each frame, and ' +
      'its temporal layers see the whole window. The frozen VAE decoder gives disparity with one scale and ' +
      'shift for the whole video; windows are joined by blending their latents. Trained in 3 stages on ' +
      'about 200,000 real stereo video clips labeled by a stereo matcher and about 3,000 synthetic clips ' +
      'from DynamicReplica and MatrixCity.',
  });
  input(c, {
    pic: 'clip-noise',
    lines: [
      'a clip + noise',
      'windows of 110, 25 overlap',
      'long side up to 1024 px',
    ],
  });
  vaeEncoder(c, { origin: 'video', name: 'SVD' });
  c.names(X1, ENC.name, 'SVD U-Net', [
    '1.52B · fine-tuned · input for 2 latents',
    '5 steps · a frozen CLIP guides each frame',
  ]);
  c.blob('unet', X1, ENC.box, 130, {
    origin: 'video',
    treat: 'tuned',
    shape: 'unet',
  });
  c.loop('unet', '×5');
  across(c, 'temporal layers see the whole window');
  c.head('dec', X1, HEAD.box, 130, 'SVD VAE decoder', {
    origin: 'video',
    treat: 'frozen',
  });
  c.text(X1, HEAD.sub, 'windows joined by blending latents', { kind: 'sub' });
  outputs(c, [['disp', ['disparity', 'one scale a video']]], { at: [X1 + 65] });
  training(c, {
    kinds: { synthetic: true, real: true, teacher: true },
    data: [
      '~200K real stereo video clips labeled by a',
      'stereo matcher; ~3K synthetic clips (2 sets)',
    ],
    loss: ['denoising loss on latents (EDM), in 3 stages'],
  });
  return c;
}
