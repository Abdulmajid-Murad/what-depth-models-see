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
import { X1, vaeEncoder } from './diffusion.mjs';

const all = (n) => Array.from({ length: n }, (_, i) => i + 1);

export default function dvd() {
  const c = card({
    id: 'dvd',
    title: 'DVD v1.1',
    meta: 'video, relative · 1.4B + LoRA · Apr 2026',
    family: 'D',
    alt:
      'A clip in windows of 45 frames, or 81 in the demo, covering 480 by 640 pixels. The frozen Wan 2.1 3D ' +
      'VAE packs 4 frames into one latent frame. The Wan 2.1 text-to-video diffusion transformer, 1.3B, 30 ' +
      'layers, frozen with LoRA adapters of rank 512, runs once at a fixed time step of 0.5 and without text; ' +
      'every layer attends over the whole window. The frozen VAE decoder gives disparity, up to scale and ' +
      'shift; windows are joined by fitting scale and shift on their overlap. Trained on 367,000 synthetic ' +
      'frames.',
  });
  input(c, {
    pic: 'many',
    lines: [
      'a clip, windows of 45',
      'covers 480 × 640 px',
      'demo: windows of 81',
    ],
  });
  vaeEncoder(c, { origin: 'video', name: 'Wan 3D' });
  c.names(X1, ENC.name, 'Wan 2.1 T2V 1.3B DiT', [
    '30 layers · frozen · LoRA rank 512',
    'one pass at t = 0.5; no text',
  ]);
  c.stack('dit', X1, ENC.box, {
    layers: 30,
    origin: 'video',
    treat: 'lora',
    cross: all(30),
    taps: [30],
  });
  across(c, 'every layer attends over the whole window');
  c.head('dec', X1, HEAD.box, stackW(30), 'Wan VAE decoder', {
    origin: 'video',
    treat: 'frozen',
  });
  c.text(X1, HEAD.sub, 'windows joined by scale and shift', { kind: 'sub' });
  outputs(c, [['disp', 'disparity']], { at: [X1 + 66] });
  training(c, {
    kinds: { synthetic: true },
    count: '3 sets',
    data: [
      '367K synthetic frames: TartanAir, Virtual KITTI',
      '(clips), Hypersim and Virtual KITTI (images)',
    ],
    loss: ['L2 on latents, L1 on their differences in', 'space and in time'],
  });
  return c;
}
