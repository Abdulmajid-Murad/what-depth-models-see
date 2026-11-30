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

export default function vda() {
  const c = card({
    id: 'vda',
    title: 'Video Depth Anything L',
    meta: 'video, relative · 385M · Jan 2025',
    family: 'D',
    alt:
      'A clip, in windows of 32 frames, short side 518 pixels; each new window keeps 2 key frames and 8 ' +
      'frames of overlap from the last. The encoder of Depth Anything V2 Large, DINOv2 ViT-L/14, 24 layers, ' +
      'is frozen and sees one frame at a time. Its layers 5, 12, 18 and 24 feed a DPT head with 4 temporal ' +
      'attention layers, which know the order of the frames. The output is disparity with one scale and ' +
      'shift for the whole video. Trained on synthetic video, real stereo video labeled by a stereo matcher ' +
      'and real images labeled by Depth Anything V2 Giant.',
  });
  input(c, {
    pic: 'many',
    lines: [
      'a clip, 32 frames a window',
      'short side 518 px',
      '2 key frames, 8 overlap',
    ],
  });
  c.names(
    X0,
    ENC.name,
    'DINOv2 ViT-L/14, from DAv2-L',
    '24 layers · width 1024 · frozen',
  );
  c.stack('enc', X0, ENC.box, {
    layers: 24,
    origin: 'dinov2',
    treat: 'frozen',
    taps: [5, 12, 18, 24],
  });
  across(c, 'none in the encoder; 4 layers in the head');
  c.head('dpt', X0, HEAD.box, 160, 'DPT + temporal attention', { band: true });
  c.text(X0, HEAD.sub, '4 temporal layers; frame order known', { kind: 'sub' });
  outputs(c, [['disp', ['disparity', 'one scale a video']]], { at: [60] });
  training(c, {
    kinds: { synthetic: true, real: true, teacher: true },
    data: [
      '0.55M synthetic video frames (4 sets); 0.18M',
      'stereo video frames labeled by a stereo matcher;',
      '0.62M real images labeled by DAv2-G',
    ],
    loss: [
      'scale-shift invariant, gradient matching,',
      'temporal gradient matching, distillation',
    ],
  });
  return c;
}
