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

export default function irisZ() {
  const c = card({
    id: 'iris-z',
    title: 'Iris-Z small',
    meta: 'generative, relative · 9.1B · Nov 2026',
    family: 'C',
    alt:
      'The smaller of two models; the larger is built on FLUX.2 dev, with 32 billion parameters. One frame ' +
      'at 512 or 1024 pixels and a field of noise. The frozen FLUX.2 VAE encodes the frame; the FLUX.2 ' +
      'klein transformer, 9.1 billion parameters, fully fine-tuned, holds the image and depth tokens in one ' +
      'sequence and removes the noise in 4 steps. I ran one seed; the paper takes the median of 10 for its ' +
      'numbers. The frozen VAE decoder gives log distance along the ray, up to scale and shift; the small ' +
      'model has no separate value for sky. ' +
      'Trained on about 3.8 million frames with depth, real, rendered and generated, from sources that are ' +
      'not named.',
  });
  input(c, { pic: 'noise', lines: ['frame + noise', '512 or 1024 px'] });
  vaeEncoder(c, { origin: 'flux', name: 'FLUX.2' });
  c.names(X1, ENC.name, 'FLUX.2 [klein]', [
    '9.1B · fine-tuned',
    'image and depth in one sequence',
  ]);
  c.blob('dit', X1, ENC.box, 150, { origin: 'flux', treat: 'tuned' });
  c.loop('dit', '×4');
  across(c, 'none: one frame at a time');
  c.head('dec', X1, HEAD.box, 150, 'FLUX.2 VAE decoder', {
    origin: 'flux',
    treat: 'frozen',
  });
  c.text(X1, HEAD.sub, '1 seed here; its paper: median of 10', { kind: 'sub' });
  // no sky output: only Iris-Z big keeps +1 for sky; the small model uses the full range (paper §4.2)
  outputs(c, [['log', ['log', 'distance']]], { at: [X1 + 77] });
  training(c, {
    kinds: { synthetic: true, real: true },
    data: [
      '3.8M frames with depth: real, rendered and',
      'generated; the sources are not named',
    ],
    loss: ['flow matching, L1 on the decoded depth'],
  });
  return c;
}
