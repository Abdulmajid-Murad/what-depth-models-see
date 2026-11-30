// Parts that the cards of diffusion-based models share.
import { BOX_H } from '../kit.mjs';
import { ENC, X0, chain } from './shared.mjs';

/** Left edge and width of the VAE encoder that comes first. */
export const VAE = { x: X0, w: 44 };
/** Left edge of the network after it. */
export const X1 = 72;

/** A VAE encoder at the start of the encoder lane, joined to what follows. */
export function vaeEncoder(
  c,
  { origin, name, treat = 'frozen', note = 'frozen' },
) {
  c.names(VAE.x, ENC.name, 'VAE', [name, note]);
  c.blob('vae', VAE.x, ENC.box, VAE.w, { origin, treat, shape: 'enc' });
  chain(c, VAE.x + VAE.w, X1);
  return { y: ENC.box, h: BOX_H };
}
