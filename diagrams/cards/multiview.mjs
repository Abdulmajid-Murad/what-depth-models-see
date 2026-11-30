// Parts that the multi-view cards share.
import { ENC, X0, chain } from './shared.mjs';
import { stackW } from '../kit.mjs';

/** Left edge of the second network of the encoder lane, and of its name. */
export const X2 = 131;
export const NAME2 = 145;

/** Even layers from `from` to `to`: every second layer. */
export const every2 = (from, to) =>
  Array.from(
    { length: Math.floor((to - from) / 2) + 1 },
    (_, i) => from + 2 * i,
  );

/** The per-frame image encoder that comes first, joined to the next network. */
export function tokenizer(
  c,
  { origin, treat = 'tuned', name, sub, taps = [], layers = 24 },
) {
  c.names(X0, ENC.name, name, sub);
  c.stack('tok', X0, ENC.box, { layers, origin, treat, taps });
  chain(c, X0 + stackW(layers), X2);
}
