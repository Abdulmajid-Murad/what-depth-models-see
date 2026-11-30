// Every card, in the order of the post: by family, then by date.
import { legendNetworks, legendOutputs } from './legend.mjs';
import lineage from './lineage.mjs';
import dpt from './dpt.mjs';
import dav2 from './dav2.mjs';
import distillAnyDepth from './distill-any-depth.mjs';
import da3Mono from './da3-mono.mjs';
import metric3dV2 from './metric3d-v2.mjs';
import depthpro from './depthpro.mjs';
import unidepthV2 from './unidepth-v2.mjs';
import moge2 from './moge2.mjs';
import da3Metric from './da3-metric.mjs';
import moge3 from './moge3.mjs';
import dp2 from './dp2.mjs';
import lotus from './lotus.mjs';
import marigold from './marigold.mjs';
import ppd from './ppd.mjs';
import lotus2 from './lotus-2.mjs';
import marigoldV2 from './marigold-v2.mjs';
import irisZ from './iris-z.mjs';
import vda from './vda.mjs';
import depthcrafter from './depthcrafter.mjs';
import dvd from './dvd.mjs';
import vggt from './vggt.mjs';
import mapanything from './mapanything.mjs';
import da3 from './da3.mjs';
import pi3x from './pi3x.mjs';
import vggtOmega from './vggt-omega.mjs';
import pi4 from './pi4.mjs';

export const cards = {
  'legend-networks': legendNetworks,
  'legend-outputs': legendOutputs,
  lineage,
  dpt,
  dav2,
  'distill-any-depth': distillAnyDepth,
  'da3-mono': da3Mono,
  'metric3d-v2': metric3dV2,
  depthpro,
  'unidepth-v2': unidepthV2,
  moge2,
  'da3-metric': da3Metric,
  moge3,
  dp2,
  lotus,
  marigold,
  ppd,
  'lotus-2': lotus2,
  'marigold-v2': marigoldV2,
  'iris-z': irisZ,
  vda,
  depthcrafter,
  dvd,
  vggt,
  mapanything,
  da3,
  pi3x,
  'vggt-omega': vggtOmega,
  pi4,
};
