import { Card, W } from '../kit.mjs';

// The lineage of the models in the post, as a graph in the style of a git
// log: one row per model, oldest at the top, the base models first. Each
// model sits on a lane; an edge runs down its parent's lane and bends into
// the child's lane just above the child. Solid edges, in the color of the
// base, mean "uses the weights of"; dashed gray ones mean "builds on". Rows
// are in order of release, not to scale: years with many models get more
// room. Dates come from Hub commit histories and papers.
// Every model drawn full size ran; π³ (not run) and π³X (run, but not in the
// post) are drawn small because π⁴ descends from them. Metric3D v2,
// MapAnything and DVD have cards but never ran, so they are not in the graph.

const LANE0 = 20;
const LANE_STEP = 8.5;
const LABEL = 158;
const ROW = 17;
const lx = (lane) => LANE0 + lane * LANE_STEP;

// Rows, top to bottom. kind: base | model | minor | year.
// For models: lane, family (one or two letters), date as shown.
const ROWS = [
  { kind: 'year', text: 'base models' },
  {
    id: 'imagenet',
    kind: 'base',
    lane: 0,
    origin: 'imagenet',
    name: 'ViT trained on ImageNet',
  },
  { id: 'dinov2', kind: 'base', lane: 2, origin: 'dinov2', name: 'DINOv2' },
  {
    id: 'dinov2r',
    kind: 'base',
    lane: 7,
    origin: 'dinov2r',
    name: 'DINOv2 with registers',
  },
  { id: 'dinov3', kind: 'base', lane: 6, origin: 'dinov3', name: 'DINOv3' },
  {
    id: 'sd2',
    kind: 'base',
    lane: 9,
    origin: 'sd2',
    name: 'Stable Diffusion 2',
  },
  {
    id: 'qwen',
    kind: 'base',
    lane: 11,
    origin: 'edit',
    name: 'Qwen-Image-Edit-2509',
  },
  { id: 'flux1', kind: 'base', lane: 12, origin: 'flux', name: 'FLUX.1 [dev]' },
  {
    id: 'svd',
    kind: 'base',
    lane: 13,
    origin: 'video',
    name: 'Stable Video Diffusion',
  },
  { id: 'flux2', kind: 'base', lane: 14, origin: 'flux', name: 'FLUX.2' },
  { kind: 'year', text: '2021' },
  { id: 'dpt', lane: 0, family: 'A', name: 'DPT-Large', date: 'Mar 2021' },
  { kind: 'year', text: '2022 and 2023: none here' },
  { kind: 'year', text: '2024' },
  {
    id: 'dav2',
    lane: 0,
    family: 'A',
    name: 'Depth Anything V2',
    date: 'Jun 2024',
  },
  {
    id: 'depthcrafter',
    lane: 13,
    family: 'D',
    name: 'DepthCrafter',
    date: 'Sep 2024',
  },
  { id: 'depthpro', lane: 4, family: 'B', name: 'Depth Pro', date: 'Oct 2024' },
  { kind: 'year', text: '2025' },
  { id: 'lotus', lane: 10, family: 'C', name: 'Lotus', date: 'Jan 2025' },
  {
    id: 'vda',
    lane: 1,
    family: 'D',
    name: 'Video Depth Anything',
    date: 'Jan 2025',
  },
  {
    id: 'unidepth',
    lane: 3,
    family: 'B',
    name: 'UniDepth V2',
    date: 'Feb 2025',
  },
  {
    id: 'distill',
    lane: 1,
    family: 'A',
    name: 'Distill Any Depth',
    date: 'Mar 2025',
  },
  { id: 'vggt', lane: 7, family: 'E', name: 'VGGT', date: 'Mar 2025' },
  {
    id: 'marigold',
    lane: 9,
    family: 'C',
    name: 'Marigold v1.1',
    date: 'May 2025',
  },
  { id: 'moge2', lane: 5, family: 'B', name: 'MoGe-2', date: 'Jun 2025' },
  {
    id: 'pi3',
    kind: 'minor',
    lane: 8,
    name: 'π³',
    date: 'Jul 2025',
  },
  {
    id: 'ppd',
    lane: 1,
    family: 'C',
    name: 'Pixel-Perfect Depth',
    date: 'Sep 2025',
  },
  { id: 'lotus2', lane: 10, family: 'C', name: 'Lotus-2', date: 'Oct 2025' },
  {
    id: 'da3metric',
    lane: 1,
    family: 'B',
    name: 'DA3 Metric',
    date: 'Nov 2025',
  },
  { id: 'da3mono', lane: 0, family: 'A', name: 'DA3 Mono', date: 'Nov 2025' },
  {
    id: 'da3',
    lane: 3,
    family: 'E',
    name: 'DA3 any-view 1.1',
    date: 'Dec 2025',
  },
  // drawn small like π³: it ran, but is not in the post (it most likely trained on Spring)
  { id: 'pi3x', kind: 'minor', lane: 8, name: 'π³X', date: 'Dec 2025' },
  { kind: 'year', text: '2026' },
  { id: 'vggtomega', lane: 7, family: 'E', name: 'VGGT-Ω', date: 'May 2026' },
  { id: 'moge3', lane: 5, family: 'B', name: 'MoGe-3', date: 'Aug 2026' },
  {
    id: 'marigoldv2',
    lane: 9,
    family: 'C',
    name: 'Marigold V2',
    date: 'Sep 2026',
  },
  { id: 'irisz', lane: 14, family: 'C', name: 'Iris-Z', date: 'Nov 2026' },
  { id: 'pi4', lane: 8, family: 'E', name: 'π⁴', date: 'Nov 2026' },
  { id: 'dp2', lane: 4, family: 'BD', name: 'Depth Pro 2', date: 'Nov 2026' },
];

// [parent, child, kind]: weights = uses the weights of; builds = builds on.
// The color of a weights edge is that of the base the weights trace to.
// Where the weights were compared (depthbench.inside.drift) the edge
// follows them and not the paper: UniDepth V2's encoder continues Depth
// Anything V2's, and DA3 Mono and DA3 Metric start from DINOv2. For Marigold
// V2, Lotus-2, Iris-Z, DepthCrafter and π⁴, whose weights were not compared,
// the edge is the one their papers give.
const EDGES = [
  ['imagenet', 'dpt', 'weights', 'imagenet'],
  ['dinov2', 'dav2', 'weights', 'dinov2'],
  ['dinov2', 'depthpro', 'weights', 'dinov2'],
  ['dinov2', 'moge2', 'weights', 'dinov2'],
  ['dinov2', 'da3metric', 'weights', 'dinov2'],
  ['dinov2', 'da3mono', 'weights', 'dinov2'],
  ['dinov2', 'da3', 'weights', 'dinov2'],
  ['dav2', 'vda', 'weights', 'dinov2'],
  ['dav2', 'unidepth', 'weights', 'dinov2'],
  ['dav2', 'distill', 'weights', 'dinov2'],
  ['dav2', 'ppd', 'weights', 'dinov2'],
  ['moge2', 'moge3', 'weights', 'dinov2'],
  ['dinov2r', 'vggt', 'weights', 'dinov2r'],
  ['vggt', 'pi3', 'weights', 'dinov2r'],
  ['dinov3', 'vggtomega', 'weights', 'dinov3'],
  ['dinov3', 'pi4', 'weights', 'dinov3'],
  ['dinov3', 'dp2', 'weights', 'dinov3'],
  ['sd2', 'lotus', 'weights', 'sd2'],
  ['sd2', 'marigold', 'weights', 'sd2'],
  ['qwen', 'marigoldv2', 'weights', 'edit'],
  ['flux1', 'lotus2', 'weights', 'flux'],
  ['svd', 'depthcrafter', 'weights', 'video'],
  ['flux2', 'irisz', 'weights', 'flux'],
  ['dpt', 'dav2', 'builds'],
  ['dav2', 'da3mono', 'builds'],
  ['depthpro', 'dp2', 'builds'],
  ['vggt', 'vggtomega', 'builds'],
  ['pi3', 'pi3x', 'weights', 'dinov2r'], // encoder and decoder within 1 to 3% of π³'s
  ['pi3x', 'pi4', 'builds'],
  ['lotus', 'lotus2', 'builds'],
  ['marigold', 'marigoldv2', 'builds'],
  ['lotus2', 'marigoldv2', 'builds'],
];

const FAMILY_NAMES = [
  ['A', 'single image, relative'],
  ['B', 'single image, metric'],
  ['C', 'generative'],
  ['D', 'video'],
  ['E', 'multi-view'],
];

export default function lineage() {
  // Rows to y positions.
  let y = 72;
  const at = new Map();
  const years = [];
  for (const row of ROWS) {
    if (row.kind === 'year') {
      years.push([row.text, y]);
      y += 20;
      continue;
    }
    at.set(row.id, { ...row, x: lx(row.lane), y: y + 8 });
    y += ROW;
  }
  const legendTop = y + 10;
  const h = legendTop + 100;

  const c = new Card({
    id: 'lineage',
    title: 'Where the models come from',
    meta: 'lineage, 2021 to 2026 · rows by date, not to scale',
    name: 'Lineage of the depth models in this post',
    h,
    alt:
      'A graph of the models in order of release, from DPT-Large in March 2021 to Depth Pro 2 in November ' +
      '2026, under the base models whose weights they use. From DINOv2: Depth Anything V2, Depth Pro, ' +
      'MoGe-2, DA3 Metric, DA3 Mono and DA3 any-view; through Depth Anything V2: Video Depth Anything, ' +
      'UniDepth V2, Distill Any Depth and Pixel-Perfect Depth; through MoGe-2: MoGe-3. From DINOv2 with ' +
      'registers: VGGT, and through VGGT, π³. From DINOv3: VGGT-Ω, π⁴ and Depth Pro 2. From Stable ' +
      'Diffusion 2: Lotus and Marigold. From Qwen-Image-Edit: Marigold V2. From FLUX.1: Lotus-2. From ' +
      'Stable Video Diffusion: DepthCrafter. From FLUX.2: Iris-Z. From an ImageNet ViT: DPT-Large. Builds ' +
      'on: Depth Anything V2 on DPT; DA3 Mono on Depth Anything V2; Depth Pro 2 on Depth Pro; VGGT-Ω on ' +
      'VGGT; π³X on π³; π⁴ on π³X; Lotus-2 on Lotus; Marigold V2 on Marigold and on Lotus-2.',
  });

  // Year rules, in the label column only, so that they do not cut the lanes.
  for (const [text, top] of years) {
    c.text(LABEL, top + 14, text, { kind: 'tag' });
    c.add(
      'back',
      `<line class="dd-rule" x1="${LABEL}" y1="${top + 2}" x2="${W - 18}" y2="${top + 2}"/>`,
    );
  }

  // Edges: dashed ones first, so that a solid edge on the same stretch of
  // lane is drawn over them.
  const sorted = [...EDGES].sort(
    (a, b) => (a[2] === 'builds' ? -1 : 0) - (b[2] === 'builds' ? -1 : 0),
  );
  for (const [from, to, kind, origin] of sorted) {
    const p = at.get(from);
    const q = at.get(to);
    if (!p || !q) throw new Error(`lineage: unknown node in ${from} → ${to}`);
    let d;
    if (p.x === q.x) d = `M${p.x} ${p.y}V${q.y}`;
    else {
      const bend = 11;
      const top = q.y - bend;
      d = `M${p.x} ${p.y}V${top}C${p.x} ${top + bend * 0.55} ${q.x} ${q.y - bend * 0.55} ${q.x} ${q.y}`;
    }
    const klass =
      kind === 'builds'
        ? 'dd-edge dd-edge--builds'
        : `dd-edge dd-edge--weights dd-o-${origin}`;
    c.add('edges', `<path class="${klass}" d="${d}"/>`);
  }

  // Nodes and their labels.
  for (const node of at.values()) {
    const { x, y: cy } = node;
    // A faint leader from the node to its name, under the edges.
    c.add('back', `<path class="dd-leader" d="M${x + 6} ${cy}H${LABEL - 5}"/>`);
    if (node.kind === 'base') {
      c.add(
        'nodes',
        `<rect class="dd-base dd-o-${node.origin}" x="${x - 4.2}" y="${cy - 4.2}" width="8.4" height="8.4" rx="1.6"/>`,
      );
      c.text(LABEL, cy + 3.6, node.name, { kind: 'note' });
      continue;
    }
    if (node.kind === 'minor') {
      c.add(
        'nodes',
        `<circle class="dd-node dd-node--minor" cx="${x}" cy="${cy}" r="3"/>`,
      );
      c.text(LABEL, cy + 3.6, node.name, { kind: 'note', tone: 'dim' });
    } else {
      const [first, second] = [...node.family.toLowerCase()];
      if (second)
        c.add(
          'nodes',
          `<path class="dd-node dd-fam-${first}" d="M${x} ${cy - 4.4}A4.4 4.4 0 0 0 ${x} ${cy + 4.4}Z"/>` +
            `<path class="dd-node dd-fam-${second}" d="M${x} ${cy - 4.4}A4.4 4.4 0 0 1 ${x} ${cy + 4.4}Z"/>`,
        );
      else
        c.add(
          'nodes',
          `<circle class="dd-node dd-fam-${first}" cx="${x}" cy="${cy}" r="4.4"/>`,
        );
      c.text(LABEL, cy + 3.6, node.name, { kind: 'note', tone: 'bright' });
    }
    c.text(W - 18, cy + 3.4, node.date, { kind: 'sub', anchor: 'end' });
  }

  // Key.
  c.lane(legendTop, null);
  let ky = legendTop + 20;
  c.add(
    'edges',
    `<path class="dd-edge dd-edge--weights dd-o-dinov2" d="M18 ${ky - 3.5}H40"/>`,
  );
  c.text(48, ky, 'uses the weights of', { kind: 'note', tone: 'bright' });
  c.add(
    'edges',
    `<path class="dd-edge dd-edge--builds" d="M190 ${ky - 3.5}H212"/>`,
  );
  c.text(220, ky, 'builds on', { kind: 'note', tone: 'bright' });
  ky += 19;
  const spots = [
    [18, ky],
    [190, ky],
    [18, ky + 19],
    [190, ky + 19],
    [18, ky + 38],
  ];
  FAMILY_NAMES.forEach(([letter, text], i) => {
    const [x, yy] = spots[i];
    c.add(
      'nodes',
      `<circle class="dd-node dd-fam-${letter.toLowerCase()}" cx="${x + 11}" cy="${yy - 3.5}" r="4.4"/>`,
    );
    c.text(x + 30, yy, `${letter} · ${text}`, { kind: 'note', tone: 'bright' });
  });
  c.add(
    'nodes',
    `<rect class="dd-base dd-o-dinov2" x="${190 + 11 - 4.2}" y="${ky + 38 - 3.5 - 4.2}" width="8.4" height="8.4" rx="1.6"/>`,
  );
  c.text(220, ky + 38, 'base model', { kind: 'note', tone: 'bright' });
  return c;
}
