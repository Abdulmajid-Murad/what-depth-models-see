// Drawing kit for the architecture cards of the post "What depth models see".
//
// Every card is a portrait card, 360 units wide, with the same lanes from top
// to bottom, so that two cards can be compared part by part:
//
//   input     one frame, a stack of frames, a frame with noise; optional
//             inputs as pills
//   encoder   a stack of layer cells. The outline colour says where the
//             weights came from, the fill what training did to them
//             (fine-tuned: solid, frozen: hollow, LoRA: hollow with a strip,
//             new: solid). Under the cells a band marks the layers that see
//             all frames, and ticks mark the layers the head reads (1-based).
//   head      the parts after the encoder
//   output    one glyph per output, the same shape and colour on every card
//   training  data kinds as pills, the data and the loss terms in words
//
// One layer cell is P units wide on every card, so a layer sits at the same
// place on every card and deeper networks are drawn longer. Coordinates are
// given by hand in each card (cards/); the kit only makes sure that the same
// thing looks the same everywhere. Styling is by class and lives in
// style.css.

export const W = 360;
export const P = 4.25; // width of one layer cell
export const BOX_H = 26; // height of an encoder box
const CELL_TOP = 4; // cells start this far below the top of their box
const CELL_H = 18;

/** Where the weights of a network came from: the outline colour. */
export const ORIGINS = {
  dinov2: 'DINOv2',
  dinov2r: 'DINOv2 with registers',
  dinov3: 'DINOv3',
  imagenet: 'ViT trained on ImageNet',
  sd2: 'image diffusion: SD 2',
  video: 'video diffusion: SVD',
  edit: 'image-edit diffusion: Qwen',
  flux: 'image diffusion: FLUX',
  scratch: 'new, from random weights',
};

/** What training did to them: the fill. */
export const TREATMENTS = {
  tuned: 'fine-tuned',
  frozen: 'frozen',
  lora: 'frozen, with LoRA adapters',
  new: 'trained from scratch',
};

export const FAMILIES = {
  A: 'single image, relative',
  B: 'single image, metric',
  C: 'generative',
  D: 'video',
  E: 'multi-view',
};

const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const n = (v) => Math.round(v * 100) / 100;
const cls = (...names) => names.filter(Boolean).join(' ');

/** Rough width of a string, for sizing pills. Good to about 10%. */
export function textWidth(text, size, mono = false) {
  const s = String(text);
  if (mono) return s.length * size * 0.6;
  let units = 0;
  for (const ch of s) {
    if (" .,:;'|!ijl·".includes(ch)) units += 0.3;
    else if ('ftrI()-–/'.includes(ch)) units += 0.4;
    else if ('mwMW'.includes(ch)) units += 0.86;
    else if (ch >= 'A' && ch <= 'Z') units += 0.68;
    else if (ch >= '0' && ch <= '9') units += 0.6;
    else units += 0.56;
  }
  return units * size;
}

/** Centre of layer `layer` (1-based) of a stack that starts at x. */
export const cellX = (x, layer) => x + 2 + (layer - 0.5) * P;
/** Width of a stack of `layers` layers. */
export const stackW = (layers) => layers * P + 4;

export class Card {
  /**
   * @param {object} o
   * @param {string} o.id       file name and id prefix
   * @param {string} o.title    model name
   * @param {string} o.meta     one line under the name
   * @param {string} [o.family] one or more family letters, e.g. 'B' or 'BD'
   * @param {boolean} [o.notRun] described in the post, not run
   * @param {number} o.h        height of the card
   * @param {string} o.alt      the diagram in words, for screen readers
   * @param {string} [o.name]   its name for screen readers
   */
  constructor({ id, title, meta, family = '', notRun = false, h, alt, name }) {
    Object.assign(this, { id, title, meta, family, notRun, h, alt });
    this.name = name ?? `Architecture of ${title}`;
    this.layers = { back: [], edges: [], nodes: [], marks: [], text: [] };
    this.boxes = new Map();
    this.header();
  }

  add(layer, markup) {
    this.layers[layer].push(markup);
    return this;
  }

  // ---- anchors -----------------------------------------------------------

  reg(id, x, y, w, h) {
    this.boxes.set(id, { x, y, w, h });
    return { x, y, w, h };
  }

  /** A point: [x, y], or 'id.side' with side t b l r c, optionally '@frac'. */
  at(ref, dx = 0, dy = 0) {
    if (Array.isArray(ref)) return [ref[0] + dx, ref[1] + dy];
    const [, id, side, frac] =
      /^(.+)\.([tblrc])(?:@([\d.]+))?$/.exec(ref) ?? [];
    const box = this.boxes.get(id);
    if (!box) throw new Error(`${this.id}: no anchor '${ref}'`);
    const f = frac === undefined ? 0.5 : Number(frac);
    const { x, y, w, h } = box;
    const point = {
      t: [x + w * f, y],
      b: [x + w * f, y + h],
      l: [x, y + h * f],
      r: [x + w, y + h * f],
      c: [x + w / 2, y + h / 2],
    }[side];
    return [point[0] + dx, point[1] + dy];
  }

  // ---- text --------------------------------------------------------------

  /**
   * Text. `lines` is a string or an array of strings. Kinds: title, tag
   * (small capitals), label (names), sub (details, monospace), num (layer
   * numbers), note (running remarks), fact (footer text).
   */
  text(
    x,
    y,
    lines,
    { kind = 'note', anchor = 'start', lh, layer = 'text', tone } = {},
  ) {
    const list = (Array.isArray(lines) ? lines : [lines]).filter(
      (l) => l !== undefined && l !== null,
    );
    if (!list.length) return this;
    const step =
      lh ??
      { label: 13, sub: 11, note: 12.5, tag: 12, fact: 12.5, num: 11 }[kind] ??
      12.5;
    const spans = list
      .map(
        (line, i) =>
          `<tspan x="${n(x)}" dy="${i ? step : 0}">${esc(line)}</tspan>`,
      )
      .join('');
    return this.add(
      layer,
      `<text class="${cls('dd-t', `dd-t--${kind}`, tone && `dd-tone-${tone}`)}" x="${n(x)}" y="${n(y)}" text-anchor="${anchor}">${spans}</text>`,
    );
  }

  header() {
    this.text(18, 34, this.title, { kind: 'title' });
    if (this.meta) this.text(18, 51, this.meta, { kind: 'tag' });
    let right = W - 18;
    for (const letter of [...this.family].reverse()) {
      const w = 19;
      this.add(
        'marks',
        `<rect class="dd-fam dd-fam-${letter.toLowerCase()}" x="${n(right - w)}" y="20" width="${w}" height="18" rx="4"/>`,
      );
      this.text(right - w / 2, 32.6, letter, {
        kind: 'chip',
        anchor: 'middle',
      });
      right -= w + 4;
    }
    if (this.notRun) {
      const w = textWidth('NOT RUN', 8.6, true) + 7 * 0.7 + 12;
      this.add(
        'marks',
        `<rect class="dd-notrun" x="${n(right - w)}" y="20" width="${n(w)}" height="18" rx="4"/>`,
      );
      this.text(right - w / 2, 32.2, 'not run', {
        kind: 'edge',
        anchor: 'middle',
      });
    }
  }

  /** The rule and small capitals that open a lane. */
  lane(y, tag) {
    this.add(
      'back',
      `<line class="dd-rule" x1="18" y1="${n(y)}" x2="${W - 18}" y2="${n(y)}"/>`,
    );
    if (tag) this.text(18, y + 17, tag, { kind: 'tag' });
    return this;
  }

  /** A small "?": the source does not say; the drawing shows the likely case. */
  badge(x, y) {
    this.add(
      'marks',
      `<circle class="dd-badge" cx="${n(x)}" cy="${n(y)}" r="5.2"/>` +
        `<text class="dd-t dd-t--badge" x="${n(x)}" y="${n(y + 2.9)}" text-anchor="middle">?</text>`,
    );
    return this;
  }

  // ---- input -------------------------------------------------------------

  /** One frame: a picture with a hill and a sun in it. */
  frame(x, y, { w = 34, h = 24, ref = false, back = false } = {}) {
    const ink = `M${n(x + 3)} ${n(y + h - 3)}L${n(x + w * 0.36)} ${n(y + h * 0.4)}L${n(x + w * 0.56)} ${n(y + h * 0.7)}L${n(x + w * 0.7)} ${n(y + h * 0.52)}L${n(x + w - 3)} ${n(y + h - 3)}Z`;
    this.add(
      'nodes',
      `<g class="${cls('dd-pic', back && 'dd-pic--back')}">` +
        `<rect class="dd-frame" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="2.5"/>` +
        `<path class="dd-frame-ink" d="${ink}"/>` +
        `<circle class="dd-frame-ink" cx="${n(x + w * 0.76)}" cy="${n(y + h * 0.3)}" r="${n(h * 0.11)}"/>` +
        (ref
          ? `<rect class="dd-ref" x="${n(x - 2.5)}" y="${n(y - 2.5)}" width="${n(w + 5)}" height="${n(h + 5)}" rx="4"/>`
          : '') +
        '</g>',
    );
    return this.reg(`frame@${n(x)},${n(y)}`, x, y, w, h);
  }

  /** A stack of frames, front one at (x, y), the others behind it. */
  frames(x, y, { count = 3, ref = false, w = 34, h = 24 } = {}) {
    for (let i = count - 1; i >= 0; i -= 1)
      this.frame(x + i * 5, y - i * 4, {
        w,
        h,
        ref: ref && i === 0,
        back: i > 0,
      });
    return this;
  }

  /** Frames in no order: spread out, none marked. */
  set(x, y) {
    this.frame(x + 22, y - 6, { w: 26, h: 18, back: true });
    this.frame(x, y - 1, { w: 26, h: 18 });
    this.frame(x + 13, y + 8, { w: 26, h: 18 });
    return this;
  }

  /** A field of Gaussian noise of the same size as a frame. */
  noise(x, y, { w = 34, h = 24 } = {}) {
    const dots = [
      [0.15, 0.2],
      [0.42, 0.15],
      [0.7, 0.28],
      [0.88, 0.12],
      [0.28, 0.5],
      [0.55, 0.45],
      [0.8, 0.6],
      [0.12, 0.8],
      [0.4, 0.78],
      [0.65, 0.85],
      [0.9, 0.86],
      [0.25, 0.3],
    ];
    this.add(
      'nodes',
      `<g class="dd-pic"><rect class="dd-noise" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="2.5"/>` +
        dots
          .map(
            ([u, v]) =>
              `<circle class="dd-speck" cx="${n(x + u * w)}" cy="${n(y + v * h)}" r="1"/>`,
          )
          .join('') +
        '</g>',
    );
    return this.reg(`noise@${n(x)}`, x, y, w, h);
  }

  /** A small sign between two pictures: '+' or '++' (concatenated). */
  sign(x, y, text) {
    return this.text(x, y, text, { kind: 'num', anchor: 'middle' });
  }

  /**
   * An extra input as a pill. `need` marks one the model cannot do without.
   * `anchor: 'end'` puts the pill's right edge at x. Returns its width.
   */
  pill(x, y, text, { need = false, anchor = 'start' } = {}) {
    const w = textWidth(text, 8.6, true) + 14;
    const left = anchor === 'end' ? x - w : x;
    this.add(
      'nodes',
      `<rect class="${cls('dd-pill', need && 'dd-pill--need')}" x="${n(left)}" y="${n(y)}" width="${n(w)}" height="16" rx="8"/>`,
    );
    this.text(left + w / 2, y + 11.2, text, {
      kind: 'pill',
      anchor: 'middle',
      tone: need ? 'need' : undefined,
    });
    this.reg(`pill:${text}`, left, y, w, 16);
    return w;
  }

  // ---- encoder -----------------------------------------------------------

  /**
   * A transformer as a row of layer cells.
   *   layers    how many
   *   origin    key of ORIGINS (outline colour)
   *   treat     key of TREATMENTS (fill)
   *   cross     1-based layers that see all frames (band under the cells)
   *   register  1-based layers in which only camera and register tokens of
   *             all frames see each other (hollow band)
   *   taps      1-based layers the head reads; { at, span: 2 } for a layer
   *             read together with the one before it
   *   tapText   a label instead of the numbers, e.g. '24 ×4'
   */
  stack(
    id,
    x,
    y,
    {
      layers,
      origin,
      treat = 'tuned',
      cross = [],
      register = [],
      taps = [],
      tapText,
      fusedAfter,
    },
  ) {
    const w = stackW(layers);
    const parts = [
      `<rect class="${cls('dd-box', `dd-box--${treat}`, `dd-o-${origin}`)}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${BOX_H}" rx="3.5"/>`,
    ];
    for (let i = 0; i < layers; i += 1) {
      const cx = x + 2 + i * P + 0.45;
      parts.push(
        `<rect class="${cls('dd-cell', `dd-cell--${treat}`, `dd-o-${origin}`)}" x="${n(cx)}" y="${n(y + CELL_TOP)}" width="${n(P - 0.9)}" height="${CELL_H}" rx="0.6"/>`,
      );
      if (treat === 'lora')
        parts.push(
          `<rect class="${cls('dd-cell', 'dd-cell--adapter', `dd-o-${origin}`)}" x="${n(cx)}" y="${n(y + CELL_TOP + CELL_H - 5)}" width="${n(P - 0.9)}" height="5" rx="0.6"/>`,
        );
    }
    this.add('nodes', `<g class="dd-stack">${parts.join('')}</g>`);
    this.band(x, y + BOX_H + 3, cross, 'global');
    this.band(x, y + BOX_H + 3, register, 'register');
    this.taps(x, y, taps, tapText);
    if (fusedAfter) this.fuse(x, y, fusedAfter);
    return this.reg(id, x, y, w, BOX_H);
  }

  /** The band under a stack: one segment per layer that sees all frames. */
  band(x, y, layers, kind = 'global') {
    if (!layers.length) return this;
    const parts = layers.map(
      (l) =>
        `<rect class="${cls('dd-band', kind === 'register' && 'dd-band--register')}" x="${n(x + 2 + (l - 1) * P + 0.45)}" y="${n(y)}" width="${n(P - 0.9)}" height="5" rx="0.6"/>`,
    );
    return this.add('nodes', `<g>${parts.join('')}</g>`);
  }

  /** Ticks under a stack at the layers the head reads, with their numbers. */
  taps(x, y, taps, tapText) {
    const top = y + BOX_H + 13;
    const marks = [];
    const labels = [];
    for (const t of taps) {
      const { at, span = 1 } = typeof t === 'number' ? { at: t } : t;
      const right = x + 2 + at * P - 0.45;
      const left = x + 2 + (at - span) * P + 0.45;
      const cx = (left + right) / 2;
      if (span > 1)
        marks.push(
          `<path class="dd-tap" d="M${n(left)} ${n(top - 2)}V${n(top)}H${n(right)}V${n(top - 2)}"/>`,
        );
      marks.push(
        `<path class="dd-tap-head" d="M${n(cx - 2.6)} ${n(top + 1)}L${n(cx + 2.6)} ${n(top + 1)}L${n(cx)} ${n(top + 5.5)}Z"/>`,
      );
      labels.push([cx, String(at)]);
    }
    this.add('marks', marks.join(''));
    if (tapText) {
      const [cx] = labels[0];
      this.text(cx, y + BOX_H + 28, tapText, { kind: 'num', anchor: 'middle' });
    } else
      for (const [cx, label] of labels)
        this.text(cx, y + BOX_H + 28, label, { kind: 'num', anchor: 'middle' });
    return this;
  }

  /** A mark on top of a stack where something joins after layer `after`. */
  fuse(x, y, after) {
    const fx = x + 2 + after * P;
    return this.add(
      'marks',
      `<path class="dd-fuse" d="M${n(fx)} ${n(y - 3)}V${n(y + BOX_H + 1)}"/>`,
    );
  }

  /**
   * A network that is not drawn layer by layer: a U-Net, a VAE half, a large
   * diffusion transformer. shape: unet | enc | dec | box.
   */
  blob(id, x, y, w, { origin, treat = 'tuned', shape = 'box', h = BOX_H }) {
    const parts = [
      `<rect class="${cls('dd-box', `dd-box--${treat}`, `dd-o-${origin}`)}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="3.5"/>`,
    ];
    const ink = cls('dd-cell', `dd-cell--${treat}`, `dd-o-${origin}`);
    const top = y + CELL_TOP;
    const ch = h - 2 * CELL_TOP;
    if (shape === 'unet') {
      const heights = [1, 0.78, 0.56, 0.36, 0.24, 0.36, 0.56, 0.78, 1];
      const step = (w - 8) / heights.length;
      heights.forEach((f, i) => {
        const bh = ch * f;
        parts.push(
          `<rect class="${ink}" x="${n(x + 4 + i * step + 0.8)}" y="${n(top + (ch - bh) / 2)}" width="${n(step - 1.6)}" height="${n(bh)}" rx="0.8"/>`,
        );
        if (treat === 'lora')
          parts.push(
            `<rect class="${cls('dd-cell', 'dd-cell--adapter', `dd-o-${origin}`)}" x="${n(x + 4 + i * step + 0.8)}" y="${n(top + (ch + bh) / 2 - 4)}" width="${n(step - 1.6)}" height="4" rx="0.6"/>`,
          );
      });
    } else if (shape === 'enc' || shape === 'dec') {
      const [a, b] = shape === 'enc' ? [1, 0.45] : [0.45, 1];
      const x1 = x + 5;
      const x2 = x + w - 5;
      const mid = top + ch / 2;
      parts.push(
        `<path class="${ink}" d="M${n(x1)} ${n(mid - (ch * a) / 2)}L${n(x2)} ${n(mid - (ch * b) / 2)}V${n(mid + (ch * b) / 2)}L${n(x1)} ${n(mid + (ch * a) / 2)}Z"/>`,
      );
    } else {
      parts.push(
        `<rect class="${ink}" x="${n(x + 4)}" y="${n(top)}" width="${n(w - 8)}" height="${n(ch)}" rx="1.2"/>`,
      );
      if (treat === 'lora')
        parts.push(
          `<rect class="${cls('dd-cell', 'dd-cell--adapter', `dd-o-${origin}`)}" x="${n(x + 4)}" y="${n(top + ch - 5)}" width="${n(w - 8)}" height="5" rx="0.6"/>`,
        );
    }
    this.add('nodes', `<g class="dd-stack">${parts.join('')}</g>`);
    return this.reg(id, x, y, w, h);
  }

  /** Name and details above an encoder box. */
  names(x, y, label, sub) {
    this.text(x, y, label, { kind: 'label' });
    if (sub) this.text(x, y + 12, sub, { kind: 'sub' });
    return this;
  }

  /** A short stack for the key: `layers` cells, 14 units high. */
  swatch(x, y, { origin, treat = 'tuned', layers = 8 }) {
    const w = stackW(layers);
    const parts = [
      `<rect class="${cls('dd-box', `dd-box--${treat}`, `dd-o-${origin}`)}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="14" rx="2.5"/>`,
    ];
    for (let i = 0; i < layers; i += 1) {
      const cx = x + 2 + i * P + 0.45;
      parts.push(
        `<rect class="${cls('dd-cell', `dd-cell--${treat}`, `dd-o-${origin}`)}" x="${n(cx)}" y="${n(y + 2.5)}" width="${n(P - 0.9)}" height="9" rx="0.5"/>`,
      );
      if (treat === 'lora')
        parts.push(
          `<rect class="${cls('dd-cell', 'dd-cell--adapter', `dd-o-${origin}`)}" x="${n(cx)}" y="${n(y + 8.5)}" width="${n(P - 0.9)}" height="3" rx="0.5"/>`,
        );
    }
    this.add('nodes', `<g class="dd-stack">${parts.join('')}</g>`);
    return this.reg(`swatch@${n(y)}`, x, y, w, 14);
  }

  // ---- head --------------------------------------------------------------

  /**
   * A part after the encoder. Neutral unless `origin` is given (a pretrained
   * decoder, drawn like an encoder). `band` marks a temporal module inside it.
   */
  head(
    id,
    x,
    y,
    w,
    label,
    { origin, treat = 'frozen', band = false, h = 22 } = {},
  ) {
    const klass = origin
      ? cls('dd-box', `dd-box--${treat}`, `dd-o-${origin}`, 'dd-headbox')
      : 'dd-head';
    this.add(
      'nodes',
      `<rect class="${klass}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="4"/>`,
    );
    if (band)
      this.add(
        'nodes',
        `<rect class="dd-band" x="${n(x + 3)}" y="${n(y + h - 5.5)}" width="${n(w - 6)}" height="3" rx="1"/>`,
      );
    this.text(x + w / 2, y + h / 2 + 3.6 - (band ? 1.2 : 0), label, {
      kind: 'head',
      anchor: 'middle',
    });
    return this.reg(id, x, y, w, h);
  }

  /** A loop arrow on the right edge of a box: the part runs again. */
  loop(id, text) {
    const { x, y, w, h } = this.boxes.get(id);
    const x0 = x + w;
    const y1 = y + h / 2 - 6;
    const y2 = y + h / 2 + 6;
    this.add(
      'edges',
      `<path class="dd-loop" d="M${n(x0)} ${n(y1)}C${n(x0 + 13)} ${n(y1 - 1)} ${n(x0 + 13)} ${n(y2 + 1)} ${n(x0 + 4.5)} ${n(y2)}"/>` +
        `<path class="dd-loop-head" d="M${n(x0)} ${n(y2)}L${n(x0 + 5.6)} ${n(y2 - 3.2)}L${n(x0 + 5.6)} ${n(y2 + 3.2)}Z"/>`,
    );
    this.text(x0 + 14, y + h / 2 + 3.4, text, { kind: 'num' });
    return this;
  }

  // ---- output ------------------------------------------------------------

  /**
   * One output: its glyph centred at (cx, cy) and its name in one or two
   * lines under it.
   */
  out(cx, cy, kind, label) {
    this.add('nodes', glyph(kind, cx, cy));
    if (label)
      this.text(cx, cy + 21, label, { kind: 'sub', anchor: 'middle', lh: 10 });
    return this.reg(`out:${kind}@${n(cx)}`, cx - 9, cy - 8, 18, 16);
  }

  // ---- training ----------------------------------------------------------

  /** Which kinds of labels the training used, as three pills. */
  kinds(x, y, { synthetic = false, real = false, teacher = false }) {
    let at = x;
    for (const [on, text] of [
      [synthetic, 'synthetic'],
      [real, 'real'],
      [teacher, 'teacher labels'],
    ]) {
      const w = textWidth(text, 8.6, true) + 12;
      this.add(
        'nodes',
        `<rect class="${cls('dd-kind', on && 'dd-kind--on')}" x="${n(at)}" y="${n(y)}" width="${n(w)}" height="15" rx="3"/>`,
      );
      this.text(at + w / 2, y + 10.6, text, {
        kind: 'pill',
        anchor: 'middle',
        tone: on ? 'on' : 'off',
      });
      at += w + 5;
    }
    return at;
  }

  /** Rows of label and value, from y down. Returns where they end. */
  facts(y, rows, { valueX = 84 } = {}) {
    let line = y;
    for (const [label, value] of rows) {
      const list = Array.isArray(value) ? value : [value];
      this.text(18, line, label, { kind: 'tag' });
      this.text(valueX, line, list, { kind: 'fact' });
      line += 12.5 * list.length + 4;
    }
    return line;
  }

  // ---- connections -------------------------------------------------------

  /** A plain arrow from one anchor to another, straight or with corners. */
  link(from, to, { kind = 'flow', via, head = true } = {}) {
    const a = this.at(from);
    const b = this.at(to);
    const points = via ? [a, ...via, b] : [a, b];
    const last = points[points.length - 1];
    const before = points[points.length - 2];
    const length = Math.hypot(last[0] - before[0], last[1] - before[1]);
    const ux = (last[0] - before[0]) / length;
    const uy = (last[1] - before[1]) / length;
    const line = points.map((p) => [...p]);
    if (head) line[line.length - 1] = [last[0] - ux * 4, last[1] - uy * 4];
    this.add(
      'edges',
      `<path class="${cls('dd-e', `dd-e--${kind}`)}" d="${line.map((p, i) => `${i ? 'L' : 'M'}${n(p[0])} ${n(p[1])}`).join('')}"/>`,
    );
    if (head) {
      const base = [last[0] - ux * 5.5, last[1] - uy * 5.5];
      const left = [base[0] - uy * 2.8, base[1] + ux * 2.8];
      const right = [base[0] + uy * 2.8, base[1] - ux * 2.8];
      this.add(
        'edges',
        `<path class="${cls('dd-head-arrow', `dd-head-arrow--${kind}`)}" d="M${n(last[0])} ${n(last[1])}L${n(left[0])} ${n(left[1])}L${n(right[0])} ${n(right[1])}Z"/>`,
      );
    }
    return this;
  }

  // ---- output ------------------------------------------------------------

  svg({ style = '' } = {}) {
    const { back, edges, nodes, marks, text } = this.layers;
    const titleId = `dd-${this.id}-title`;
    const descId = `dd-${this.id}-desc`;
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" class="dg" data-kit="depth" viewBox="0 0 ${W} ${this.h}" width="${W}" height="${this.h}" role="img" aria-labelledby="${titleId} ${descId}">`,
      `<title id="${titleId}">${esc(this.name)}</title>`,
      `<desc id="${descId}">${esc(this.alt)}</desc>`,
      style && `<style>${style}</style>`,
      `<rect class="dd-card" width="${W}" height="${this.h}" rx="6"/>`,
      ...back,
      ...edges,
      ...nodes,
      ...marks,
      ...text,
      '</svg>',
    ]
      .filter(Boolean)
      .join('\n');
  }
}

// ---- output glyphs ---------------------------------------------------------

/** Output kinds: [group, symbol drawn in the tile, name in the key]. */
export const OUTPUTS = {
  disp: ['rel', '1/z', 'disparity: inverse depth, up to scale and shift'],
  depth: ['rel', 'z', 'depth up to scale (and shift)'],
  log: ['rel', 'log', 'log depth, up to scale and shift'],
  meters: ['met', 'm', 'depth in meters'],
  finv: ['met', 'f/z', 'inverse depth times focal: meters with a focal'],
  zf: ['met', 'z/f', 'depth over focal: meters with a focal'],
  points: ['geo', null, 'point map: x, y, z per pixel'],
  rays: ['geo', null, 'rays: a direction per pixel'],
  normals: ['geo', null, 'surface normals'],
  focal: ['cam', null, 'focal length, field of view or intrinsics'],
  pose: ['cam', null, 'camera pose'],
  conf: ['aux', null, 'confidence'],
  sky: ['aux', null, 'sky'],
  mask: ['aux', null, 'mask of valid pixels'],
  tracks: ['aux', null, 'point tracks across frames'],
};

/** The glyph of an output kind, centred at (cx, cy), 18 by 16 units. */
export function glyph(kind, cx, cy) {
  const spec = OUTPUTS[kind];
  if (!spec) throw new Error(`no output kind '${kind}'`);
  const [group, symbol] = spec;
  const g = (body) => `<g class="dd-glyph dd-g-${group}">${body}</g>`;
  const P2 = (x, y) => `${n(cx + x)} ${n(cy + y)}`;
  if (symbol)
    return g(
      `<rect class="dd-g-tile" x="${n(cx - 9)}" y="${n(cy - 8)}" width="18" height="16" rx="2.5"/>` +
        `<text class="dd-t dd-t--glyph" x="${n(cx)}" y="${n(cy + 2.7)}" text-anchor="middle">${esc(symbol)}</text>`,
    );
  switch (kind) {
    case 'points':
      return g(
        [
          [-6, -4.5],
          [-1, -6],
          [5, -3.5],
          [-4, 1],
          [2, 0.5],
          [7, 3],
          [-7, 5.5],
          [-1.5, 6],
          [4, 6.5],
        ]
          .map(
            ([x, y]) =>
              `<circle class="dd-g-fill" cx="${n(cx + x)}" cy="${n(cy + y)}" r="1.45"/>`,
          )
          .join(''),
      );
    case 'rays':
      return g(
        `<path class="dd-g-line" d="M${P2(-8, 0)}L${P2(8, -7)}M${P2(-8, 0)}L${P2(8, 0)}M${P2(-8, 0)}L${P2(8, 7)}"/>` +
          `<circle class="dd-g-fill" cx="${n(cx - 8)}" cy="${n(cy)}" r="1.6"/>`,
      );
    case 'normals':
      return g(
        `<path class="dd-g-line" d="M${P2(-8, 6.5)}L${P2(8, 6.5)}M${P2(0, 6.5)}L${P2(0, -3.5)}"/>` +
          `<path class="dd-g-fill" d="M${P2(0, -7.5)}L${P2(3.2, -2.5)}L${P2(-3.2, -2.5)}Z"/>`,
      );
    case 'focal':
      return g(
        `<path class="dd-g-line" d="M${P2(-7, 0)}L${P2(8, -7)}M${P2(-7, 0)}L${P2(8, 7)}M${P2(1, -3.8)}Q${P2(3.3, 0)} ${P2(1, 3.8)}"/>`,
      );
    case 'pose':
      return g(
        `<path class="dd-g-line" d="M${P2(-6, 5)}L${P2(7, 5)}M${P2(-6, 5)}L${P2(-6, -7)}M${P2(-6, 5)}L${P2(1.5, -1.5)}"/>` +
          `<path class="dd-g-fill" d="M${P2(8.5, 5)}L${P2(4.5, 2.6)}L${P2(4.5, 7.4)}Z"/>` +
          `<path class="dd-g-fill" d="M${P2(-6, -8.5)}L${P2(-8.4, -4.5)}L${P2(-3.6, -4.5)}Z"/>`,
      );
    case 'conf':
      return g(
        `<circle class="dd-g-ring" cx="${n(cx)}" cy="${n(cy)}" r="7"/>` +
          `<path class="dd-g-fill" d="M${P2(0, -7)}A7 7 0 0 0 ${P2(0, 7)}Z"/>`,
      );
    case 'sky':
      return g(
        `<rect class="dd-g-ring" x="${n(cx - 8)}" y="${n(cy - 7)}" width="16" height="14" rx="2"/>` +
          `<path class="dd-g-fill" d="M${P2(-8, -5)}Q${P2(-8, -7)} ${P2(-6, -7)}H${P2(6, -7).split(' ')[0]}Q${P2(8, -7)} ${P2(8, -5)}V${P2(0, -0.5).split(' ')[1]}H${P2(-8, 0).split(' ')[0]}Z"/>`,
      );
    case 'mask':
      return g(
        `<rect class="dd-g-ring" x="${n(cx - 8)}" y="${n(cy - 7)}" width="16" height="14" rx="2"/>` +
          `<path class="dd-g-fill" d="M${P2(-8, 2)}L${P2(-2, -7)}H${P2(4, 0).split(' ')[0]}L${P2(-4, 7)}H${P2(-6, 0).split(' ')[0]}Q${P2(-8, 7)} ${P2(-8, 5)}Z"/>`,
      );
    case 'tracks':
      return g(
        `<path class="dd-g-dots" d="M${P2(-8, 6)}C${P2(-3, 6)} ${P2(1, -6)} ${P2(6, -5)}"/>` +
          `<circle class="dd-g-fill" cx="${n(cx + 6.5)}" cy="${n(cy - 5)}" r="2"/>`,
      );
    default:
      throw new Error(`no glyph for '${kind}'`);
  }
}
