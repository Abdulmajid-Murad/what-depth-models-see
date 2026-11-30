// Draws the architecture cards of the post "What do depth models see
// differently?" and writes them as SVG files to
// out/what-depth-models-see/diagrams/ (DEPTH_OUT moves out/).
//
//   node diagrams/build.mjs             every card
//   node diagrams/build.mjs dav2 vggt   some of them
//   node diagrams/build.mjs --preview DIR
//       writes the SVG files and DIR/index.html, a page with every card on
//       it, to DIR only (run `npm install` first for its fonts). The page
//       also checks the drawings once its fonts have
//       loaded and writes what it finds into <pre id="report">: text that
//       leaves the card, text that overlaps other text, and text that runs
//       out of the box it sits in.
//
// Each file carries its own copy of the stylesheet (style.css), so it can be
// opened by itself.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cards } from './cards/index.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const css = readFileSync(join(here, 'style.css'), 'utf8');
const style = css
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')
  .trim();

const args = process.argv.slice(2);
const previewAt = args.indexOf('--preview');
const previewDir =
  previewAt >= 0 ? resolve(args.splice(previewAt, 2)[1]) : null;
const wanted = args.length ? args : Object.keys(cards);
const out =
  previewDir ??
  join(process.env.DEPTH_OUT ?? join(root, 'out'), 'what-depth-models-see', 'diagrams');

mkdirSync(out, { recursive: true });
const drawn = [];
for (const key of wanted) {
  if (!cards[key])
    throw new Error(
      `No card called '${key}'. There are: ${Object.keys(cards).join(', ')}`,
    );
  const card = cards[key]();
  writeFileSync(join(out, `${key}.svg`), `${card.svg({ style })}\n`);
  drawn.push({ key, card });
  console.log(`${key}.svg  ${card.h} high`);
}

if (previewDir) {
  const fonts = [
    '@fontsource-variable/manrope/index.css',
    '@fontsource-variable/fraunces/opsz.css',
    '@fontsource-variable/fraunces/opsz-italic.css',
    '@fontsource/ibm-plex-mono/400.css',
    '@fontsource/ibm-plex-mono/500.css',
  ]
    .map(
      (file) =>
        `<link rel="stylesheet" href="file://${join(root, 'node_modules', file)}">`,
    )
    .join('\n');
  const page = `<!doctype html><meta charset="utf-8"><title>Depth model cards</title>
${fonts}
<style>
  body { margin: 0; padding: 24px; background: #101715; }
  .wall { display: grid; grid-template-columns: repeat(var(--cols, 3), 400px); gap: 20px; align-items: start; }
  .wall > div { border: 1px solid #26332c; border-radius: 6px; overflow: hidden; }
  #report { color: #cdd4c6; font: 12px monospace; white-space: pre-wrap; }
  ${css}
</style>
<div class="wall">
${drawn.map(({ key, card }) => `<div id="${key}">${card.svg()}</div>`).join('\n')}
</div>
<pre id="report">checking…</pre>
<script>${check.toString()}; document.fonts.ready.then(check);</script>`;
  writeFileSync(join(previewDir, 'index.html'), page);
  console.log(`preview: ${join(previewDir, 'index.html')}`);
}

/** Runs in the preview page: lists text that collides or leaves its place. */
function check() {
  const problems = [];
  const boxOf = (el) => {
    const b = el.getBBox();
    return { x: b.x, y: b.y, w: b.width, h: b.height };
  };
  const overlap = (a, b) =>
    Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
    Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  for (const svg of document.querySelectorAll('svg.dg')) {
    const id = svg.parentElement.id;
    const [, , cw, ch] = svg.getAttribute('viewBox').split(' ').map(Number);
    // Each line of text on its own, so that two-line labels are checked line by line.
    const lines = [];
    for (const t of svg.querySelectorAll('text')) {
      const spans = t.querySelectorAll('tspan');
      for (const s of spans.length ? spans : [t]) {
        const b = s.getExtentOfChar
          ? (() => {
              const n = s.getNumberOfChars();
              if (!n) return null;
              const first = s.getExtentOfChar(0);
              const last = s.getExtentOfChar(n - 1);
              return {
                x: first.x,
                y: Math.min(first.y, last.y),
                w: last.x + last.width - first.x,
                h: Math.max(first.height, last.height),
              };
            })()
          : boxOf(s);
        if (b)
          lines.push({ text: s.textContent, b, cls: t.getAttribute('class') });
      }
    }
    for (const { text, b } of lines) {
      if (b.x < 14 || b.y < 2 || b.x + b.w > cw - 14 || b.y + b.h > ch - 2)
        problems.push(`${id}: leaves the card: "${text}"`);
    }
    for (let i = 0; i < lines.length; i += 1)
      for (let j = i + 1; j < lines.length; j += 1) {
        const a = lines[i];
        const b = lines[j];
        // Shrink a little: glyph boxes include line gap.
        const sa = {
          x: a.b.x + 0.5,
          y: a.b.y + a.b.h * 0.22,
          w: a.b.w - 1,
          h: a.b.h * 0.6,
        };
        const sb = {
          x: b.b.x + 0.5,
          y: b.b.y + b.b.h * 0.22,
          w: b.b.w - 1,
          h: b.b.h * 0.6,
        };
        if (overlap(sa, sb) > 0.5)
          problems.push(`${id}: text overlaps text: "${a.text}" / "${b.text}"`);
      }
    // Text whose middle lies in a box must stay inside it.
    const boxes = [
      ...svg.querySelectorAll(
        'rect.dd-head, rect.dd-headbox, rect.dd-pill, rect.dd-kind, rect.dd-g-tile, rect.dd-fam, rect.dd-notrun, rect.dd-box',
      ),
    ].map(boxOf);
    for (const { text, b } of lines) {
      const cx = b.x + b.w / 2;
      const cy = b.y + b.h / 2;
      for (const r of boxes) {
        const inside = cx > r.x && cx < r.x + r.w && cy > r.y && cy < r.y + r.h;
        if (!inside) continue;
        if (b.x < r.x + 0.5 || b.x + b.w > r.x + r.w - 0.5)
          problems.push(`${id}: runs out of its box: "${text}"`);
      }
    }
    // Text must not sit on drawn shapes it does not belong to.
    const shapes = [
      ...svg.querySelectorAll(
        'g.dd-glyph, g.dd-stack, g.dd-pic, rect.dd-head, rect.dd-headbox, rect.dd-pill, rect.dd-kind, rect.dd-band, path.dd-tap-head, path.dd-loop, path.dd-e, circle.dd-node, path.dd-node, rect.dd-base',
      ),
    ].map(boxOf);
    for (const { text, b, cls } of lines) {
      if (/dd-t--(glyph|head|pill|chip|badge)/.test(cls)) continue;
      const sb = {
        x: b.x + 0.5,
        y: b.y + b.h * 0.25,
        w: b.w - 1,
        h: b.h * 0.55,
      };
      for (const r of shapes)
        if (overlap(sb, r) > 1.5) {
          problems.push(`${id}: text on a shape: "${text}"`);
          break;
        }
    }
  }
  document.getElementById('report').textContent = problems.length
    ? problems.join('\n')
    : 'no problems found';
}
