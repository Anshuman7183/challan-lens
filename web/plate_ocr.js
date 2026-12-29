/* Indian number plate reader. The same steps, names and limits as tvd/plate_ocr.py.

The text model gives a probability for every character at every step. Instead of taking the best
character each time, we look for the most likely string that is also a legal Indian plate number. */
import { argmax, blur, cut, gray, percentile, picture, resize, shear, side_to_side, smooth, sobel } from "./image.js";

const STATES = new Set(("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ " +
  "NL OD OR PB PY RJ SK TN TR TS TG UK UA UP WB").split(" "));
const PLATE_RE = /^(?:([A-Z]{2})\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-HJ-NP-Z]{1,2})$/;
export const CHARS = ["", ..."0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", " "];

export function is_valid_plate(text) {
  const m = PLATE_RE.exec(text);
  return !!m && (m[1] === undefined || STATES.has(m[1]));
}

export function pretty(text) {
  const m = /^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{4})$/.exec(text);
  return m ? m.slice(1).filter(Boolean).join(" ") : text;
}

/* confidence: chance of the weakest character. valid: legal Indian format. raw: before the format rules. */
const plate_read = (text, confidence, valid, raw) => ({ text, confidence, valid, raw });


/* The legal shapes. L is a letter, D a digit. Rare shapes cost a little, so that they are chosen only
when the picture says so. */
const TEMPLATES = [];
for (const d of [2, 1]) for (const a of [2, 1, 3, 0]) TEMPLATES.push("LL" + "D".repeat(d) + "L".repeat(a) + "DDDD");
TEMPLATES.push("DDBHDDDDLL", "DDBHDDDDL");
const PRIOR = { LLDDLLDDDD: 0, LLDDLDDDD: 0.7, LLDDLLLDDDD: 1.5, LLDLLDDDD: 2, LLDLDDDD: 2, LLDLLLDDDD: 1.5,
  LLDDDDDD: 3, LLDDDDD: 4 };
const COST = TEMPLATES.map(t => PRIOR[t] ?? 3);
const N = Math.max(...TEMPLATES.map(t => t.length)), K = TEMPLATES.length, C = 36, NO = -1e9;
/* MASK is 0 where template k allows character c at place i, else a huge cost. */
const MASK = new Float64Array(K * N * C).fill(NO);
TEMPLATES.forEach((t, k) => [...t].forEach((s, i) => {
  const [from, to] = s === "D" ? [0, 10] : s === "L" ? [10, 36] : [CHARS.indexOf(s) - 1, CHARS.indexOf(s)];
  MASK.fill(0, (k * N + i) * C + from, (k * N + i) * C + to);
}));

/* Best path through every template at once (Viterbi search over CTC output).
V[k, i, c]: template k is writing character c at place i.
B[k, i]:    template k has finished i characters and is between characters. */
export function _search(lp, skip) {
  const steps = [];
  let V = new Float64Array(K * N * C).fill(NO), B = new Float64Array(K * (N + 1)).fill(NO);
  for (let k = 0; k < K; k++) B[k * (N + 1)] = 0;
  for (const row of lp) {
    const chars = row.subarray(1, 1 + C);
    const junk = Math.max(Math.max(...row.subarray(1)) - skip, row[0]);    // text outside the plate is allowed at a cost
    const how = new Uint8Array(K * N * C), a1 = new Uint8Array(K * N), a2 = new Uint8Array(K * N);
    const fromchar = new Uint8Array(K * (N + 1)), nV = new Float64Array(K * N * C), nB = new Float64Array(K * (N + 1));
    for (let k = 0; k < K; k++) {
      let m1 = NO, m2 = NO, best = -1;                   // the best and second best character of the place before
      nB[k * (N + 1)] = B[k * (N + 1)] + junk;
      for (let i = 0; i < N; i++) {
        const at = (k * N + i) * C, gap = B[k * (N + 1) + i];
        let first = 0, second = -1;
        for (let c = 1; c < C; c++) if (V[at + c] > V[at + first]) first = c;
        for (let c = 0; c < C; c++) if (c !== first && (second < 0 || V[at + c] > V[at + second])) second = c;
        for (let c = 0; c < C; c++) {
          const before = c === best ? m2 : m1;             // the same letter twice needs a gap
          let v = V[at + c], h = 0;
          if (gap > v) { v = gap; h = 1; }
          if (before > v) { v = before; h = 2; }
          how[at + c] = h;
          nV[at + c] = v + chars[c] + MASK[at + c];
        }
        m1 = V[at + first]; m2 = V[at + second]; best = first;
        a1[k * N + i] = first; a2[k * N + i] = second;
        const next = k * (N + 1) + i + 1;
        fromchar[next] = m1 > B[next] ? 1 : 0;
        nB[next] = Math.max(B[next], m1) + (i + 1 === TEMPLATES[k].length ? junk : row[0]);
      }
    }
    steps.push({ how, a1, a2, fromchar });
    V = nV; B = nB;
  }
  return TEMPLATES.map((t, k) => {
    const n = t.length, end = (k * N + n - 1) * C, text = Array(n).fill("?"), prob = Array(n).fill(0);
    let c = argmax(V.subarray(end, end + C)), i = n, blank = true, score = B[k * (N + 1) + n];
    if (V[end + c] > score) { score = V[end + c]; i = n - 1; blank = false; }
    for (let s = steps.length - 1; s >= 0; s--) {
      const { how, a1, a2, fromchar } = steps[s];
      if (blank) {
        if (fromchar[k * (N + 1) + i]) { i--; c = a1[k * N + i]; blank = false; }
        continue;
      }
      text[i] = CHARS[c + 1];
      prob[i] = Math.max(prob[i], Math.exp(lp[s][c + 1]));
      const h = how[(k * N + i) * C + c];
      if (h === 1) blank = true;
      else if (h === 2) { i--; c = a1[k * N + i] !== c ? a1[k * N + i] : a2[k * N + i]; }
    }
    return [score - COST[k], text.join(""), Math.min(...prob)];
  });
}

export function greedy(lp) {
  let text = "", last = 0;
  const prob = [];
  for (const row of lp) {
    const k = argmax(row);
    if (k && k !== last && CHARS[k] !== " ") { text += CHARS[k].toUpperCase(); prob.push(Math.exp(row[k])); }
    last = k;
  }
  return [text, prob];
}

/* The model often takes the O of OD (Odisha) for a D, which gives DD (Dadra, Daman and Diu).
DD only has the districts 01 to 03, so DD05 has to be OD05. Odisha has about 25 times as many
registered vehicles, so DD needs much better evidence. */
export function odisha_or_daman(p, district) {
  const [O, o, D, d] = [..."OoDd"].map(c => CHARS.indexOf(c));
  p = p.map(row => row.slice());
  let t = Math.max(0, p.findIndex(row => row[D] + row[d] > 0.3));
  for (; t < p.length && p[t][D] + p[t][d] > 0.05; t++) {        // the steps that write the first letter
    const isO = p[t][O] + p[t][o], isD = p[t][D] + p[t][d];
    const share = ["01", "02", "03"].includes(district) ? (25 * isO) / (25 * isO + isD) : 1;
    p[t][o] = p[t][d] = 0;
    p[t][O] = (isO + isD) * share; p[t][D] = (isO + isD) * (1 - share);
  }
  return p;
}

/* p has one row of 64 probabilities for every step from left to right. */
export function decode(p, skip = 1) {
  let r = _decode(p, skip);
  if (r.text.startsWith("DD") && r.valid) {
    const district = /^DD(\d{1,2})[A-Z]{0,3}\d{4}$/.exec(r.text)[1];      // older plates may have one digit
    r = _decode(odisha_or_daman(p, district.padStart(2, "0")), skip);
    if (r.text.startsWith("DD")) r.confidence = Math.min(r.confidence, 0.5);
  }
  return r;
}

function _decode(p, skip) {
  const lp = p.map(row => {
    const l = row.map(v => Math.log(Math.min(1, Math.max(1e-9, v))));
    for (let c = 11; c < 37; c++) {                     // plates only have capitals, so add up "a" and "A"
      const high = Math.max(l[c], l[c + 26]), low = Math.min(l[c], l[c + 26]);
      l[c] = high + Math.log1p(Math.exp(low - high));
      l[c + 26] = -20.7;
    }
    return l;
  });
  const [raw, prob] = greedy(lp);
  if (is_valid_plate(raw)) return plate_read(raw, Math.min(...prob), true, raw);
  if (raw.length < 5) return plate_read(raw, 0, false, raw);
  let best = null;
  for (const [score, text, chance] of _search(lp, skip)) {
    const s = score - (is_valid_plate(text) ? 0 : 4);
    if (!best || s > best[0]) best = [s, text, chance];
  }
  return plate_read(best[1], best[2], is_valid_plate(best[1]), raw);
}


const HEIGHT = 96;        // every plate is scaled to this height before its lines are looked for

/* Strong where the picture changes from left to right, as it does at every letter. */
function _letter_edges(img) {
  const e = sobel(blur(gray(img)));
  e.data = e.data.map(Math.abs);
  const most = Math.fround(percentile(e.data, 97));
  e.data = e.data.map(v => Math.min(v, most));
  return e;
}

const row_sums = img => Array.from({ length: img.h }, (_, y) =>
  img.data.subarray(y * img.w, (y + 1) * img.w).reduce((a, b) => a + b, 0));

/* Undo the slope of a plate seen from the side. Tries many slopes and keeps the one that gathers the
letters into the sharpest rows. Returns the levelled picture, its letter edges, and how much text each row holds. */
export function level(img, limit = 0.6) {
  const W = Math.max(24, Math.floor((img.w * HEIGHT) / img.h));
  img = resize(img, W, HEIGHT, img.h > HEIGHT ? "area" : "linear");
  let edges = _letter_edges(img);
  const m = Math.trunc(W * 0.08), inside = picture(W, HEIGHT, 1, new Float32Array(W * HEIGHT));
  for (let y = 4; y < HEIGHT - 4; y++) inside.data.fill(1, y * W + m, y * W + W - m);   // the plate's own frame would mislead it
  edges.data = edges.data.map((v, i) => v * inside.data[i]);

  const lean = (a, k, replicate) => {
    const pad = Math.trunc(Math.abs(k) * W) + 1;
    return shear(a, k, k < 0 ? pad : 0, HEIGHT + pad, replicate);
  };
  const sharp = k => {
    const r = row_sums(lean(edges, k)), all = r.reduce((a, b) => a + b, 0) + 1e-6;
    return r.reduce((a, v) => a + (v / all) ** 2, 0);
  };
  const slopes = Array.from({ length: 49 }, (_, i) => i * ((2 * limit) / 48) - limit);
  slopes[48] = limit;
  const k = slopes[argmax(slopes.map(sharp))];
  edges = lean(edges, k);
  const seen = row_sums(lean(inside, k));
  // Average over the real picture only, not over the corners that levelling adds.
  const rows = row_sums(edges).map((v, y) => (seen[y] > 0.3 * (W - 2 * m) ? v / Math.max(seen[y], 1) : 0));
  return [lean(img, k, true), edges, smooth(rows, 5)];
}

/* First row, emptiest row near the middle, and end of the text. The last value says how full that
middle row is: under about 0.6 for two lines, over 0.9 for one line. */
export function text_rows(rows) {
  const whole = [0, rows.length >> 1, rows.length, 1];
  if (Math.max(...rows) <= 0) return whole;
  const least = 0.35 * percentile(rows.filter(v => v > 0), 90);
  const a = rows.findIndex(v => v > least), b = rows.findLastIndex(v => v > least) + 1;
  if (b - a < 8) return whole;
  const x = a + ((b - a) >> 2), y = a + Math.floor(((b - a) * 3) / 4);
  const c = x + argmax(rows.slice(x, y).map(v => -v));
  return [a, c, b, rows[c] / (percentile(rows.slice(a, b), 75) + 1e-6)];
}

/* Put the two lines of a plate next to each other, the way the reading model expects them. */
export function side_by_side(top, bottom, same_width) {
  if (same_width) {
    const T = Math.max(top.h, bottom.h), W = Math.max(top.w, bottom.w);
    return side_to_side(resize(top, W, T), resize(bottom, W, T));
  }
  const small = x => resize(x, Math.max(6, Math.floor((x.w * 48) / x.h)), 48);
  return side_to_side(small(top), small(bottom));
}

/* Cut off the empty space left and right of the letters. The model fills such gaps with invented letters. */
export function _trim(line, edges) {
  const mean = new Float64Array(edges.w);
  edges.data.forEach((v, i) => { mean[i % edges.w] += v / edges.h; });
  const col = smooth(mean, 7), least = 0.35 * percentile(col, 85), i = [];
  col.forEach((v, x) => { if (v > least) i.push(x); });
  if (i.length < 3) return line;
  const m = Math.max(2, Math.floor(edges.h / 5));
  return cut(line, Math.max(0, i[0] - m), 0, i.at(-1) + 1 + m, line.h);
}

/* Several looks at one plate vote. Looks that disagree lower the confidence. */
export function combine(reads) {
  const surest = list => list.reduce((a, b) => (b.confidence > a.confidence ? b : a));
  const good = reads.filter(r => r.valid);
  if (!good.length) return surest(reads);
  const votes = new Map();
  let all = 0;
  for (const r of good) { votes.set(r.text, (votes.get(r.text) ?? 0) + r.confidence); all += r.confidence; }
  const [top, share] = [...votes].reduce((a, b) => (b[1] > a[1] ? b : a));
  const best = surest(good.filter(r => r.text === top));
  return plate_read(top, (best.confidence * share) / (all + 1e-9), true, best.raw);
}

/* The model wants 48 rows and 320 columns, blue first, from -1 to 1. The rest stays black. */
export function _prep(img, width) {
  const nw = width || Math.max(1, Math.min(Math.trunc((img.w * 48) / img.h), 320));
  const small = resize(img, nw, 48), out = new Float32Array(3 * 48 * 320).fill(-1);
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < nw; x++) {
      for (let c = 0; c < 3; c++) out[(c * 48 + y) * 320 + x] = (small.data[(y * nw + x) * 3 + c] / 255 - 0.5) / 0.5;
    }
  }
  return out;
}

/* More versions of the picture for the model: levelled, and with its two lines side by side. */
export function _more_looks(img) {
  const [flat, edges, rows] = level(img), [a, c, b, middle] = text_rows(rows);
  const p = Math.trunc((b - a) * 0.06) + 1, q = Math.max(1, Math.trunc((b - a) * 0.03));
  const part = (x, from, to) => cut(x, 0, Math.max(0, from), x.w, to);
  const fit = n => Math.trunc(Math.max(60, Math.min(320, n)));
  const band = part(flat, a - p, b + p), natural = (band.w / band.h) * 48;
  const looks = [_prep(band)];
  if (middle > 0.7) return [...looks, ...[0.8, 1.25].map(k => _prep(band, fit(natural * k)))];      // one line
  const top = part(flat, a - p, c + q), bottom = part(flat, c - q, b + p);
  const full = side_by_side(top, bottom, true);
  const tight = side_by_side(_trim(top, part(edges, a, c)), _trim(bottom, part(edges, c, b)), false);
  return [...looks, ...[200, 240, 280].map(n => _prep(full, n)), ...[180, 220, 260].map(n => _prep(tight, n)),
    ...[0.6, 0.7, 0.8].map(k => _prep(tight, fit(tight.w * k)))];
}

export class PlateReader {
  constructor(run) { this.run = run; }

  /* Read one plate picture. */
  async read(img) {
    if (img.h < 6 || img.w < 12) return plate_read("", 0, false, "");
    const looks = [_prep(img)];
    if (img.w / img.h < 2.4) looks.push(..._more_looks(img));      // two lines, or one line seen at an angle
    const x = new Float32Array(looks.length * looks[0].length);
    looks.forEach((l, i) => x.set(l, i * l.length));
    const [{ data, dims: [, steps, chars] }] = await this.run(x, [looks.length, 3, 48, 320]);
    return combine(looks.map((_, i) => decode(Array.from({ length: steps }, (_, t) =>
      data.slice((i * steps + t) * chars, (i * steps + t + 1) * chars)))));
  }
}
