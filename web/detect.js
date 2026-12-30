/* Finds vehicles, riders, helmets and plates in one picture. The same steps, names and limits as tvd/detect.py. */
import { argmax, cut, picture, resize, rint } from "./image.js";
import { PlateReader } from "./plate_ocr.js";

const COCO = { 0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck" };
const VEHICLES = new Set(["car", "motorcycle", "bus", "truck"]);
const sigmoid = v => 1 / (1 + Math.exp(-v));

export class Box {
  constructor(x1, y1, x2, y2, label, score) { Object.assign(this, { x1, y1, x2, y2, label, score }); }
  get w() { return this.x2 - this.x1; }
  get h() { return this.y2 - this.y1; }
  xyxy() { return [this.x1, this.y1, this.x2, this.y2]; }
}

/* no_helmet: chance of no helmet; null if the head is too small to judge. head: where the helmet check saw the head */
const rider = (box, no_helmet = null, head = null) => ({ box, no_helmet, head });
const vehicle = (box, riders = []) => ({ box, riders });

export function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1), h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  return w <= 0 || h <= 0 ? 0 : (w * h) / (a.w * a.h + b.w * b.h - w * h);
}

export function crop(img, [x1, y1, x2, y2], pad = 0) {
  const px = (x2 - x1) * pad, py = (y2 - y1) * pad;
  return cut(img, Math.trunc(Math.max(0, x1 - px)), Math.trunc(Math.max(0, y1 - py)),
    Math.trunc(Math.min(img.w, x2 + px)), Math.trunc(Math.min(img.h, y2 + py)));
}

/* Where the head sits in a rider's box. The helmet model was trained on exactly this crop. */
export function head_box(b) {
  const s = Math.max(Math.min(b.h * 0.42, b.w * 1.15), 12), cx = (b.x1 + b.x2) / 2;
  return [cx - s / 2, b.y1 - 0.06 * s, cx + s / 2, b.y1 + 0.94 * s];
}

/* The numbers a model wants: first all red values, then green, then blue. Our pictures have blue first. */
function red_first(img, change, out, at = 0) {
  const n = img.w * img.h;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[at + c * n + i] = change(img.data[i * 3 + 2 - c], c);
  }
  return out;
}


/* D-FINE small, trained on COCO (Apache-2.0). */
export class RoadUsers {
  constructor(run) { this.run = run; }

  async call(img, min_score = 0.35) {
    const x = red_first(resize(img, 640, 640), v => v / 255, new Float32Array(3 * 640 * 640));
    const [logits, boxes] = await this.run(x, [1, 3, 640, 640]);
    const kinds = logits.dims[2], out = [];
    for (let i = 0; i < logits.dims[1]; i++) {
      const row = logits.data.subarray(i * kinds, (i + 1) * kinds), c = argmax(row), s = sigmoid(row[c]);
      if (s < min_score || !(c in COCO)) continue;
      const [cx, cy, w, h] = boxes.data.subarray(i * 4, i * 4 + 4);
      out.push(new Box((cx - w / 2) * img.w, (cy - h / 2) * img.h, (cx + w / 2) * img.w, (cy + h / 2) * img.h, COCO[c], s));
    }
    return drop_doubles(out);
  }
}

/* One lorry can be seen as a truck and as a bus. Keep the surer one. */
export function drop_doubles(boxes) {
  const keep = [];
  for (const b of [...boxes].sort((a, b) => b.score - a.score)) {
    const same = k => k.label === b.label || (VEHICLES.has(k.label) && VEHICLES.has(b.label));
    if (!keep.some(k => same(k) && iou(k, b) > 0.7)) keep.push(b);
  }
  return keep;
}


/* DINOv2-small picture features (Apache-2.0) and two small classifiers trained for this project. The features describe
9 x 9 small parts of the crop. The first classifier says which parts show the head, the second looks only at those. */
export class HelmetCheck {
  static MEAN = [0.485, 0.456, 0.406];
  static STD = [0.229, 0.224, 0.225];
  static MIN_HEAD = 40;     // pixels. Below this too many heads are judged wrongly
  static PARTS = 9;         // the crop is 126 pixels wide and one part is 14
  static SIZE = 3.5;        // the head is about this many times as wide as its parts are spread out

  constructor(run, { w, b, head_w, head_b }) { Object.assign(this, { run, w, b, head_w, head_b }); }

  /* 384 numbers for each of the 81 parts of each crop. */
  async parts(crops) {
    const { MEAN, STD } = HelmetCheck, n = 3 * 126 * 126, x = new Float32Array(crops.length * n);
    crops.forEach((c, i) => red_first(resize(c, 126, 126, "area"), (v, k) => (v / 255 - MEAN[k]) / STD[k], x, i * n));
    const [{ data, dims: [, all, size] }] = await this.run(x, [crops.length, 3, 126, 126]);     // number 0 is the whole crop
    return crops.map((_, i) => Array.from({ length: all - 1 }, (_, p) => data.subarray((i * all + p + 1) * size, (i * all + p + 2) * size)));
  }

  /* For one crop: the chance of no helmet, and the middle and size of the head as fractions of the crop. */
  look(parts) {
    const { PARTS, SIZE } = HelmetCheck, dot = (a, b) => { let sum = a.length === b.length ? 0 : NaN; for (let k = 0; k < a.length; k++) sum += a[k] * b[k]; return sum; };
    let share = parts.map(p => Math.exp(Math.min(dot(p, this.head_w) + this.head_b, 8)));
    const all = share.reduce((a, b) => a + b), mean = f => share.reduce((sum, v, i) => sum + v * f(i), 0);
    share = share.map(v => v / all);
    const x = i => (i % PARTS + 0.5) / PARTS, y = i => (Math.floor(i / PARTS) + 0.5) / PARTS;
    const cx = mean(x), cy = mean(y), spread = Math.sqrt(mean(i => (x(i) - cx) ** 2 + (y(i) - cy) ** 2));
    return [sigmoid(mean(i => dot(parts[i], this.w)) + this.b), cx, cy, Math.min(Math.max(SIZE * spread, 0.25), 1)];
  }

  /* For each rider [chance of no helmet, where the head is], or null if the head can't be judged. */
  async call(img, riders) {
    const out = riders.map(() => null), todo = [];
    riders.forEach((r, i) => {
      const hb = head_box(r);
      // A head cut off by the edge of the picture can't be judged either.
      if (hb[2] - hb[0] >= HelmetCheck.MIN_HEAD && r.y1 > 1) todo.push([i, hb]);
    });
    if (todo.length) {
      const parts = await this.parts(todo.map(([, hb]) => crop(img, hb)));
      todo.forEach(([i, hb], j) => {
        const [chance, cx, cy, size] = this.look(parts[j]);
        // Code and weights of two versions must not work together. Without this, "not a number" would count as a helmet.
        if (!Number.isFinite(chance)) throw new Error("The helmet check gave no number. The files of the page do not fit together.");
        const x1 = Math.max(0, hb[0]), y1 = Math.max(0, hb[1]), x2 = Math.min(img.w, hb[2]), y2 = Math.min(img.h, hb[3]);
        const x = x1 + cx * (x2 - x1), y = y1 + cy * (y2 - y1), w = size * (x2 - x1), h = size * (y2 - y1);
        out[i] = [chance, [x - w / 2, y - h / 2, x + w / 2, y + h / 2]];
      });
    }
    return out;
  }
}


/* The preparation inside the Python package open_image_models (MIT): the picture keeps its shape, becomes
as big as fits into the square, and the rest is grey. */
export function letterbox(img, size) {
  const r = Math.min(size / img.h, size / img.w), nw = rint(img.w * r), nh = rint(img.h * r);
  const dw = (size - nw) / 2, dh = (size - nh) / 2, left = rint(dw - 0.1), top = rint(dh - 0.1);
  const small = resize(img, nw, nh), out = picture(size, size);
  out.data.fill(114);
  for (let y = 0; y < nh; y++) out.data.set(small.data.subarray(y * nw * 3, (y + 1) * nw * 3), ((y + top) * size + left) * 3);
  return [out, r, dw, dh];
}

/* YOLOv9-tiny plate detector from open-image-models (MIT). */
export class PlateFinder {
  constructor(run) { this.run = run; }

  /* Returns the best plate as [x1, y1, x2, y2, score], or null. */
  async call(img) {
    if (Math.min(img.w, img.h) < 16) return null;
    const [square, r, dw, dh] = letterbox(img, 384);
    const [{ data }] = await this.run(red_first(square, v => v / 255, new Float32Array(3 * 384 * 384)), [1, 3, 384, 384]);
    let best = null;
    for (let i = 0; i < data.length; i += 7) {            // one row: picture, x1, y1, x2, y2, kind, score
      const [, x1, y1, x2, y2, , score] = data.subarray(i, i + 7);
      if (score < 0.3 || (best && score <= best[4])) continue;
      best = [...[(x1 - dw) / r, (y1 - dh) / r, (x2 - dw) / r, (y2 - dh) / r].map(Math.trunc), score];
    }
    return best;
  }
}


/* Drop the same person found twice, and people standing behind the bike. */
export function _real_riders(v) {
  const keep = [];
  for (const r of [...v.riders].sort((a, b) => b.box.score - a.box.score)) {
    const b = r.box, h = head_box(b), size = h[2] - h[0], cx = (h[0] + h[2]) / 2, cy = (h[1] + h[3]) / 2;
    let ok = true;
    for (const { box: q } of keep) {
      const g = head_box(q);
      const apart = Math.hypot(cx - (g[0] + g[2]) / 2, cy - (g[1] + g[3]) / 2) / Math.min(size, g[2] - g[0]);
      const shared = Math.max(0, Math.min(b.x2, q.x2) - Math.max(b.x1, q.x1)) * Math.max(0, Math.min(b.y2, q.y2) - Math.max(b.y1, q.y1));
      const inside = shared / Math.min(b.w * b.h, q.w * q.h);
      if (apart < 0.35 || (apart < 0.6 && inside > 0.8)) ok = false;          // the same person again
    }
    if (keep.length) {                                    // everyone on one bike is about the same distance away
      const size = b.h / keep[0].box.h;
      if (!(size > 0.55 && size < 1.6) || b.score < 0.45) ok = false;
    }
    if (ok) keep.push(r);
  }
  return keep;
}

/* Put each person on the motorcycle they are sitting on. */
export function seat_riders(boxes) {
  const vehicles = boxes.filter(b => VEHICLES.has(b.label)).map(b => vehicle(b));
  const motos = vehicles.filter(v => v.box.label === "motorcycle");
  const bicycles = boxes.filter(b => b.label === "bicycle").map(b => vehicle(b));
  for (const p of boxes.filter(b => b.label === "person")) {
    let best = null, score = 0;
    for (const v of [...motos, ...bicycles]) {
      const m = v.box, ox = Math.min(p.x2, m.x2) - Math.max(p.x1, m.x1), across = ox / Math.max(p.w, 1);
      const sits = m.y1 + 0.25 * m.h <= p.y2 && p.y2 <= m.y2 + 0.12 * m.h;    // feet are at the bike, not below it
      const above = p.y1 < m.y1 + 0.25 * m.h;                                 // head is above the bike
      const size = p.h / Math.max(m.h, 1), similar = size > 0.35 && size < 2.8;
      if (across > 0.5 && sits && above && similar && across * p.score > score) { best = v; score = across * p.score; }
    }
    if (best) best.riders.push(rider(p));
  }
  for (const v of motos) v.riders = _real_riders(v);
  return vehicles;
}


/* Everything needed to understand one picture. `step` hears which step starts, for the page. */
export class Analyser {
  constructor({ road, helmet, finder, reader }, step = () => {}) { Object.assign(this, { road, helmet, finder, reader, step }); }

  static from(run, helmet, step) {
    return new Analyser({ road: new RoadUsers(run.road_users), helmet: new HelmetCheck(run.features, helmet),
      finder: new PlateFinder(run.plate_finder), reader: new PlateReader(run.plate_ocr) }, step);
  }

  async vehicles(img) {
    this.step("vehicles");
    this.boxes = await this.road.call(img);
    this.step("riders");
    const vs = seat_riders(this.boxes), rs = vs.flatMap(v => v.riders);
    this.step("helmets");
    (await this.helmet.call(img, rs.map(r => r.box))).forEach((got, i) => { if (got) [rs[i].no_helmet, rs[i].head] = got; });
    return vs;
  }

  /* Find and read the plate of one vehicle. Returns [plate_read, plate picture] or null. */
  async plate(img, v) {
    this.step("find plate");
    const c = crop(img, v.xyxy(), 0.05), b = await this.finder.call(c);
    if (!b) return null;
    this.step("read plate");
    const pic = crop(c, b.slice(0, 4), 0.04);
    return [await this.reader.read(pic), pic];
  }
}
