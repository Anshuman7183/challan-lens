import assert from "node:assert/strict";
import { test } from "node:test";
import * as ocr from "../../web/plate_ocr.js";
import { cut } from "../../web/image.js";
import { expected, few, image, near, numbers, same_picture } from "./unpack.js";

const texts = expected("texts"), plates = expected("plates");
const read = ([text, confidence, valid, raw]) => ({ text, confidence, valid, raw });

/* The same probabilities as spread() in make_expected.py */
const spread = steps => steps.map(step => {
  const row = new Float32Array(ocr.CHARS.length).fill((1 - step.reduce((a, [, v]) => a + v, 0)) / (ocr.CHARS.length - step.length));
  for (const [k, v] of step) row[k] = v;
  return row;
});

/* numpy and JavaScript round the logarithm of a 32-bit number differently in the last digit, so the
confidence may differ by 0.00001. The text must be the same. */
function same_read(got, want, what) {
  assert.deepEqual([got.text, got.valid, got.raw], [want.text, want.valid, want.raw], what);
  near([got.confidence], [want.confidence], 1e-5, what);
}

test("the format search finds the same plate as in Python", () => {
  for (const t of texts.decode) same_read(ocr.decode(spread(t.steps), t.skip), read(t.out), `raw text ${t.out[3]}`);
  assert.ok(texts.decode.filter(t => t.out[2] && t.out[0] !== t.out[3]).length > 20, "the search must have something to do");
});

test("OD and DD are told apart by the same rule", () => {
  for (const t of texts.odisha) {
    near(ocr.odisha_or_daman(spread(t.steps), t.district).flatMap(row => [...row]), numbers(t.out), 1e-6, t.district);
  }
  const first = t => ocr.CHARS[t.steps.find(([[k]]) => k > 0)[0][0]].toUpperCase();      // what the model saw first
  assert.ok(texts.decode.some(t => t.out[0].startsWith("OD") && first(t) === "D"), "a DD must have become OD");
  assert.ok(texts.decode.some(t => t.out[0].startsWith("DD") && t.out[1] <= 0.5), "a DD must have stayed DD");
});

test("several looks vote as in Python", () => {
  for (const t of texts.combine) same_read(ocr.combine(t.reads.map(read)), read(t.out), "vote");
});

test("legal plate numbers and how they are written", () => {
  for (const [text, valid, pretty] of texts.format) {
    assert.equal(ocr.is_valid_plate(text), valid, text);
    assert.equal(ocr.pretty(text), pretty, text);
  }
});

/* The levelled picture must be the same, pixel by pixel, and the cuts at the same rows. The letter edges, numbers up
to about 1000, are sums of 32-bit numbers and may differ by 0.01. */
test("a plate is levelled and cut at the same rows", () => {
  for (const t of plates) {
    const what = t.lines.join(" / "), [flat, edges, rows] = ocr.level(image(t.img));
    same_picture(flat, t.flat, 0, what);
    near(few(edges.data), numbers(t.edges), 0.01, `${what}, edges`);
    near(rows, numbers(t.rows), 0.01, `${what}, rows`);
    const [a, c, b, middle] = ocr.text_rows(rows);
    assert.deepEqual([a, c, b], t.text.slice(0, 3), what);
    near([middle], [t.text[3]], 1e-3, `${what}, middle`);
  }
  assert.deepEqual(plates.map(t => t.text[3] > 0.7), plates.map(t => t.lines.length === 1), "one line or two");
});

test("the two lines are trimmed and joined in the same way", () => {
  for (const t of plates) {
    const [flat, edges] = ocr.level(image(t.img)), [a, c, b] = t.text;
    const part = (x, from, to) => cut(x, 0, from, x.w, to), top = part(flat, a, c), bottom = part(flat, c, b);
    same_picture(ocr.side_by_side(top, bottom, true), t.full, 0, "full");
    same_picture(ocr.side_by_side(ocr._trim(top, part(edges, a, c)), ocr._trim(bottom, part(edges, c, b)), false), t.tight, 0, "tight");
  }
});

/* One step of 255 would be 0.008 here. The allowed 0.000001 is only the rounding of 32-bit numbers. */
test("the reading model gets the same versions of the picture", async () => {
  for (const t of plates) {
    let given;
    const run = async (x, dims) => {
      given = { x, n: dims[0] };
      const data = new Float32Array(dims[0] * 40 * 64);
      for (let i = 0; i < data.length; i += 64) data[i] = 1;
      return [{ data, dims: [dims[0], 40, 64] }];
    };
    const r = await new ocr.PlateReader(run).read(image(t.img));
    assert.deepEqual([r.text, r.confidence, r.valid], ["", 0, false]);
    assert.equal(given.n, t.looks.length, "number of looks");
    const size = given.x.length / given.n;
    t.looks.forEach((l, i) => near(few(given.x.subarray(i * size, (i + 1) * size), 1200), numbers(l), 1e-6, `look ${i}`));
  }
});

test("a tiny picture is not read", async () => {
  const r = await new ocr.PlateReader(() => assert.fail("the model must not run")).read({ w: 11, h: 5, c: 3 });
  assert.equal(r.valid, false);
});
