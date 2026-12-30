import assert from "node:assert/strict";
import { test } from "node:test";
import { Box, HelmetCheck, PlateFinder, RoadUsers, head_box, seat_riders } from "../../web/detect.js";
import { expected, few, image, near, numbers } from "./unpack.js";

const plain = b => [...b.xyxy(), b.label, b.score];
const models = expected("models");
const tensor = p => ({ data: numbers(p), dims: p.shape });

/* Both sides use 64-bit numbers here. Only the last digit may differ. */
test("the same riders are put on the same two-wheelers as in Python", () => {
  let seated = 0;
  for (const t of expected("riders")) {
    const boxes = t.boxes.map(b => new Box(...b));
    boxes.forEach((b, i) => near(head_box(b), t.heads[i], 1e-9, "head box"));
    const got = seat_riders(boxes).map(v => [boxes.indexOf(v.box), v.riders.map(r => boxes.indexOf(r.box))]);
    assert.deepEqual(got, t.vehicles);
    seated += got.flatMap(v => v[1]).length;
  }
  assert.ok(seated > 50, "the made-up streets must have riders");
});

/* Python keeps the model's boxes in 32-bit numbers, so positions of up to 60 pixels may differ by 0.0001. */
test("road users: the model is given the same numbers, and its answer means the same", async () => {
  const t = models.road;
  let given;
  const road = new RoadUsers(async (x, dims) => { given = x; assert.deepEqual(dims, [1, 3, 640, 640]); return [tensor(t.logits), tensor(t.boxes)]; });
  const got = (await road.call(image(t.img))).map(plain);
  assert.deepEqual(got.map(b => b[4]), t.out.map(b => b[4]));
  got.forEach((b, i) => near([...b.slice(0, 4), b[5]], [...t.out[i].slice(0, 4), t.out[i][5]], 1e-4, "box"));
  near(few(given), numbers(t.given), 1e-6, "the model's input");
});

/* Hundreds of 32-bit numbers are added up in another order, so the results may differ a little. */
test("helmets: the same heads are judged, with the same numbers", async () => {
  const t = models.helmet;
  let given;
  const run = async (x, dims) => {
    given = x;
    assert.deepEqual(dims, [4, 3, 126, 126]);               // one head is too small, and one person is cut off at the top
    return [{ data: Float32Array.from({ length: 4 * 82 * 384 }, (_, i) => Math.sin(i * 0.37)), dims: [4, 82, 384] }];
  };
  const wave = (k, by) => Float32Array.from({ length: 384 }, (_, i) => Math.sin(i * k) / by);
  const check = new HelmetCheck(run, { w: wave(0.11, 1), b: -0.4, head_w: wave(0.23, 9), head_b: 0.3 });
  const got = await check.call(image(t.img), t.riders.map(b => new Box(...b)));
  assert.deepEqual(got.map(v => v === null), t.out.map(v => v === null));
  got.forEach((v, i) => {
    if (!v) return;
    near([v[0]], [t.out[i][0]], 1e-5, "chance of no helmet");
    near(v[1], t.out[i][1], 1e-3, "where the head is");
  });
  const unit = k => Float32Array.from({ length: 384 }, (_, i) => +(i === k)), easy = new HelmetCheck(run, { w: unit(1), b: -0.4, head_w: unit(0), head_b: 0.3 });
  for (const { parts, out } of models.look) {
    const all = Array.from({ length: 81 }, () => Float32Array.of(-10, ...new Array(383).fill(0)));
    for (const [p, ...first] of parts) all[p].set(first);
    near(easy.look(all), out, 1e-6, `the answer for ${JSON.stringify(parts)}`);
  }
  near(few(given), numbers(t.given), 1e-6, "the model's input");
});

/* A browser can mix files of two versions. Then the page must say that something went wrong, not that all is good. */
test("helmets: a chance that is not a number stops the check", async () => {
  const t = models.helmet, row = n => new Array(n).fill(0.01), good = { w: row(384), b: 0, head_w: row(384), head_b: 0 };
  const call = (weights, v = 0.5) => new HelmetCheck(async (x, [n]) => [{ data: new Float32Array(n * 82 * 384).fill(v), dims: [n, 82, 384] }], weights)
    .call(image(t.img), t.riders.map(b => new Box(...b)));
  assert.equal((await call(good)).filter(Boolean).length, 4);
  for (const wrong of [{ w: row(383) }, { w: row(768) }, { head_w: row(383) }, { head_w: row(768) }, { b: undefined }, { head_b: undefined }, { b: null, w: [null] }])
    await assert.rejects(call({ ...good, ...wrong }), /gave no number/, Object.keys(wrong).join());
  await assert.rejects(call(good, NaN), /gave no number/);
  await assert.rejects(call({ w: row(768), b: 0 }));        // the weights from before stage 4
});

test("plate finder: the best plate is put back into the big picture", async () => {
  const t = models.finder;
  let given;
  const finder = new PlateFinder(async x => { given = x; return [{ data: Float32Array.from(t.rows.flat()), dims: [3, 7] }]; });
  const got = await finder.call(image(t.img));
  assert.deepEqual(got.slice(0, 4), t.out.slice(0, 4));
  near([got[4]], [t.out[4]], 1e-6);
  near(few(given), numbers(t.given), 1e-6, "the model's input");
  assert.equal(await new PlateFinder(async () => [{ data: new Float32Array(0), dims: [0, 7] }]).call(image(t.img)), null);
});
