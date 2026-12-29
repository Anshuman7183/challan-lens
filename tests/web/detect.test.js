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

/* 768 32-bit numbers are added up in another order, so the chance may differ by 0.00001. */
test("helmets: the same heads are judged, with the same numbers", async () => {
  const t = models.helmet;
  let given;
  const run = async (x, dims) => {
    given = x;
    assert.deepEqual(dims, [2, 3, 126, 126]);               // one head is too small and one is cut off by the edge
    return [{ data: Float32Array.from({ length: 2 * 82 * 384 }, (_, i) => Math.sin(i * 0.37)), dims: [2, 82, 384] }];
  };
  const w = Float32Array.from({ length: 768 }, (_, i) => Math.sin(i * 0.11));
  const got = await new HelmetCheck(run, { w, b: -0.4 }).call(image(t.img), t.riders.map(b => new Box(...b)));
  assert.deepEqual(got.map(v => v === null), t.out.map(v => v === null));
  near(got.map(Number), t.out.map(Number), 1e-5, "chance of no helmet");
  near(few(given), numbers(t.given), 1e-6, "the model's input");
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
