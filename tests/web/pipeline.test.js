import assert from "node:assert/strict";
import { test } from "node:test";
import { Analyser, Box } from "../../web/detect.js";
import { message, photo } from "../../web/pipeline.js";
import { expected } from "./unpack.js";

test("the photo rules raise the same alerts as in Python, and look for the same number of plates", async () => {
  for (const t of expected("photos")) {
    let asked = 0;
    const vs = t.vehicles.map(v => ({ box: new Box(0, 0, 9, 9, v.label, 0.9), read: v.plate,
      riders: v.riders.map(([score, no_helmet]) => ({ box: new Box(0, 0, 5, 9, "person", score), no_helmet })) }));
    const a = { vehicles: async () => vs, plate: async (_, box) => {
      asked++;
      const r = vs.find(v => v.box === box).read;
      return r && [{ text: r[0], confidence: r[1], valid: r[2], raw: r[3] }, null];
    } };
    const { alerts } = await photo(a, null);
    assert.deepEqual(alerts.map(x => [x.rule, x.chance, x.plate, x.plate_conf]), t.alerts);
    assert.equal(asked, t["plates looked for"]);
  }
});

test("the plate is not even looked for when no rule is broken", async () => {
  const steps = [], fail = () => assert.fail("no plate may be looked for");
  const a = new Analyser({ road: { call: async () => [new Box(0, 0, 90, 90, "motorcycle", 0.9), new Box(5, -60, 80, 70, "person", 0.9)] },
    helmet: { call: async () => [[0.1, [30, -60, 60, -30]]] }, finder: { call: fail }, reader: { read: fail } }, s => steps.push(s));
  const { vehicles, alerts } = await photo(a, { w: 100, h: 100 });
  assert.deepEqual([vehicles[0].riders[0].no_helmet, vehicles[0].riders[0].head], [0.1, [30, -60, 60, -30]]);
  assert.deepEqual([alerts.length, steps], [0, ["vehicles", "riders", "helmets"]]);
});

test("the message has the rule and the plate", () => {
  assert.match(message("no_helmet", "TN00CL1234"), /Riding without a helmet\nPlate: TN 00 CL 1234\n/);
});
