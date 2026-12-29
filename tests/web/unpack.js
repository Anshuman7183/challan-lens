/* Reads the expected results that make_expected.py wrote, and compares numbers with a small allowed difference. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { picture } from "../../web/image.js";

export const expected = name => JSON.parse(readFileSync(new URL(`expected/${name}.json`, import.meta.url), "utf8"));

export function numbers({ type, zip }) {
  const raw = inflateSync(Buffer.from(zip, "base64"));
  return type === "uint8" ? new Uint8Array(raw) : new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
}

export const image = p => picture(p.shape[1], p.shape[0], p.shape[2] ?? 1, numbers(p));

/* The largest difference may be `most`. */
export function near(got, want, most, what = "") {
  assert.equal(got.length, want.length, `${what} has another length`);
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const d = Math.abs(got[i] - want[i]);
    assert.ok(!Number.isNaN(d), `${what} is not a number at ${i}`);
    if (d > worst) worst = d;
  }
  assert.ok(worst <= most, `${what} differs by ${worst}, allowed is ${most}`);
}

export function same_picture(got, want, most, what) {
  assert.deepEqual([got.h, got.w], want.shape.slice(0, 2), `${what} has another size`);
  near(got.data, numbers(want), most, what);
}

/* The same sample as few() in make_expected.py. */
export const few = (a, n = 400) => a.filter((_, i) => i % (Math.max(1, Math.floor(a.length / n)) | 1) === 0);
