import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { picture_size } from "../../web/open.js";

const bytes = (...parts) => Uint8Array.from([...parts.flatMap(p => (typeof p === "string" ? [...p].map(c => c.charCodeAt(0)) : p)), ...Array(30).fill(0)]);

test("the size is read from the first bytes, before a picture is opened", () => {
  const sample = n => new Uint8Array(readFileSync(new URL(`../../web/samples/${n}.jpg`, import.meta.url)));
  assert.deepEqual(["no-helmet", "weak-camera", "helmets-on"].map(n => picture_size(sample(n))), [[1024, 768], [480, 360], [624, 874]]);
  assert.deepEqual(picture_size(bytes([0x89], "PNG", [13, 10, 26, 10, 0, 0, 0, 13], "IHDR", [0, 0, 0x30, 0, 0, 0, 0x20, 1])), [12288, 8193]);
  assert.deepEqual(picture_size(bytes("RIFF", [0, 0, 0, 0], "WEBPVP8X", [10, 0, 0, 0, 0, 0, 0, 0, 0xff, 0x0f, 0, 0xb7, 0x0b, 0])), [4096, 3000]);
  assert.deepEqual(picture_size(bytes("RIFF", [0, 0, 0, 0], "WEBPVP8 ", [0, 0, 0, 0, 0, 0, 0, 0x9d, 1, 0x2a, 0x80, 2, 0xe0, 1])), [640, 480]);
  assert.deepEqual(picture_size(bytes("RIFF", [0, 0, 0, 0], "WEBPVP8L", [0, 0, 0, 0, 0x2f, 0x7f, 0xc2, 0x77, 0])), [640, 480]);
});

test("other files and broken files give no size, and no error", () => {
  assert.equal(picture_size(bytes("This is only a text, not a picture at all.")), null);
  assert.equal(picture_size(bytes([0xff, 0xd8, 0xff, 0xe0, 0xff, 0xff])), null);
  assert.equal(picture_size(new Uint8Array(3)), null);
});
