import assert from "node:assert/strict";
import { test } from "node:test";
import * as im from "../../web/image.js";
import { letterbox } from "../../web/detect.js";
import { expected, image, near, same_picture } from "./unpack.js";

const all = expected("pictures");

/* Linear and area use the same whole-number steps as OpenCV, so nothing may differ. Cubic is only for the picture
people look at. OpenCV calculates it with 32-bit numbers, so a value may be rounded the other way, by 1 of 255. */
test("resizing gives the same pixels as cv2.resize", () => {
  for (const t of all.resize) {
    const got = im.resize(image(t.img), t.w, t.h, t.how);
    same_picture(got, t.out, t.how === "cubic" ? 1 : 0, `${t.how} ${t.img.shape} to ${t.out.shape}`);
  }
});

test("grey, blur and Sobel are the same as in OpenCV", () => {
  for (const t of all.filters) {
    same_picture(im.gray(image(t.img)), t.gray, 0, "grey");
    same_picture(im.blur(image(t.gray)), t.blur, 0, "blur");
    same_picture(im.sobel(image(t.blur)), t.sobel, 0, "Sobel");
  }
});

/* Pixels must be the same. Numbers up to 200 may differ by 0.001, because OpenCV rounds once less on the way. */
test("the warp is the same as cv2.warpAffine", () => {
  for (const t of all.shear) {
    const got = im.shear(image(t.img), t.k, t.pad, t.h, t.replicate);
    same_picture(got, t.out, t.out.type === "uint8" ? 0 : 0.001, `warp ${t.k}`);
  }
});

test("the picture for the plate finder is prepared as in open_image_models", () => {
  for (const t of all.letterbox) {
    const [got, r, dw, dh] = letterbox(image(t.img), t.size);
    assert.deepEqual([r, dw, dh], [t.ratio, t.dw, t.dh]);
    same_picture(got, t.out, 0, `letterbox ${t.img.shape}`);
  }
});

test("rounding goes to the even number, like in Python", () => {
  assert.deepEqual([0.5, 1.5, 2.5, 2.4, 2.6, -0.5, -1.5].map(im.rint).map(v => v + 0), [0, 2, 2, 2, 3, 0, -2]);
});

test("red and blue change places on the way in and out", () => {
  const img = im.from_rgba(Uint8ClampedArray.from([1, 2, 3, 255, 4, 5, 6, 255]), 2, 1);
  assert.deepEqual([...img.data], [3, 2, 1, 6, 5, 4]);
  assert.deepEqual([...im.to_rgba(img)], [1, 2, 3, 255, 4, 5, 6, 255]);
});

test("percentile, average and highest place work like numpy", () => {
  near([im.percentile([4, 1, 3, 2], 90), im.percentile([7], 50)], [3.7, 7], 1e-12);
  near(im.smooth([5, 0, 0, 10, 0], 5), [1, 3, 3, 2, 2], 1e-12);
  assert.equal(im.argmax([1, 3, 3, 2]), 1);
});
