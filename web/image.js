/* Pictures, and the few OpenCV functions that the Python app uses.

A picture is {w, h, c, data}: c numbers per pixel, blue first as in OpenCV, row after row.
The browser's canvas can resize pictures too, but it gives other pixels than OpenCV, and then the
models give other answers. So every function here follows OpenCV's own formula. */

export const picture = (w, h, c = 3, data = new Uint8Array(w * h * c)) => ({ w, h, c, data });

/* Rounds to the nearest whole number, and halves to the even one, like Python and OpenCV do. */
export function rint(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const byte = v => (v < 0 ? 0 : v > 255 ? 255 : v);
const clamp = (v, low, high) => Math.max(low, Math.min(high, v));

/* The browser gives red, green, blue, transparency. OpenCV has blue, green, red. */
export function from_rgba(rgba, w, h) {
  const out = picture(w, h);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    out.data[j] = rgba[i + 2]; out.data[j + 1] = rgba[i + 1]; out.data[j + 2] = rgba[i];
  }
  return out;
}

export function to_rgba(img) {
  const out = new Uint8ClampedArray(img.w * img.h * 4);
  for (let i = 0, j = 0; i < out.length; i += 4, j += 3) {
    out[i] = img.data[j + 2]; out[i + 1] = img.data[j + 1]; out[i + 2] = img.data[j]; out[i + 3] = 255;
  }
  return out;
}

/* A part of a picture. Like slicing in numpy, it stops at the edge. */
export function cut(img, x1, y1, x2, y2) {
  x1 = clamp(x1, 0, img.w - 1); y1 = clamp(y1, 0, img.h - 1);
  x2 = clamp(x2, x1 + 1, img.w); y2 = clamp(y2, y1 + 1, img.h);
  const out = picture(x2 - x1, y2 - y1, img.c, new img.data.constructor((x2 - x1) * (y2 - y1) * img.c));
  for (let y = y1; y < y2; y++) {
    out.data.set(img.data.subarray((y * img.w + x1) * img.c, (y * img.w + x2) * img.c), (y - y1) * out.w * img.c);
  }
  return out;
}

export function side_to_side(a, b) {
  const out = picture(a.w + b.w, a.h, a.c);
  for (let y = 0; y < a.h; y++) {
    out.data.set(a.data.subarray(y * a.w * a.c, (y + 1) * a.w * a.c), y * out.w * a.c);
    out.data.set(b.data.subarray(y * b.w * a.c, (y + 1) * b.w * a.c), (y * out.w + a.w) * a.c);
  }
  return out;
}


/* cv2.resize. how: "linear", "area" or "cubic". */
export function resize(img, w, h, how = "linear") {
  if (img.w === w && img.h === h) return cut(img, 0, 0, w, h);
  if (how === "cubic") return resize_cubic(img, w, h);
  if (how === "area" && img.w >= w && img.h >= h) return resize_area(img, w, h);
  return resize_linear(img, w, h, how === "area");
}

/* For each new pixel: which old pixel lies before it, and how far it is on the way to the next one. */
function places(old, now, area) {
  const back = now / old, scale = 1 / back;
  return Array.from({ length: now }, (_, i) => {
    let s, f;
    if (area) {                                       // OpenCV's "area" way of making a picture bigger
      s = Math.floor(i * scale);
      f = Math.fround(i + 1 - (s + 1) * back);
      f = f <= 0 ? 0 : f - Math.floor(f);
    } else {
      f = Math.fround((i + 0.5) * scale - 0.5);
      s = Math.floor(f);
      f = Math.fround(f - s);
    }
    return [s, f];
  });
}

/* Mixes the four nearest pixels, with whole numbers in the same steps as OpenCV. */
function resize_linear(img, w, h, area) {
  const { data, c } = img, out = picture(w, h, c), row = img.w * c;
  const xs = places(img.w, w, area).map(([s, f]) => {
    if (s < 0) { s = 0; f = 0; }
    if (s >= img.w - 1) { s = img.w - 1; f = 0; }
    return [s * c, Math.min(s + 1, img.w - 1) * c, rint((1 - f) * 2048), rint(f * 2048)];
  });
  places(img.h, h, area).forEach(([s, f], y) => {
    const y0 = clamp(s, 0, img.h - 1) * row, y1 = clamp(s + 1, 0, img.h - 1) * row;
    const b0 = rint((1 - f) * 2048), b1 = rint(f * 2048);
    let o = y * w * c;
    for (const [x0, x1, a0, a1] of xs) {
      for (let k = 0; k < c; k++) {
        const top = data[y0 + x0 + k] * a0 + data[y0 + x1 + k] * a1;
        const low = data[y1 + x0 + k] * a0 + data[y1 + x1 + k] * a1;
        out.data[o++] = byte((((b0 * (top >> 4)) >> 16) + ((b1 * (low >> 4)) >> 16) + 2) >> 2);
      }
    }
  });
  return out;
}

/* For each new pixel: all old pixels under it, and how much of each. */
function shares(old, now) {
  const scale = 1 / (now / old);
  return Array.from({ length: now }, (_, i) => {
    const from = i * scale, to = from + scale, width = Math.min(scale, old - from), out = [];
    const last = Math.min(Math.floor(to), old - 1), first = Math.min(Math.ceil(from), last);
    if (first - from > 1e-3) out.push([first - 1, (first - from) / width]);
    for (let s = first; s < last; s++) out.push([s, 1 / width]);
    if (to - last > 1e-3) out.push([last, Math.min(to - last, 1, width) / width]);
    return out;
  });
}

/* Makes a picture smaller: every new pixel is the average of the old pixels under it. */
function resize_area(img, w, h) {
  const { data, c } = img, out = picture(w, h, c), xs = shares(img.w, w), sum = new Float64Array(w * c);
  const half = img.w === 2 * w && img.h === 2 * h;    // OpenCV rounds halves up in this one case
  shares(img.h, h).forEach((ys, y) => {
    sum.fill(0);
    for (const [sy, b] of ys) {
      let o = 0;
      for (const part of xs) {
        for (let k = 0; k < c; k++) {
          let v = 0;
          for (const [sx, a] of part) v += a * data[(sy * img.w + sx) * c + k];
          sum[o++] += b * v;
        }
      }
    }
    for (let i = 0; i < sum.length; i++) {
      const v = Math.fround(sum[i]);
      out.data[y * w * c + i] = byte(half ? Math.floor(v + 0.5) : rint(v));
    }
  });
  return out;
}

function cubic_weights(x) {
  const A = -0.75;
  const a = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
  const b = ((A + 2) * x - (A + 3)) * x * x + 1;
  const d = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
  return [a, b, d, 1 - a - b - d].map(v => rint(v * 2048));
}

/* Only for the plate picture that a person looks at. */
function resize_cubic(img, w, h) {
  const { data, c } = img, out = picture(w, h, c);
  const four = (old, now) => places(old, now, false).map(([s, f]) =>
    cubic_weights(f).map((a, i) => [clamp(s - 1 + i, 0, old - 1), a]));
  const xs = four(img.w, w);
  four(img.h, h).forEach((ys, y) => xs.forEach((part, x) => {
    for (let k = 0; k < c; k++) {
      let v = 0;
      for (const [sy, b] of ys) for (const [sx, a] of part) v += b * a * data[(sy * img.w + sx) * c + k];
      out.data[(y * w + x) * c + k] = byte(Math.floor(v / 4194304 + 0.5));
    }
  }));
  return out;
}


/* cv2.cvtColor(img, COLOR_BGR2GRAY) */
export function gray(img) {
  const out = picture(img.w, img.h, 1);
  for (let i = 0, j = 0; i < out.data.length; i++, j += 3) {
    out.data[i] = (img.data[j] * 3735 + img.data[j + 1] * 19235 + img.data[j + 2] * 9798 + 16384) >> 15;
  }
  return out;
}

/* Outside the picture OpenCV looks at the mirrored pixels: -1 is 1, and n is n - 2. */
const mirror = (i, n) => (n === 1 ? 0 : i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);

/* cv2.GaussianBlur(img, (3, 3), 0) */
export function blur(img) {
  const { w, h, data } = img, out = picture(w, h, 1);
  const line = (y, x) => data[y * w + mirror(x - 1, w)] + 2 * data[y * w + x] + data[y * w + mirror(x + 1, w)];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      out.data[y * w + x] = (line(mirror(y - 1, h), x) + 2 * line(y, x) + line(mirror(y + 1, h), x) + 8) >> 4;
    }
  }
  return out;
}

/* cv2.Sobel(img, CV_32F, 1, 0): how much the picture changes from left to right. */
export function sobel(img) {
  const { w, h, data } = img, out = picture(w, h, 1, new Float32Array(w * h));
  const step = (y, x) => data[y * w + mirror(x + 1, w)] - data[y * w + mirror(x - 1, w)];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      out.data[y * w + x] = step(mirror(y - 1, h), x) + 2 * step(y, x) + step(mirror(y + 1, h), x);
    }
  }
  return out;
}

/* cv2.warpAffine for the only case the plate reader needs: each column moves down by k * x + pad.
Outside the picture is black, or with `replicate` the nearest pixel of the picture.
Math.fround keeps 32-bit numbers, as OpenCV does. Without it, some pixels are rounded the other way. */
export function shear(img, k, pad, h, replicate = false) {
  const { w, c, data } = img, out = picture(w, h, c, new data.constructor(w * h * c));
  const whole = data instanceof Uint8Array;
  const at = (y, x, i) => (replicate ? data[(clamp(y, 0, img.h - 1) * w + x) * c + i]
    : y >= 0 && y < img.h ? data[(y * w + x) * c + i] : 0);
  k = Math.fround(k);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const from = Math.fround(y - pad - k * x), s = Math.floor(from), f = Math.fround(from - s);
      for (let i = 0; i < c; i++) {
        const a = at(s, x, i), v = Math.fround(a + (at(s + 1, x, i) - a) * f);
        out.data[(y * w + x) * c + i] = whole ? byte(rint(v)) : v;
      }
    }
  }
  return out;
}


/* np.percentile */
export function percentile(values, q) {
  const v = Float64Array.from(values).sort(), at = (q / 100) * (v.length - 1), i = Math.floor(at);
  return v[i] + (v[Math.min(i + 1, v.length - 1)] - v[i]) * (at - i);
}

/* np.convolve(values, np.ones(n) / n, "same") */
export function smooth(values, n) {
  const half = (n - 1) / 2;
  return Float64Array.from(values, (_, i) => {
    let sum = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(values.length - 1, i + half); j++) sum += values[j] / n;
    return sum;
  });
}

/* The place of the first highest number, like np.argmax. */
export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}
