/* Opens the visitor's picture and gives its pixels, as cv2.imread does in the Python app. */
import { picture } from "./image.js";
import { Problem } from "./loader.js";

export const MAX_MEGAPIXELS = 50, MAX_MB = 50;

/* Width and height from the first bytes of a JPEG, PNG or WEBP file, without opening the picture.
A very large picture could use up the memory of a phone before we could say no. */
export function picture_size(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const text = (at, n) => String.fromCharCode(...bytes.subarray(at, at + n));
  if (bytes.length < 30) return null;
  if (text(1, 3) === "PNG") return [v.getUint32(16), v.getUint32(20)];
  if (text(0, 4) === "RIFF" && text(8, 4) === "WEBP") {
    if (text(12, 4) === "VP8X") return [24, 27].map(at => 1 + (v.getUint16(at, true) | (bytes[at + 2] << 16)));
    if (text(12, 4) === "VP8L") { const b = v.getUint32(21, true); return [1 + (b & 0x3fff), 1 + ((b >> 14) & 0x3fff)]; }
    if (text(12, 4) === "VP8 ") return [v.getUint16(26, true) & 0x3fff, v.getUint16(28, true) & 0x3fff];
  }
  if (v.getUint16(0) !== 0xffd8) return null;
  for (let at = 2; at + 9 < bytes.length;) {              // a JPEG is a list of parts. One of them has the size.
    if (bytes[at] !== 0xff) return null;
    const kind = bytes[at + 1];
    if (kind === 0xff) { at++; continue; }
    if (kind >= 0xc0 && kind <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(kind)) return [v.getUint16(at + 7), v.getUint16(at + 5)];
    at += 2 + v.getUint16(at + 2);
  }
  return null;
}

function check_size([w, h]) {
  if (w * h > MAX_MEGAPIXELS * 1e6) throw new Problem("large", `${Math.round((w * h) / 1e6)} megapixels`);
}

export async function open_picture(blob) {
  if (blob.size > MAX_MB * 1e6) throw new Problem("large", `${Math.round(blob.size / 1e6)} MB`);
  const size = picture_size(new Uint8Array(await blob.slice(0, 1 << 20).arrayBuffer()));
  if (size) check_size(size);
  let bitmap;
  try {
    // The browser turns a phone photo the right way up by itself. Colours are taken as they are in the file.
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  } catch {
    throw new Problem("not a picture");
  }
  const { width: w, height: h } = bitmap;
  check_size([w, h]);
  // Some phones have a limit for the size of a canvas, so the pixels are read in strips.
  const strip = Math.min(h, 1024), out = picture(w, h);
  const canvas = new OffscreenCanvas(w, strip).getContext("2d", { willReadFrequently: true });
  for (let y = 0, j = 0; y < h; y += strip) {
    const rows = Math.min(strip, h - y);
    canvas.clearRect(0, 0, w, strip);
    canvas.drawImage(bitmap, 0, y, w, rows, 0, 0, w, rows);
    const { data } = canvas.getImageData(0, 0, w, rows);
    for (let i = 0; i < data.length; i += 4, j += 3) {    // red, green, blue becomes blue, green, red
      out.data[j] = data[i + 2]; out.data[j + 1] = data[i + 1]; out.data[j + 2] = data[i];
    }
  }
  bitmap.close();
  return out;
}
