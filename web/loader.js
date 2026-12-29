/* Downloads the big files once and keeps them in the browser, so that the next visit needs no download. */

export class Problem extends Error {
  constructor(code, detail = "") { super(detail || code); this.code = code; }
}

const CACHE = "challan-lens-files";

const hex = buffer => [...new Uint8Array(buffer)].map(b => b.toString(16).padStart(2, "0")).join("");
export const fingerprint = async bytes => hex(await crypto.subtle.digest("SHA-256", bytes));

const unpack = bytes =>
  new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer().then(b => new Uint8Array(b));

/* Private windows may refuse to keep anything. Then the files are simply downloaded each time. */
async function open_cache() {
  try { return await caches.open(CACHE); } catch { return null; }
}

/* Reads a download piece by piece, so that the page can show how far it is. */
async function download(url, size, heard) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`error ${answer.status}`);
  const bytes = new Uint8Array(size), reader = answer.body.getReader();
  let got = 0;
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    if (got + part.value.length > size) throw new Error("longer than expected");
    bytes.set(part.value, got);
    got += part.value.length;
    heard(got);
  }
  if (got < size) throw new Error("the download stopped early");
  return bytes;
}

/* One file: from the browser's cache if it is there and undamaged, else from the site, with up to 3 tries. */
async function get({ url, size, sha256 }, cache, heard) {
  const address = new URL(`${url}?v=${sha256.slice(0, 16)}`, import.meta.url).href;
  const kept = await cache?.match(address).catch(() => null);
  if (kept) {
    const bytes = new Uint8Array(await kept.arrayBuffer());
    if (await fingerprint(bytes) === sha256) return bytes;
  }
  for (let n = 1; ; n++) {
    try {
      const bytes = await download(address, size, heard);
      if (await fingerprint(bytes) !== sha256) throw new Error("not the expected file");
      await cache?.put(address, new Response(bytes)).catch(() => {});      // a full disk must not stop the check
      return bytes;
    } catch (e) {
      heard(0);
      if (n === 3) throw new Problem("offline", `${url}: ${e.message}`);
      await new Promise(done => setTimeout(done, 700 * n));
    }
  }
}

/* files is the content of files.json. on_progress gets {got, all} in bytes, only when something is downloaded. */
export async function load_files(files, on_progress) {
  const cache = await open_cache(), got = {}, all = {};
  const heard = name => n => {
    got[name] = n; all[name] = files[name].size;
    const sum = o => Object.values(o).reduce((a, b) => a + b, 0);
    on_progress({ got: sum(got), all: sum(all) });
  };
  const names = Object.keys(files);
  const loaded = await Promise.all(names.map(async name => unpack(await get(files[name], cache, heard(name)))));
  const wanted = names.map(name => files[name].sha256.slice(0, 16));
  for (const old of (await cache?.keys().catch(() => [])) ?? []) {          // files of an earlier version
    if (!wanted.some(v => old.url.endsWith(v))) await cache.delete(old).catch(() => {});
  }
  return Object.fromEntries(names.map((name, i) => [name, loaded[i]]));
}
