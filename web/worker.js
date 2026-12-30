/* Runs the models outside the page, so that the page never freezes. app.js starts it at the first click. */
import * as ort from "./engine/ort.wasm.bundle.min.mjs";
import { Analyser, head_box } from "./detect.js";
import { to_rgba } from "./image.js";
import { load_files } from "./loader.js";
import { open_picture } from "./open.js";
import { bigger, photo } from "./pipeline.js";

const tell = (kind, more = {}, move = []) => postMessage({ kind, ...more }, move);
let analyser = null, watch = null;

async function start(files) {
  const { engine, helmet_parts, ...models } = await load_files(files, p => tell("progress", p));
  tell("step", { step: "models" });
  ort.env.wasm.numThreads = 1;                            // GitHub Pages can't send what several threads need
  ort.env.wasm.wasmBinary = engine;
  const run = {};
  for (const [name, bytes] of Object.entries(models)) {
    const s = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], logSeverityLevel: 3 });
    run[name] = async (numbers, dims) => {
      const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", numbers, dims) });
      return s.outputNames.map(n => out[n]);
    };
  }
  return Analyser.from(run, JSON.parse(new TextDecoder().decode(helmet_parts)), name => watch.step(name));
}

/* Tells the page which step starts, and measures how long each one takes, in seconds. */
function stopwatch() {
  const times = {};
  let last = null, since = 0;
  const stop = () => { if (last) times[last] = (times[last] ?? 0) + (performance.now() - since) / 1000; last = null; };
  return { times, stop, step(name) { stop(); last = name; since = performance.now(); tell("step", { step: name }); } };
}

/* The usual place of the head, made bigger if the helmet check saw the head somewhere else. The page blurs this. */
const around = (a, b) => b ? [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])] : a;

/* Only plain data, so that it can be saved as JSON and compared with the Python app. */
function plain({ vehicles, alerts }, img) {
  const box = b => ({ label: b.label, score: b.score, box: b.xyxy() });
  const seen = new Map(vehicles.flatMap(v => v.riders).filter(r => r.head).map(r => [r.box, r.head]));
  return {
    picture: { w: img.w, h: img.h },
    vehicles: vehicles.map(v => ({ ...box(v.box), riders: v.riders.map(r => ({ ...box(r.box), head: r.head ?? head_box(r.box), no_helmet: r.no_helmet })) })),
    people: analyser.boxes.filter(b => b.label === "person").map(b => ({ ...box(b), head: around(head_box(b), seen.get(b)) })),
    alerts: alerts.map(({ pic, ...a }) => a),
    times: watch.times,
  };
}

async function analyse(id, blob, files) {
  watch = stopwatch();
  watch.step("open");
  const img = await open_picture(blob);                   // a wrong file must not start a big download
  watch.stop();
  analyser ??= await start(files);
  const found = await photo(analyser, img);
  // The browser can have detect.js from another version. A chance that is not a number must never look like a helmet.
  if (found.vehicles.some(v => v.riders.some(r => r.no_helmet !== null && !Number.isFinite(r.no_helmet))))
    throw new Error("The helmet check gave no number. The files of the page do not fit together.");
  watch.stop();
  const plates = found.alerts.map(a => a.pic && bigger(a.pic)).map(p => p && { w: p.w, h: p.h, rgba: to_rgba(p) });
  tell("result", { id, result: plain(found, img), plates }, plates.filter(Boolean).map(p => p.rgba.buffer));
}

onmessage = ({ data: { id, blob, files } }) =>
  analyse(id, blob, files).catch(e => tell("problem", { id, code: e.code ?? "other", detail: String(e.message ?? e) }));
tell("ready");
