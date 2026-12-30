/* The page: takes a photo, gives it to worker.js, and shows the answer. */
import { is_valid_plate, pretty } from "./plate_ocr.js";
import { RULES, message } from "./pipeline.js";
import { MAX_MB, MAX_MEGAPIXELS } from "./open.js";

const $ = s => document.querySelector(s);
const el = (tag, props = {}, ...inside) => { const e = Object.assign(document.createElement(tag), props); e.append(...inside); return e; };
const percent = p => `${Math.min(99, Math.round(p * 100))}%`;          // never "100% sure"
const mb = n => (n / 1e6).toFixed(1);

const STEPS = {
  open: "Opening the photo", models: "Starting the models", vehicles: "Finding vehicles and people", riders: "Seeing who sits on which bike",
  helmets: "Looking for a helmet on each head", "find plate": "Finding the number plate", "read plate": "Reading the number plate",
};
const ROAD = ["vehicles", "riders", "helmets", "find plate"];      // shown as a list while the check runs
const PROBLEMS = {
  "not a picture": ["This is not a picture that your browser can open", "Choose a JPG, PNG or WEBP photo. Photos from an iPhone in the HEIC format only open in Safari."],
  large: ["This picture is too large", `Choose one with up to ${MAX_MEGAPIXELS} megapixels and ${MAX_MB} MB.`],
  offline: ["The download did not work", "Check your internet connection and try again."],
  old: ["This browser is too old for the demo", "Please update it, or use a current Chrome, Edge, Firefox or Safari."],
  other: ["Something went wrong", "Reload the page and try again. On a phone, closing other tabs can help, because the check needs some memory."],
};


/* ---- The worker ---- */

let worker = null, files = null;
const waiting = new Map();      // number of a check: { done, failed, heard }

const problem = (code, detail) => Object.assign(new Error(detail || code), { code });

function stop_worker(error) {
  worker?.then(w => w.terminate(), () => {});
  worker = null;
  for (const w of waiting.values()) w.failed(error);
  waiting.clear();
}

/* A worker does not get the page's content security policy by itself. One that starts from a blob does,
so it can't talk to other sites either. */
function start_worker() {
  return worker ??= new Promise((ready, failed) => {
    const file = JSON.stringify(new URL("worker.js", import.meta.url).href);
    const code = `import(${file}).catch(e => postMessage({ kind: "broken", detail: String(e) }))`;
    const address = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
    const w = new Worker(address, { type: "module" });
    const broken = (code, detail) => { const error = problem(code, detail); failed(error); stop_worker(error); };
    w.onmessage = ({ data }) => {
      if (data.kind === "ready") { URL.revokeObjectURL(address); return ready(w); }
      if (data.kind === "broken") return broken("offline", data.detail);
      if (data.kind === "result") { waiting.get(data.id)?.done(data); waiting.delete(data.id); return; }
      if (data.kind === "problem") { waiting.get(data.id)?.failed(problem(data.code, data.detail)); waiting.delete(data.id); return; }
      for (const one of waiting.values()) one.heard(data);        // progress and steps
    };
    w.onerror = e => broken("other", e.message);
  });
}

let queue = Promise.resolve(), number = 0;

/* Checks one picture after the other. Gives {result, plates}. */
function check(blob, heard = () => {}) {
  const job = queue.then(async () => {
    if (!globalThis.OffscreenCanvas || !globalThis.DecompressionStream || !globalThis.WebAssembly) throw problem("old");
    if (!(blob instanceof Blob)) throw problem("not a picture");
    files ??= await fetch("files.json").then(r => (r.ok ? r.json() : Promise.reject())).catch(() => { throw problem("offline"); });
    const w = await start_worker(), id = ++number;
    return new Promise((done, failed) => { waiting.set(id, { done, failed, heard }); w.postMessage({ id, blob, files }); });
  });
  queue = job.catch(() => {});
  return job;
}

/* For comparing this page with the Python app: gives everything that was found as plain data. */
window.challanLens = { analyse: async blob => (await check(blob)).result };


/* ---- The photo ---- */

let shown = null;      // { bitmap, result, own }

function draw_photo(clear) {
  const { bitmap, result } = shown, canvas = $("#canvas"), k = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
  canvas.width = Math.round(bitmap.width * k); canvas.height = Math.round(bitmap.height * k);
  const to = canvas.getContext("2d");
  to.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  if (clear) return;
  const blur = (x, y, w, h, parts) => {                    // squeeze it into very few pixels and stretch it again
    const small = document.createElement("canvas");
    small.width = Math.max(1, Math.round(parts * Math.min(1, w / h))); small.height = Math.max(1, Math.round(parts * Math.min(1, h / w)));
    small.getContext("2d").drawImage(canvas, x, y, w, h, 0, 0, small.width, small.height);
    to.drawImage(small, 0, 0, small.width, small.height, x, y, w, h);
  };
  if (!result) return blur(0, 0, canvas.width, canvas.height, 14);
  for (const { head: [x1, y1, x2, y2] } of result.people) {
    const more = 0.12 * (x2 - x1), x = Math.max(0, x1 - more), y = Math.max(0, y1 - more);
    const w = Math.min(bitmap.width, x2 + more) - x, h = Math.min(bitmap.height, y2 + more) - y;
    if (w > 0 && h > 0) blur(x * k, y * k, Math.max(1, w * k), Math.max(1, h * k), 5);
  }
}

function mark([x1, y1, x2, y2], kind, text) {
  const { w, h } = shown.result.picture, cut = (v, most) => Math.max(0, Math.min(most, v));
  x1 = cut(x1, w); x2 = cut(x2, w); y1 = cut(y1, h); y2 = cut(y2, h);
  const m = el("div", { className: `mark ${kind}${y1 < 0.05 * h ? " low" : ""}${x1 > 0.6 * w ? " right" : ""}` });
  Object.assign(m.style, { left: `${(100 * x1) / w}%`, top: `${(100 * y1) / h}%`, width: `${(100 * (x2 - x1)) / w}%`, height: `${(100 * (y2 - y1)) / h}%` });
  if (text) m.append(el("b", { textContent: text }));
  $("#marks").append(m);
}

/* Red: a rule was broken. Green: looks fine. Yellow: a head that can't be judged. */
function draw_marks({ vehicles, alerts }) {
  $("#marks").replaceChildren();
  const said = [];
  vehicles.forEach((v, i) => {
    if (v.label !== "motorcycle") return;
    const rules = alerts.filter(a => a.vehicle === i).map(a => a.rule), many = rules.includes("triple_riding");
    mark(v.box, rules.length ? "bad" : "fine", "");
    said.push(rules.length ? "a two-wheeler with a broken rule" : "a two-wheeler with no broken rule");
    for (const r of v.riders) {
      const bare = rules.includes("no_helmet") && r.no_helmet >= 0.6;
      if (many || bare) mark(r.head, "bad", bare ? "No helmet" : "Rider");
      else if (r.no_helmet === null) mark(r.head, "unsure", "Can't judge");
      else mark(r.head, r.no_helmet < 0.5 ? "fine" : "unsure", r.no_helmet < 0.5 ? "Helmet" : "Not sure");
    }
  });
  $("#canvas").setAttribute("aria-label", said.length ? `The checked photo. Marked in it: ${said.join(", ")}.` : "The checked photo. Nothing is marked in it.");
}


/* ---- The answer ---- */

/* One line under the title: what the visitor can do next. An older index.html, still kept by the browser, has no place for it. */
const next = text => { const p = $("#next"); if (p) p.textContent = text; };
const what_next = alerts => !alerts.length ? "Pick another photo below to compare."
  : alerts.length > 1 ? "Your turn: check each alert, then confirm or reject it."
  : alerts[0].plate ? "Your turn: compare the plate with the picture, then confirm or reject."
  : "Your turn: type the plate if you can read it and confirm, or reject.";

/* The steps as a small road. #step says the same in words, also for screen readers. */
function show_road(step) {
  let road = $(".road");
  if (!road) {
    road = el("ol", { className: "road", ariaHidden: "true" }, ...ROAD.map(s => el("li", { textContent: s === "find plate" ? "Reading the plate, only if a rule is broken" : STEPS[s] })));
    $("#working").append(road);
  }
  const at = step === "read plate" ? 3 : ROAD.indexOf(step);
  [...road.children].forEach((li, i) => { li.className = i < at ? "done" : i === at ? "now" : ""; });
}

function alert_card(a, plate_picture) {
  const id = `plate-${a.id}`, card = el("article", { className: "card" });
  const read = a.plate !== "";
  const input = el("input", { id, value: pretty(a.plate), maxLength: 16, autocomplete: "off", spellcheck: false });
  input.setAttribute("aria-describedby", `${id}-hint`);
  const hint = el("p", { id: `${id}-hint`, className: `hint${read && a.plate_conf >= 0.9 ? "" : " warn"}`,
    textContent: read ? `${percent(a.plate_conf)} sure. Compare every character with the picture.` : "Not clear enough. The officer types it." });
  const error = el("p", { className: "error", hidden: true });
  error.setAttribute("role", "alert");
  const decision = el("div");

  const question = () => {
    if (card.isConnected) next("Your turn: confirm or reject.");
    input.readOnly = false;
    decision.replaceChildren(error, el("div", { className: "row" },
      el("button", { type: "button", className: "main", textContent: "Confirm", onclick: confirm }),
      el("button", { type: "button", textContent: "Reject", onclick: () => answer([el("p", {}, el("b", { textContent: "Rejected. " }),
        "Nothing would be sent. The full app also asks for the reason and keeps both in its history.")]) })));
  };
  const answer = inside => {
    input.readOnly = true;
    const open = [...document.querySelectorAll("#cards .card")].filter(c => c !== card && c.querySelector(".row")).length;
    next(open ? `Thank you. ${open} more to check.` : "Thank you. Pick another photo below to compare.");
    const box = el("div", { tabIndex: -1 }, ...inside);
    decision.replaceChildren(box, el("button", { type: "button", textContent: "Change my answer", onclick: () => { question(); decision.querySelector("button").focus(); } }));
    box.focus();
  };
  const confirm = () => {
    const plate = input.value.toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (!is_valid_plate(plate)) {
      error.textContent = "Type a complete Indian number plate before confirming, for example MH 12 AB 1234.";
      error.hidden = false; input.focus();
      return;
    }
    error.hidden = true; input.value = pretty(plate);
    answer([el("p", {}, el("b", { textContent: "Confirmed. " }), "This is the message the police would get. Nothing is sent from this page."),
      el("p", { className: "message", textContent: message(a.rule, plate) })]);
  };

  const head = el("div", { className: "head" }, el("h3", { textContent: RULES[a.rule][0] }),
    el("p", { className: "small", textContent: `${percent(a.chance)} sure. Motor Vehicles Act, section ${RULES[a.rule][1]}` }));
  if (plate_picture) {
    const c = el("canvas", { width: plate_picture.w, height: plate_picture.h });
    c.setAttribute("role", "img"); c.setAttribute("aria-label", "Close-up of the number plate");
    c.getContext("2d").putImageData(new ImageData(plate_picture.rgba, plate_picture.w, plate_picture.h), 0, 0);
    head.append(c);
  } else head.append(el("p", { className: "small", textContent: "No number plate was found on this two-wheeler." }));
  card.append(head, el("label", { htmlFor: id, textContent: "Number plate" }), el("div", { className: "plate" }, el("i", { textContent: "IND", ariaHidden: "true" }), input), hint, decision);
  question();
  return card;
}

/* What to say when there is no alert. The plate is never read in this case, see pipeline.js. */
function no_alert({ vehicles }) {
  const motos = vehicles.filter(v => v.label === "motorcycle"), riders = motos.flatMap(v => v.riders);
  const unread = "The number plate was not read. The app only reads it after a rule was broken.";
  if (!vehicles.length) return ["plain", "No vehicle found", "Try a photo in which a two-wheeler and its rider can be seen clearly."];
  if (!motos.length) return ["plain", "No two-wheeler found", `There is something else on the road, but a photo is only checked for helmets and the number of riders. ${unread}`];
  if (!riders.length) return ["plain", "Nobody is riding", `A two-wheeler was found, but no rider on it. ${unread}`];
  const judged = riders.filter(r => r.no_helmet !== null);
  if (!judged.length) return ["plain", "The heads can't be judged", `They are too small or cut off, and no answer is better than a wrong accusation. ${unread}`];
  if (judged.length < riders.length || judged.some(r => r.no_helmet >= 0.5))
    return ["fine", "No broken rule found", `The app was not sure about every head, so it gives no alert. ${unread}`];
  return ["fine", "All good, no broken rule found", `Every rider that was found seems to wear a helmet. ${unread}`];
}

function show_times({ times }) {
  let sum = 0;
  for (const t of document.querySelectorAll(".time")) {
    const s = times[t.dataset.step];
    t.textContent = s === undefined ? "not needed" : s < 0.01 ? "under 0.01 s" : `${s.toFixed(2)} s`;
    t.classList.toggle("off", s === undefined);
    sum += s ?? 0;
  }
  $("#times").textContent = `Together ${sum.toFixed(1)} seconds for the last photo, on your device and without a server. Then a person confirms or rejects.`;
}

const card = (kind, title, text, ...more) => el("article", { className: `card ${kind}` }, el("h3", { textContent: title }), el("p", { textContent: text }), ...more);

let busy = false;

/* `get` gives the photo as a blob. `own` is true for the visitor's own photo. */
async function run(get, own, button) {
  if (busy) return;
  busy = true;
  document.body.classList.add("busy");
  const intro = $("#intro");
  if (intro) intro.hidden = true;                          // the real check takes the place of the example
  for (const b of document.querySelectorAll(".samples .sample")) b.setAttribute("aria-pressed", b.dataset.photo === button?.dataset.photo);
  $("#check").hidden = false; $("#working").hidden = false; $("#bar").hidden = $("#mb").hidden = $("#faces").hidden = true;
  $("#photo").hidden = true; $("#cards").replaceChildren(); $("#marks").replaceChildren(); $("#caption").textContent = "";
  $("#h-result").textContent = "Checking the photo"; $("#step").textContent = STEPS.open;
  $("#check").classList.remove("nophoto"); $("#photo").classList.add("scan"); next(""); show_road("open");
  $("#check").scrollIntoView({ block: "start", behavior: "instant" });
  shown?.bitmap.close(); shown = null;
  try {
    const blob = await get();
    createImageBitmap(blob).then(bitmap => {
      if (!busy || shown) return bitmap.close();
      shown = { bitmap, own }; $("#photo").hidden = false; draw_photo(!own);
    }).catch(() => {});                                    // the worker says what is wrong with the file
    const { result, plates } = await check(blob, heard);
    shown ??= { bitmap: await createImageBitmap(blob), own };
    shown.result = result;
    $("#photo").hidden = false;
    $("#faces").hidden = !own || !result.people.length; $("#show-faces").checked = false;
    draw_photo(!own); draw_marks(result);
    $("#caption").textContent = own ? "Your photo stayed on your device." + (result.people.length ? " Heads are blurred here, but the check used the clear picture." : "") : "";
    const n = result.alerts.length;
    $("#h-result").textContent = n ? `${n} alert${n > 1 ? "s" : ""} to review` : "No alert";
    $("#cards").replaceChildren(...(n ? result.alerts.map((a, i) => alert_card(a, plates[i])) : [card(...no_alert(result))]));
    next(what_next(result.alerts));
    show_times(result);
  } catch (e) {
    const code = e.code in PROBLEMS ? e.code : "other", [title, text] = PROBLEMS[code];
    if (code === "other") { console.error(e); stop_worker(e); }
    $("#photo").hidden = true; $("#check").classList.add("nophoto");
    $("#h-result").textContent = "The photo was not checked";
    next(["offline", "other"].includes(code) ? "" : "Pick another photo below.");
    const again = () => { busy = false; run(get, own, button); };
    $("#cards").replaceChildren(card("wrong", title, text, ...(["offline", "other"].includes(code) ? [el("button", { type: "button", textContent: "Try again", onclick: again })] : [])));
  }
  $("#working").hidden = true; $("#step").textContent = ""; $("#photo").classList.remove("scan");
  document.body.classList.remove("busy");
  busy = false;
  $("#h-result").focus({ preventScroll: true });
}

function heard({ kind, step, got, all }) {
  const loading = kind === "progress";
  $("#bar").hidden = $("#mb").hidden = !loading;
  if (!loading) { $("#step").textContent = STEPS[step] ?? step; show_road(step); return; }
  if ($("#step").textContent !== "Getting ready") $("#step").textContent = "Getting ready";
  $("#bar").max = all; $("#bar").value = got;
  $("#mb").textContent = `${mb(got)} of ${mb(all)} MB loaded. Only the first time.`;
}


/* ---- The buttons ---- */

for (const b of document.querySelectorAll(".sample")) {
  b.onclick = () => run(async () => {
    const r = await fetch(b.dataset.photo).catch(() => null);
    if (!r?.ok) throw problem("offline");
    return r.blob();
  }, false, b);
}
for (const input of [$("#file"), $("#camera")]) {
  input.onchange = () => { const f = input.files[0]; input.value = ""; if (f) run(async () => f, true); };
  input.onclick = e => { if (busy) e.preventDefault(); };
}
$("#show-faces").onchange = e => draw_photo(e.target.checked);

const has_file = e => e.dataTransfer?.types.includes("Files");
addEventListener("dragover", e => { if (has_file(e)) { e.preventDefault(); $("#drop").hidden = busy; } });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("#drop").hidden = true; });
addEventListener("drop", e => {
  if (!has_file(e)) return;
  e.preventDefault(); $("#drop").hidden = true;
  const f = e.dataTransfer.files[0];
  if (f) run(async () => f, true);
});

fetch("files.json").then(r => r.json()).then(f => {
  files = f;
  $("#size").textContent = `${Math.round(Object.values(f).reduce((a, x) => a + x.size, 0) / 1e6)} MB`;
}).catch(() => {});
