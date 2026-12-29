/* Turns a photo into alerts. The same rules and limits as `photo` in tvd/pipeline.py. */
import { resize } from "./image.js";
import { pretty } from "./plate_ocr.js";

/* Section numbers: Motor Vehicles Act 1988, as amended in 2019. The officer confirms the section. */
export const RULES = {
  no_helmet: ["Riding without a helmet", "129 / 194D"],
  triple_riding: ["More than two people on a two-wheeler", "128 / 194C"],
};
export const READABLE = 0.5;       // below this the plate box stays empty and the officer types the number

/* One picture: only helmet and rider count can be judged. The plate is looked for only after a rule was broken. */
export async function photo(a, img) {
  const vehicles = await a.vehicles(img), alerts = [];
  for (const v of vehicles) {
    if (v.box.label !== "motorcycle") continue;
    const hits = [], worst = Math.max(0, ...v.riders.map(r => r.no_helmet ?? 0));
    if (worst >= 0.85) hits.push(["no_helmet", worst]);
    if (v.riders.length >= 3) hits.push(["triple_riding", Math.min(...v.riders.map(r => r.box.score))]);
    if (!hits.length) continue;
    const [read, pic] = (await a.plate(img, v.box)) ?? [null, null];
    const plate_conf = read?.valid ? read.confidence : 0;
    const plate = read?.valid && plate_conf >= READABLE ? read.text : "";
    for (const [rule, chance] of hits) {
      if (plate && alerts.some(x => x.rule === rule && x.plate === plate)) continue;      // the same vehicle again
      alerts.push({ id: alerts.length + 1, rule, chance, vehicle: vehicles.indexOf(v), plate, plate_conf, read, pic });
    }
  }
  return { vehicles, alerts };
}

/* The plate picture, bigger, for the officer's eyes. */
export function bigger(pic) {
  const s = Math.max(1, Math.floor(240 / pic.w));
  return resize(pic, pic.w * s, pic.h * s, "cubic");
}

/* What the police would get, like `message` in tvd/notify.py, for an alert that an officer has confirmed. */
export function message(rule, plate) {
  return [`Confirmed violation: ${RULES[rule][0]}`, `Plate: ${pretty(plate)}`, "Vehicle: motorcycle",
    "Camera: Online demo", `Motor Vehicles Act, section ${RULES[rule][1]}`].join("\n");
}
