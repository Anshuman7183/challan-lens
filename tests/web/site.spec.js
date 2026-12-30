/* Opens the finished site in a real browser, and compares it with the Python app. */
import { readFileSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const folder = new URL("../../_site-tests/", import.meta.url), file = name => new URL(name, folder);
const python = JSON.parse(readFileSync(file("answers.json"), "utf8"));
const sample = (page, name) => page.getByRole("button", { name });
const cards = page => page.locator("#cards .card");

async function choose(page, name, bytes, type = "image/jpeg") {
  await page.locator("#file").setInputFiles({ name, mimeType: type, buffer: bytes ?? readFileSync(file(name)) });
}

const analyse = (page, name, bytes, type = "image/jpeg") => page.evaluate(async ([text, type]) => {
  const blob = await (await new Response(Uint8Array.from(atob(text), c => c.charCodeAt(0)))).blob();
  return window.challanLens.analyse(new Blob([blob], { type }));
}, [bytes.toString("base64"), type]);

/* The same alerts, and "how sure" within 0.05 */
function same(got, want) {
  expect(got.alerts.map(a => [a.rule, a.plate])).toEqual(want.alerts.map(a => [a.rule, a.plate]));
  expect(got.vehicles.map(v => [v.label, v.riders.length])).toEqual(want.vehicles.map(v => [v.label, v.riders.length]));
  const near = (a, b, what) => expect(Math.abs(a - b), `${what}: ${a} here, ${b} in Python`).toBeLessThanOrEqual(0.05);
  want.alerts.forEach((a, i) => { near(got.alerts[i].chance, a.chance, a.rule); near(got.alerts[i].plate_conf, a.plate_conf, "plate"); });
  want.vehicles.forEach((v, i) => v.riders.forEach((r, j) => {
    const q = got.vehicles[i].riders[j];
    near(q.score, r.score, "rider");
    if (r.no_helmet === null) expect(q.no_helmet).toBeNull(); else near(q.no_helmet, r.no_helmet, "no helmet");
  }));
}

test("the three samples give the same answer as the Python app @every-browser", async ({ page }) => {
  await page.goto("./");
  for (const [name, title] of [["no-helmet", "Riding without a helmet"], ["weak-camera", "Riding without a helmet"], ["helmets-on", "All good, no broken rule found"]]) {
    const got = await page.evaluate(async n => window.challanLens.analyse(await (await fetch(`samples/${n}.jpg`)).blob()), name);
    console.log(name, JSON.stringify(got.alerts.map(a => [a.rule, a.chance.toFixed(4), a.plate, a.plate_conf.toFixed(4)])), "Python",
      JSON.stringify(python[name].alerts.map(a => [a.rule, a.chance.toFixed(4), a.plate, a.plate_conf.toFixed(4)])));
    same(got, python[name]);
    await page.locator(`.samples [data-photo="samples/${name}.jpg"]`).click();
    await expect(cards(page).getByRole("heading")).toHaveText(title);
  }
  expect(python["no-helmet"].alerts[0].plate).toBe("TN00CL1234");
  expect([python["weak-camera"].alerts.length, python["weak-camera"].alerts[0].plate]).toEqual([1, ""]);
  expect(python["helmets-on"].alerts).toEqual([]);
});

test("a turned phone photo and a PNG give the same answer as the Python app", async ({ page }) => {
  await page.goto("./");
  for (const [name, type] of [["turned.jpg", "image/jpeg"], ["saved-as.png", "image/png"], ["empty-road.jpg", "image/jpeg"]]) {
    const got = await analyse(page, name, readFileSync(file(name)), type);
    same(got, python[name.split(".")[0]]);
  }
  expect(python.turned.alerts[0].plate).toBe("TN00CL1234");
});

test("confirm, reject, and a plate that the officer types", async ({ page }) => {
  await page.goto("./");
  await sample(page, "No helmet").click();
  const plate = page.getByLabel("Number plate", { exact: true });
  await expect(plate).toHaveValue("TN 00 CL 1234");
  await page.getByRole("button", { name: "Confirm" }).click();
  await expect(page.locator(".message")).toContainText("Riding without a helmet\nPlate: TN 00 CL 1234");
  await expect(cards(page)).toContainText("Nothing is sent from this page.");
  await page.getByRole("button", { name: "Change my answer" }).click();
  await page.getByRole("button", { name: "Reject" }).click();
  await expect(cards(page)).toContainText("Rejected.");

  await sample(page, "Weak camera").click();
  await expect(cards(page)).toContainText("Not clear enough. The officer types it.");
  await expect(plate).toHaveValue("");
  await page.getByRole("button", { name: "Confirm" }).click();
  await expect(page.getByRole("alert")).toContainText("Type a complete Indian number plate");
  await plate.fill("tn 00 cl 1234");
  await page.getByRole("button", { name: "Confirm" }).click();
  await expect(page.locator(".message")).toContainText("Plate: TN 00 CL 1234");
});

test("without a broken rule the plate is not read", async ({ page }) => {
  await page.goto("./");
  await sample(page, "Helmets on").click();
  await expect(cards(page)).toContainText("The number plate was not read.");
  await expect(page.locator('[data-step="find plate"], [data-step="read plate"]')).toHaveText(["not needed", "not needed"]);
  const { times } = await page.evaluate(async () => window.challanLens.analyse(await (await fetch("samples/helmets-on.jpg")).blob()));
  expect(Object.keys(times).sort()).toEqual(["helmets", "open", "riders", "vehicles"]);
});

test("a photo never leaves the device", async ({ page, context, baseURL }) => {
  const asked = [];
  context.on("request", r => asked.push(r));
  await page.goto("./");
  await choose(page, "turned.jpg");
  await expect(cards(page)).toContainText("88% sure");
  const own = new URL(baseURL).origin;
  expect(asked.filter(r => !r.url().startsWith(own) && !r.url().startsWith(`blob:${own}`)).map(r => r.url())).toEqual([]);
  expect(asked.filter(r => r.method() !== "GET").map(r => r.url())).toEqual([]);
  // Everything is loaded now. Another photo of the visitor needs no request at all.
  asked.length = 0;
  await choose(page, "saved-as.png", undefined, "image/png");
  await expect(page.locator("#h-result")).toHaveText("1 alert to review");
  expect(asked.map(r => r.url()).filter(u => !u.startsWith("blob:"))).toEqual([]);
  // Even if the code tried, the browser would refuse, in the page and in the worker. This other site would answer.
  await context.route("https://example.com/**", r => r.fulfill({ status: 200, headers: { "access-control-allow-origin": "*" }, body: "hello" }));
  const talk = () => fetch("https://example.com/").then(() => "sent", () => "refused");
  expect(page.workers().length).toBe(1);
  expect([await page.evaluate(talk), await page.workers()[0].evaluate(talk)]).toEqual(["refused", "refused"]);
});

test("the models load only after the first click, and a second visit needs no download", async ({ page }) => {
  const big = [];
  page.context().on("request", r => { if (r.url().includes("/big/")) big.push(r.url()); });
  await page.goto("./");
  await expect(page.locator("#size")).toHaveText(/^\d+ MB$/);
  expect(big).toEqual([]);
  await sample(page, "No helmet").click();
  await expect(cards(page)).toHaveCount(1);
  expect(big.length).toBe(6);
  await page.reload();
  await sample(page, "No helmet").click();
  await expect(cards(page)).toContainText("88% sure");
  expect(big.length).toBe(6);
});

test("heads in the visitor's own photo are blurred until the switch is used", async ({ page }) => {
  await page.goto("./");
  await choose(page, "saved-as.png", undefined, "image/png");
  await expect(cards(page)).toHaveCount(1);
  /* How much the picture changes from pixel to pixel, in and around the head, and in the grass. */
  const detail = () => page.evaluate(() => [[590, 10, 110, 90], [200, 300, 70, 60]].map(area => {
    const { data } = document.querySelector("#canvas").getContext("2d").getImageData(...area);
    let sum = 0;
    for (let i = 4; i < data.length; i++) sum += Math.abs(data[i] - data[i - 4]);
    return sum / data.length;
  }));
  const [head, grass] = await detail();
  await page.getByRole("switch", { name: "Show faces" }).check();
  const [clear_head, clear_grass] = await detail();
  expect(head).toBeLessThan(clear_head / 2);
  expect(grass).toBe(clear_grass);
  await page.getByRole("switch", { name: "Show faces" }).uncheck();
  expect((await detail())[0]).toBeLessThan(clear_head / 2);
});

test("clear messages when something is wrong", async ({ page, context }) => {
  await page.goto("./");
  await choose(page, "notes.txt", Buffer.from("This is a text, not a picture. ".repeat(9)), "text/plain");
  await expect(cards(page)).toContainText("This is not a picture that your browser can open");
  const huge = Buffer.concat([readFileSync(file("saved-as.png")).subarray(0, 16), Buffer.from([0, 0, 0x30, 0, 0, 0, 0x30, 0]), Buffer.alloc(99)]);
  await choose(page, "huge.png", huge, "image/png");                  // 12,288 by 12,288 pixels
  await expect(cards(page)).toContainText("This picture is too large");
  await context.route("**/big/road_users*", r => r.abort());
  await choose(page, "empty-road.jpg");
  await expect(cards(page)).toContainText("The download did not work");
  await context.unroute("**/big/road_users*");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(cards(page)).toContainText("No vehicle found");
});

test("files of two versions together never say that all is good", async ({ page }) => {
  const wrong = async () => {
    await page.goto("./");
    await sample(page, "No helmet").click();
    await expect(cards(page).getByRole("heading")).toHaveText("Something went wrong");
  };
  // detect.js from another version, which gives something that is not a number
  const code = readFileSync(new URL("../../web/detect.js", import.meta.url), "utf8"), line = "[rs[i].no_helmet, rs[i].head] = got";
  expect(code.split(line).length).toBe(2);
  await page.context().route("**/detect.js", r => r.fulfill({ contentType: "text/javascript", body: code.replace(line, "rs[i].no_helmet = NaN") }));
  await wrong();
  await page.context().unroute("**/detect.js");
  // weights from another version. They have another name in files.json
  await page.context().route("**/files.json", async r => {
    const { helmet_parts, ...files } = await (await r.fetch()).json();
    await r.fulfill({ json: { ...files, helmet: helmet_parts } });
  });
  await wrong();
});

test("a page that did not load completely says so", async ({ page, context }) => {
  await context.route("**/plate_ocr.js", r => r.abort());
  await page.goto("./");
  await expect(page.locator("#incomplete")).toContainText("This page did not load completely.");
  await context.unroute("**/plate_ocr.js");
  await page.reload();
  await expect(page.locator("#incomplete")).toBeHidden();
});

test("everything works with the keyboard only", async ({ page }) => {
  await page.goto("./");
  const focused = () => page.evaluate(() => document.activeElement.textContent.trim() || document.activeElement.id);
  const tab_to = async name => { for (let i = 0; i < 12; i++) { await page.keyboard.press("Tab"); if ((await focused()).startsWith(name)) return; } throw new Error(`${name} can't be reached`); };
  await tab_to("No helmet");
  await page.keyboard.press("Enter");
  await expect(page.locator("#h-result")).toBeFocused();
  await expect(page.locator("#h-result")).toHaveText("1 alert to review");
  await page.keyboard.press("Tab");
  expect(await focused()).toBe("plate-1");
  await tab_to("Confirm");
  await page.keyboard.press("Enter");
  await expect(page.locator(".message")).toBeVisible();
  await tab_to("Change my answer");
});

for (const scheme of ["light", "dark"]) {
  test(`phone screen, ${scheme}: no sideways scrolling, and no accessibility mistakes`, async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 });
    await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
    await page.goto("./");
    const check = async () => {
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations.map(v => [v.id, v.nodes.map(n => n.target.join(" "))])).toEqual([]);
    };
    await check();
    await sample(page, "Weak camera").click();
    await expect(cards(page)).toHaveCount(1);
    await page.getByRole("button", { name: "Confirm" }).click();
    await check();
    await sample(page, "Helmets on").click();
    await expect(cards(page).getByRole("heading")).toHaveText("All good, no broken rule found");
    await check();
  });
}

test("the main button shows a result where the visitor is looking, and says what to do next", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("./");
  const main = page.getByRole("button", { name: "Try it with a sample photo" });
  await expect(page.getByRole("heading", { level: 1 })).toBeInViewport();
  await expect(main).toBeInViewport();
  await expect(page.locator(".example .plate")).toBeInViewport();
  await main.click();
  await expect(page.locator("#h-result")).toHaveText("1 alert to review");
  await expect(page.locator("#intro")).toBeHidden();
  for (const part of ["#h-result", "#next", "#canvas", "#cards .plate"]) await expect(page.locator(part)).toBeInViewport();
  await expect(page.getByRole("button", { name: "Confirm" })).toBeInViewport({ ratio: 1 });
  await expect(page.locator("#next")).toHaveText("Your turn: compare the plate with the picture, then confirm or reject.");
  await page.getByRole("button", { name: "Reject" }).click();
  await expect(page.locator("#next")).toContainText("Pick another photo below");
  await expect(page.locator('[data-step="read plate"]')).toHaveText(/^[\d.]+ s$|^under 0.01 s$/);
});

test("the first visit shows how much is loaded, and which step is running", async ({ page, context }) => {
  let go;
  const wait = new Promise(done => go = done);
  await context.route("**/big/features*", async r => { await wait; await r.continue(); });
  await page.goto("./");
  await sample(page, "No helmet").click();
  await expect(page.locator("#mb")).toHaveText(/^[\d.]+ of [\d.]+ MB loaded\. Only the first time\.$/);
  await expect(page.locator("#step")).toHaveText("Getting ready");
  await expect(page.locator(".road li")).toHaveCount(4);
  // Every step that runs must be written on the page while it runs.
  await page.evaluate(() => { window.said = new Set(); new MutationObserver(() => window.said.add(document.querySelector(".road .now")?.textContent)).observe(document.querySelector("#working"), { subtree: true, childList: true, attributes: true }); });
  go();
  await expect(cards(page)).toHaveCount(1);
  const said = await page.evaluate(() => [...window.said].filter(Boolean));
  expect(said).toEqual(expect.arrayContaining(["Finding vehicles and people", "Looking for a helmet on each head", "Reading the plate, only if a rule is broken"]));
  await expect(page.locator("#working")).toBeHidden();
});

test("two alerts in one photo, each with its own answer", async ({ page }) => {
  await page.goto("./");
  const both = await page.evaluate(async () => {
    const load = async n => createImageBitmap(await (await fetch(`samples/${n}.jpg`)).blob()), c = document.createElement("canvas");
    [c.width, c.height] = [2048, 768];
    c.getContext("2d").drawImage(await load("no-helmet"), 0, 0);
    c.getContext("2d").drawImage(await load("weak-camera"), 1024, 0, 1024, 768);
    return c.toDataURL("image/png").split(",")[1];
  });
  await choose(page, "two.png", Buffer.from(both, "base64"), "image/png");
  await expect(page.locator("#h-result")).toHaveText("2 alerts to review");
  await expect(cards(page)).toHaveCount(2);
  await expect(page.locator("#next")).toHaveText("Your turn: check each alert, then confirm or reject it.");
  await cards(page).nth(0).getByRole("button", { name: "Reject" }).click();
  await expect(page.locator("#next")).toHaveText("Thank you. 1 more to check.");
  await cards(page).nth(1).getByRole("button", { name: "Reject" }).click();
  await expect(page.locator("#next")).toContainText("Pick another photo below");
});

test("an older index.html with the new code still gives the right answer", async ({ page, context }) => {
  // The browser may keep the old page for 10 minutes. It has no example, no line for the next step and no box for the photos.
  await context.route(url => url.pathname.endsWith("/"), async r => {
    const html = await (await r.fetch()).text(), old = html.replace('id="intro"', "").replace('<p id="next"></p>', "").replace('class="samples"', "");
    expect(old.length).toBeLessThan(html.length - 40);
    await r.fulfill({ contentType: "text/html", body: old });
  });
  await page.goto("./");
  await sample(page, "No helmet").click();
  await expect(cards(page).getByRole("heading")).toHaveText("Riding without a helmet");
  await sample(page, "Helmets on").click();
  await expect(cards(page).getByRole("heading")).toHaveText("All good, no broken rule found");
});

test("every number under 'How good is it?' is also in RESULTS.md", async ({ page }) => {
  await page.goto("./");
  const results = readFileSync(new URL("../../docs/RESULTS.md", import.meta.url), "utf8"), numbers = text => text.match(/\d+(?:[.,]\d+)*%?/g) ?? [];
  const on_page = numbers(await page.locator("#good").evaluate(e => [...e.querySelectorAll("b, p, span, td, th")].map(x => x.textContent).join(" | "))), known = new Set(numbers(results));
  expect(on_page.length).toBeGreaterThan(20);
  expect(on_page.filter(n => !known.has(n))).toEqual([]);
  await expect(page.locator(".weak")).toContainText("A third is missed.");
  await expect(page.locator(".weak")).toBeVisible();
});

for (const scheme of ["light", "dark"]) {
  test(`details open, ${scheme}: fits the phone, big buttons, and no accessibility mistakes`, async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 });
    await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
    await page.goto("./");
    for (const s of await page.locator("summary").all()) await s.click();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
    const small = await page.evaluate(() => [...document.querySelectorAll("button, .button, summary")].filter(e => e.offsetParent && e.getBoundingClientRect().height < 44).map(e => e.textContent.trim()));
    expect(small).toEqual([]);
    const { violations } = await new AxeBuilder({ page }).analyze();
    expect(violations.map(v => [v.id, v.nodes.map(n => n.target.join(" "))])).toEqual([]);
  });
}
