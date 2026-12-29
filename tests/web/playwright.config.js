import { defineConfig, devices } from "@playwright/test";

/* SITE is the address of the site to test. Without it, the finished site in _site is opened on this computer.
CHANNEL=chrome uses the Chrome that is installed instead of Playwright's own browser. */
const live = process.env.SITE, channel = process.env.CHANNEL;

export default defineConfig({
  testDir: ".",
  testMatch: "*.spec.js",
  timeout: 120_000,
  expect: { timeout: 60_000 },
  fullyParallel: true,
  workers: 3,
  forbidOnly: !!process.env.CI,
  reporter: [["list"]],
  outputDir: "../../test-results",
  use: { baseURL: live ?? "http://localhost:4173/", trace: "off" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"], channel } },
    { name: "firefox", use: { ...devices["Desktop Firefox"] }, grep: /@every-browser/ },
    { name: "webkit", use: { ...devices["Desktop Safari"] }, grep: /@every-browser/ },
  ],
  webServer: live ? undefined : { command: "python -m http.server 4173 --directory ../../_site", url: "http://localhost:4173/", reuseExistingServer: !process.env.CI, stderr: "ignore" },
});
