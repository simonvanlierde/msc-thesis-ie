import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";
import { mountDetailViews } from "./helpers";

const LCA_HEADING = /life-cycle climate impact/i;
const FORK_HEADING = /choose the path to 2050/i;

const WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22a", "wcag22aa"];

// The dashboard is one page; wait until the async data has rendered all three views.
async function ready(page: Page) {
  await page.goto("/");
  // Scroll acts reveal on intersection; force them present so axe scans every act and the
  // full-page screenshot isn't blank below the fold.
  await page.addStyleTag({ content: ".reveal{opacity:1 !important;transform:none !important}" });
  await mountDetailViews(page);
  await expect(page.getByRole("heading", { name: LCA_HEADING })).toBeVisible({
    timeout: 20_000,
  });
  // open the disclosure tables so axe also scans them
  await page.locator("details.datatable").evaluateAll((tables) => {
    for (const t of tables) t.setAttribute("open", "");
  });
}

/** Every WCAG 2.2 A/AA violation axe finds, at any impact. */
async function wcagViolations(page: Page) {
  const { violations } = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze();
  return violations;
}

for (const colorScheme of ["light", "dark"] as const) {
  test.describe(`accessibility (${colorScheme})`, () => {
    test.use({ colorScheme });

    test("no WCAG 2.2 A/AA violations", async ({ page }) => {
      await ready(page);
      const violations = await wcagViolations(page);
      expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
    });
  });
}

test("no WCAG 2.2 A/AA violations in a 320 by 256 window", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 256 });
  await ready(page);
  const violations = await wcagViolations(page);
  expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
  // The header and path switcher scroll away instead of covering the short screen.
  await expect(page.locator(".masthead")).toHaveCSS("position", "static");
});

test("forced colours keep the selected options visible", async ({ page }) => {
  await page.emulateMedia({ forcedColors: "active" });
  await ready(page);
  const violations = await wcagViolations(page);
  expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
  // Chromium reports author colours even where forced colours replace them, so compare with
  // the system Highlight colour the selection must use.
  const highlight = await page.evaluate(() => {
    const probe = document.body.appendChild(document.createElement("div"));
    probe.style.cssText = "forced-color-adjust: none; background: Highlight";
    return getComputedStyle(probe).backgroundColor;
  });
  for (const checked of [
    "#payoff .payoff__pill:has(input:checked)",
    "#when .segmented__row label:has(input:checked)",
  ]) {
    await expect(page.locator(checked).first()).toHaveCSS("background-color", highlight);
  }
  await expect(page.locator("#fork .fork__card:has(input:checked)")).toHaveCSS(
    "border-top-width",
    "3px",
  );
});

test("page heading and captioned climate figure keep native semantics", async ({ page }) => {
  await ready(page);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Cooling for Comfort, Warming the World",
  );
  const { violations } = await new AxeBuilder({ page })
    .include("#impact")
    .withRules(["aria-allowed-role"])
    .analyze();
  expect(violations).toEqual([]);
});

test("reduced motion disables the reveal and bar-grow", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible({
    timeout: 20_000,
  });
  // A below-the-fold reveal act is fully opaque without being scrolled into view.
  const opacity = await page.locator("#payoff").evaluate((el) => getComputedStyle(el).opacity);
  expect(opacity).toBe("1");
  // Smooth anchor scrolling is off.
  const scrollBehavior = await page.evaluate(
    () => getComputedStyle(document.documentElement).scrollBehavior,
  );
  expect(scrollBehavior).toBe("auto");
  // The bar-grow entrance is suppressed even once the charts are in view (grow class added).
  await page.locator("#payoff").scrollIntoViewIfNeeded();
  await expect(page.locator(".payoff--grow")).toBeVisible();
  const animation = await page
    .locator(".payoff__bar")
    .first()
    .evaluate((el) => getComputedStyle(el).animationName);
  expect(animation).toBe("none");
});

test("captures a screenshot for the README", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await ready(page);
  // Un-stick the header so it doesn't overlap content in the capture.
  await page.addStyleTag({ content: ".masthead{position:static !important}" });
  // Wait for the basemap tiles and the polygons to be drawn before capturing. The map marks
  // itself on maplibre's `idle` event; `networkidle` cannot see the WebGL work and never
  // settles while the map is still streaming tiles.
  await page.locator("#map").scrollIntoViewIfNeeded();
  await page.locator("#map [data-map-idle]").waitFor({ timeout: 20_000 });

  // Collapse the tables to keep the full-page capture small before cropping to the map.
  await page.locator("details.datatable").evaluateAll((tables) => {
    for (const t of tables) t.removeAttribute("open");
  });

  // The map view, not the whole page: a full-page capture is a ~9,000px ribbon that renders in
  // the README as a strip nobody scrolls. Clip in document coordinates (hence fullPage) — a
  // viewport clip would depend on where the page happened to be scrolled, which is not stable.
  const clip = await page.evaluate(() => {
    const PAD = 24;
    const section = document.querySelector("#map")?.getBoundingClientRect();
    const heading = document.querySelector("#map-h")?.getBoundingClientRect();
    const table = document.querySelector("#map > details.datatable")?.getBoundingClientRect();
    if (!(section && heading && table)) throw new Error("map section not found");
    // Top edge on the heading, not the section: the section's padding reaches up into the
    // sticky scenario switcher above it, which would bleed a sliver into the crop.
    const top = heading.top + window.scrollY;
    const bottom = table.bottom + window.scrollY;
    return {
      x: Math.round(section.left - PAD),
      y: Math.round(top - PAD),
      width: Math.round(section.width + PAD * 2),
      height: Math.round(bottom - top + PAD * 2),
    };
  });
  await page.screenshot({ path: "docs/screenshot.png", fullPage: true, clip });
});

test("accessibility statement is linked and passes axe", async ({ page }) => {
  await ready(page);
  await page.getByRole("link", { name: "Accessibility", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Accessibility", exact: true })).toBeVisible();
  const violations = await wcagViolations(page);
  expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
});

test("production CSP permits theme, charts and map resources", async ({ page }) => {
  const violations: string[] = [];
  await page.exposeFunction("recordCspViolation", (uri: string) => violations.push(uri));
  await page.addInitScript(() => {
    document.addEventListener("securitypolicyviolation", (event) => {
      (window as unknown as { recordCspViolation: (uri: string) => void }).recordCspViolation(
        `${event.violatedDirective}: ${event.blockedURI}`,
      );
    });
  });
  await ready(page);
  await expect(page.locator("html")).toHaveAttribute("data-theme", /light|dark/);
  await page.locator("#map").scrollIntoViewIfNeeded();
  await page.locator("#map [data-map-idle]").waitFor({ timeout: 20_000 });
  expect(await page.locator('meta[http-equiv="Content-Security-Policy"]').count()).toBe(1);
  expect(violations).toEqual([]);
});
