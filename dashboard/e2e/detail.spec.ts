import { expect, test } from "@playwright/test";
import { elecFactors } from "../src/lib/transform";
import { mountDetailViews } from "./helpers";

const SHOWN_MONTHS = /^(Jan|Mar|May|Jul|Sep|Nov)$/;
const OMITTED_MONTHS = /^(Feb|Apr|Jun|Aug|Oct|Dec)$/;
const DAY_TICK = /^\d+ [A-Z][a-z]{2}$/;
const PEAK_DESCRIPTION = /peak: .* GW at/;
const COOLING_WEEK = /week with the highest modelled cooling demand/i;

test("all plotted data has a table that follows the selected quantity", async ({ page }) => {
  const buurten = await (await page.request.get("/data/cooling_by_buurt.geojson")).json();
  const temporal = await (await page.request.get("/data/temporal.json")).json();
  const scenarios = await (await page.request.get("/data/scenarios.json")).json();
  temporal.meta.sample_buildings = 400;
  await page.route("**/data/temporal.json", (route) => route.fulfill({ json: temporal }));
  await page.goto("/");
  await mountDetailViews(page);
  const profiles = page.locator("#when");
  const caption = profiles.locator("figcaption").filter({ hasText: COOLING_WEEK });
  await expect(profiles.locator("details", { hasText: "About these numbers" })).toContainText(
    "a stratified sample of buildings",
  );
  await expect(caption).toBeVisible();
  await expect(
    profiles.getByRole("img", {
      name: /hourly cooling power.*week with the highest modelled cooling demand/i,
    }),
  ).toBeVisible();
  await expect(page.locator("#map table tbody tr")).toHaveCount(buurten.features.length);
  const tables = page.locator("#when details").filter({ hasText: "Data tables" });
  const hourly = tables.locator(".table-scroll").filter({ hasText: "by hour" });
  await expect(hourly.locator("tbody tr")).toHaveCount(
    temporal.by_scenario["2050_M"].heatwave.dates.length,
  );
  await tables.locator("summary").click();
  const firstValue = hourly
    .locator("tbody tr")
    .first()
    .locator("td")
    .nth(temporal.uses.indexOf("residential") + 1);
  const cooling = temporal.by_scenario["2050_M"].heatwave.series.residential[0];
  const text = (n: number) => n.toLocaleString("en-GB", { maximumFractionDigits: 3 });
  await expect(firstValue).toHaveText(text(cooling));
  // Click the visible label: the radio itself is a 1px transparent box under it.
  await expect(caption).not.toContainText("overstates");
  await page.locator("#when label", { hasText: "Electricity use" }).click();
  await expect(caption).toBeVisible();
  // The caveat sits beside the peak it qualifies, not in a closed disclosure.
  await expect(caption).toContainText("slightly overstates the peak hours");
  await expect(
    profiles.getByRole("img", {
      name: /hourly electric power.*week with the highest modelled cooling demand/i,
    }),
  ).toBeVisible();
  await expect(hourly.locator("caption")).toContainText("Electric power");
  await expect(firstValue).toHaveText(
    text(cooling * elecFactors(scenarios.scenarios["2050_M"].archetypes).residential),
  );
});

test("320px layout keeps tables locally scrollable", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto("/");
  await mountDetailViews(page);
  await expect(page.locator("#when table").first()).toBeAttached();
  await page.locator("details.datatable").evaluateAll((tables) => {
    for (const table of tables) table.setAttribute("open", "");
  });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  const scrollArea = page.getByRole("region", { name: "Scenario totals" });
  await scrollArea.focus();
  await page.keyboard.press("ArrowRight");
  await expect.poll(() => scrollArea.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
});

test("optional map data can recover without a page reload", async ({ page }) => {
  await page.route("**/data/cooling_by_buurt.geojson", (route) => route.fulfill({ status: 404 }));
  await page.goto("/");
  await mountDetailViews(page);
  await page.unroute("**/data/cooling_by_buurt.geojson");
  const buurten = await (await page.request.get("/data/cooling_by_buurt.geojson")).json();
  await page.locator("#map").getByRole("button", { name: "Try again" }).click();
  await expect(page.locator("#map [data-map-idle]")).toBeAttached({ timeout: 30_000 });
  await expect(page.locator("#map canvas")).toBeAttached();
  await expect(page.locator("#map table tbody tr")).toHaveCount(buurten.features.length);
});

test("phone charts keep month and day ticks apart", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await mountDetailViews(page);
  const monthly = page.locator("#when .chart").first();
  await expect(monthly.locator("svg")).toBeAttached();
  await expect(monthly.locator("text").filter({ hasText: SHOWN_MONTHS })).toHaveCount(6);
  await expect(monthly.locator("text").filter({ hasText: OMITTED_MONTHS })).toHaveCount(0);
  await expect(
    page.locator("#when .chart").nth(1).locator("text").filter({ hasText: DAY_TICK }),
  ).toHaveCount(4);
  await expect(page.locator("#when .figure").nth(1).locator("figcaption")).toContainText(
    PEAK_DESCRIPTION,
  );
});

test("map table retains neighbourhoods without a scenario value", async ({ page }) => {
  const response = await page.request.get("/data/cooling_by_buurt.geojson");
  const data = await response.json();
  const missing = data.features[0].properties;
  missing["2050_M__E_cooling_kWh"] = undefined;
  await page.route("**/data/cooling_by_buurt.geojson", (route) => route.fulfill({ json: data }));
  await page.goto("/");
  await mountDetailViews(page);
  const table = page.locator("#map details.datatable");
  await table.locator("summary").click();
  await expect(table.locator("tbody tr").filter({ hasText: missing.buurtnaam })).toContainText(
    "No data",
  );
  await expect(table.locator("tbody tr")).toHaveCount(data.features.length);
});

test("320px at 200% root font size keeps tile values inside their tile", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.addInitScript(() => {
    document.addEventListener("DOMContentLoaded", () => {
      document.documentElement.style.fontSize = "200%";
    });
  });
  await page.goto("/");
  await expect(page.locator(".tile__value").first()).toBeVisible({ timeout: 20_000 });
  const overflow = await page
    .locator(".tile__value, .chain__fig")
    .evaluateAll((els) => els.filter((el) => el.scrollWidth > el.clientWidth).length);
  expect(overflow).toBe(0);
});

test("charts and the map name the selected scenario; changes are announced", async ({ page }) => {
  await page.goto("/");
  await mountDetailViews(page);
  await expect(page.getByRole("img", { name: /^2050 Medium: monthly/ })).toBeVisible();
  await expect(page.getByRole("img", { name: /^2050 Medium: hourly/ })).toBeVisible();
  await expect(page.getByRole("img", { name: /^2050 Medium: distribution/ })).toBeVisible();
  await expect(page.getByRole("group", { name: /^2050 Medium: interactive/ })).toBeVisible();
  await expect(page.locator('[role="status"].visually-hidden')).toHaveText("");
  await page.locator("#detail label", { hasText: "Today" }).click();
  await expect(page.locator('[role="status"].visually-hidden')).toHaveText("Showing Today");
  await expect(page.getByRole("img", { name: /^Today: monthly/ })).toBeVisible();
});

// Every nav target plus the coda. The detail views load lazily above #model and #coda, so a
// link there must still land on its heading once they have mounted.
for (const width of [390, 1440]) {
  for (const id of ["today", "fork", "payoff", "detail", "model", "coda"]) {
    test(`a link to #${id} lands on it at ${width} px once everything has loaded`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 844 });
      await page.emulateMedia({ reducedMotion: "reduce" });
      await page.goto(`/#${id}`);
      await expect(page.locator(`#${id}`)).toBeInViewport({ timeout: 20_000 });
      await page.waitForLoadState("networkidle");
      await page.waitForTimeout(1500); // lazy views and charts settle
      const { top, masthead, atBottom } = await page.evaluate((target) => {
        const el = document.getElementById(target);
        const mast = document.querySelector<HTMLElement>(".masthead");
        const doc = document.documentElement;
        return {
          top: el?.getBoundingClientRect().top ?? Number.NaN,
          masthead: mast?.offsetHeight ?? 0,
          atBottom: window.scrollY + window.innerHeight >= doc.scrollHeight - 2,
        };
      }, id);
      expect(top).toBeGreaterThanOrEqual(0);
      // The coda is the last section: the page may end before its top reaches the header.
      if (!atBottom) expect(top).toBeLessThanOrEqual(masthead + 120);
    });
  }
}

test("choosing Today in the detail views leaves a note on the 2050 switchers", async ({ page }) => {
  await page.goto("/");
  await mountDetailViews(page);
  await page.locator("#detail label", { hasText: "Today" }).click();
  await expect(page.locator("#fork .fork__note")).toHaveText("Showing Today – pick a 2050 path.");
  await expect(page.locator("#payoff .payoff__switch-note")).toHaveText(
    "Showing Today – pick a 2050 path",
  );
  await expect(page.locator("#fork input:checked")).toHaveCount(0);
  await page.locator("#fork label", { hasText: "Low" }).first().click();
  await expect(page.locator("#fork .fork__note, #payoff .payoff__switch-note")).toHaveCount(0);
});
