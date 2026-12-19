import { expect, test } from "@playwright/test";
import scenarios from "../public/data/scenarios.json" with { type: "json" };
import { mountDetailViews } from "./helpers";

const FORK_HEADING = /choose the path to 2050/i;
const HERO_CUE = /choose a path/i;

// The 2-minute phone reader: the 2050 choice within two screens, a short header, and a page
// short enough to finish. Heights are measured with data tables closed and every view mounted.
test.use({ viewport: { width: 390, height: 844 } });

test("phone layout reaches the 2050 choice early and stays short", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/");
  await page.addStyleTag({ content: ".reveal{opacity:1 !important;transform:none !important}" });
  await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible();

  const first = await page.evaluate(() => ({
    forkTop: (document.getElementById("fork")?.getBoundingClientRect().top ?? 0) + window.scrollY,
    screen: window.innerHeight,
    masthead: document.querySelector<HTMLElement>(".masthead")?.offsetHeight ?? 0,
  }));
  // The hero names the choice and links to it.
  await expect
    .soft(page.locator("#today").getByRole("link", { name: HERO_CUE }))
    .toHaveAttribute("href", "#fork");

  // Closed fork cards keep their levers on one line; the chosen card lists them in full.
  const cards = page.locator("#fork .fork__card");
  await expect.soft(cards.locator(".fork__summary:visible")).toHaveCount(2);
  await expect
    .soft(cards.and(page.locator("[data-path='2050_L']")).locator(".fork__summary"))
    .toHaveText("Cools at 26 °C · 29 g/kWh · GWP 0");
  // The detail switcher hides "2050" on phones visually only.
  await expect
    .soft(page.locator("#detail").getByRole("radio", { name: "2050 Low" }))
    .toHaveCount(1);

  await mountDetailViews(page);
  await expect(page.locator("#map .map")).toBeVisible({ timeout: 20_000 });
  await expect(page.locator("#when")).toBeVisible();
  await page.waitForTimeout(1000); // let the charts settle at their final height
  const heights = await page.evaluate(() => {
    const r: Record<string, number> = {};
    for (const s of document.querySelectorAll("main section[id], main footer")) {
      r[s.id || "footer"] = Math.round(s.getBoundingClientRect().height);
    }
    r.page = document.documentElement.scrollHeight;
    return r;
  });
  // Section heights travel with the report, so a red run says which section grew.
  await test.info().attach("heights", { body: JSON.stringify({ ...first, ...heights }) });

  expect.soft(first.forkTop).toBeLessThan(2 * first.screen);
  expect.soft(first.masthead).toBeGreaterThan(0);
  expect.soft(first.masthead).toBeLessThanOrEqual(56);
  expect.soft(heights.fork).toBeLessThanOrEqual(700);
  expect.soft(heights.page).toBeLessThanOrEqual(7500);
});

test("with JavaScript off, the page still links the thesis, dataset and code", async ({
  browser,
}) => {
  const context = await browser.newContext({ javaScriptEnabled: false });
  const page = await context.newPage();
  await page.goto("/");
  for (const name of ["2024 thesis", "2024 dataset on Zenodo", "model code on GitHub"]) {
    await expect(page.getByRole("link", { name })).toBeVisible();
  }
  await context.close();
});

// The hero's comparison, worked out here from the same file the page reads.
const sq = scenarios.scenarios.SQ.totals.E_cooling_kWh;
const thesis = scenarios.numbers_moved[0].E_cooling_kWh;
const HERO_COMPARISON = `Demand is ${Math.round((Math.abs(sq - thesis) / thesis) * 100)}% ${
  sq < thesis ? "below" : "above"
} the 2024 thesis`;

test("the hero's thesis line links to the numbers-moved view, which fits the phone", async ({
  page,
}) => {
  await page.goto("/");
  const note = page.locator("#today .hero__now");
  await expect(note).toContainText(HERO_COMPARISON);
  const link = note.getByRole("link", { name: "how the numbers moved" });
  await link.click();
  const view = page.locator("details#numbers-moved");
  await expect(view).toHaveAttribute("open", "");
  const table = view.getByRole("table");
  await expect(table.getByRole("row").nth(1)).toContainText("2024 thesis results");
  await expect(
    view.getByRole("link", { name: "Sunlight on walls and windows by direction" }),
  ).toHaveAttribute("href", /\/pull\/131$/);
  // No sideways scroll at 390 px: the table wraps its step names instead.
  const overflow = await view.evaluate((el) => {
    const box = el.querySelector(".table-scroll") as HTMLElement;
    return { page: document.documentElement.scrollWidth, box: box.scrollWidth - box.clientWidth };
  });
  expect(overflow.page).toBeLessThanOrEqual(390);
  expect(overflow.box).toBe(0);

  // Closed by the reader, the same link opens it again.
  await view.locator("summary").click();
  await expect(view).not.toHaveAttribute("open", "");
  await link.click();
  await expect(view).toHaveAttribute("open", "");
});

test("a link to the numbers-moved view lands below the sticky header", async ({ page }) => {
  await page.goto("/#numbers-moved");
  await expect(page.locator("details#numbers-moved")).toHaveAttribute("open", "");
  const place = () =>
    page.evaluate(() => ({
      summary: document.querySelector("#numbers-moved summary")?.getBoundingClientRect().top ?? 0,
      masthead: document.querySelector(".masthead")?.getBoundingClientRect().bottom ?? 0,
    }));
  // The views above mount as the page scrolls; measure once the scroll has settled.
  await expect
    .poll(async () => {
      const before = (await place()).summary;
      await page.waitForTimeout(500);
      return (await place()).summary === before;
    })
    .toBe(true);
  const { summary, masthead } = await place();
  expect(summary).toBeGreaterThanOrEqual(masthead);
  expect(summary).toBeLessThan(844 / 2);
});
