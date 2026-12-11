import { expect, test } from "@playwright/test";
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
