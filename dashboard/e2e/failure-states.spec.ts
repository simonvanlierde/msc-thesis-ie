import { expect, type Page, test } from "@playwright/test";
import { mountDetailViews } from "./helpers";

const FORK_HEADING = /choose the path to 2050/i;

test("a failed map download leaves the story up and retries only the map", async ({ page }) => {
  await page.route("**/cooling_by_buurt.geojson", (route) => route.abort());
  await page.goto("/");
  await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible();
  await mountDetailViews(page);
  const map = page.locator("#map");
  const retry = map.getByRole("button", { name: "Try again" });
  await expect(retry).toBeVisible();

  await page.unroute("**/cooling_by_buurt.geojson");
  let scenarioRequests = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/scenarios.json")) scenarioRequests++;
  });
  await retry.focus();
  await page.keyboard.press("Enter");
  await expect(map.locator(".map")).toBeVisible();
  await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible();
  expect(scenarioRequests).toBe(0);
  // The retry button is gone; keyboard focus moves to the map's heading, not to <body>.
  await expect(map.getByRole("heading", { level: 3 })).toBeFocused();
});

test("a failed profiles download leaves the story up and retries the profiles", async ({
  page,
}) => {
  await page.route("**/temporal.json", (route) => route.abort());
  await page.goto("/");
  await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible();
  const note = page.getByText("Could not load the profiles.");
  await expect(async () => {
    await page.evaluate(() =>
      document
        .querySelector("#detail .loading")
        ?.scrollIntoView({ block: "center", behavior: "instant" }),
    );
    await expect(note).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 20_000 });

  await page.unroute("**/temporal.json");
  await note.locator("..").getByRole("button", { name: "Try again" }).click();
  await expect(page.locator("#when")).toBeVisible();
  await expect(page.locator("#when h3")).toBeFocused();
});

type State = "ready" | "loading" | "error";

/** Hold scenarios.json forever (loading) or fail it (error), so the page stays in that state. */
async function open(page: Page, state: State) {
  if (state === "loading") await page.route("**/scenarios.json", () => undefined);
  if (state === "error") await page.route("**/scenarios.json", (route) => route.abort());
  await page.goto("/");
  if (state === "ready") {
    await page.addStyleTag({ content: ".reveal{opacity:1 !important;transform:none !important}" });
    await expect(page.getByRole("heading", { name: FORK_HEADING })).toBeVisible();
  } else {
    await expect(page.locator(state === "loading" ? ".loading" : ".errbox")).toBeVisible();
    await expect(page.locator(".wordmark")).toBeVisible();
  }
}

for (const state of ["ready", "loading", "error"] as const) {
  for (const width of [320, 390, 1440]) {
    test(`${state} at ${width} px keeps the gutter and whole values`, async ({ page }) => {
      await page.setViewportSize({ width, height: 800 });
      await open(page, state);

      // Every child of a .wrap sits at least 16 px from both screen edges.
      const flush = await page.locator(".wrap").evaluateAll((wraps) =>
        wraps.flatMap((w) =>
          [...w.children].flatMap((c) => {
            const r = c.getBoundingClientRect();
            if (r.width === 0) return [];
            const ok = r.left >= 16 && r.right <= window.innerWidth - 16;
            return ok ? [] : [`${c.className || c.tagName} ${r.left}-${r.right}`];
          }),
        ),
      );
      expect(flush).toEqual([]);

      // The theme button ends the masthead row, with or without the section links.
      const [btn, row] = await Promise.all([
        page.locator(".masthead .iconbtn").boundingBox(),
        page.locator(".masthead__row").boundingBox(),
      ]);
      if (!(btn && row)) throw new Error("masthead row or theme button is not rendered");
      expect(row.x + row.width - (btn.x + btn.width)).toBeLessThanOrEqual(24);

      // A value such as "+3.7 °C" or "15 %" never wraps onto a second line.
      const broken = await page
        .locator(
          ".chain__fig strong, .tile__value, .delta__to, .payoff__value, .chain__result strong",
        )
        .evaluateAll((els) =>
          els.flatMap((el) => {
            const e = el as HTMLElement;
            const h = e.getBoundingClientRect().height;
            const was = e.style.whiteSpace;
            e.style.whiteSpace = "nowrap";
            const oneLine = e.getBoundingClientRect().height;
            e.style.whiteSpace = was;
            return h > oneLine + 1 ? [e.textContent] : [];
          }),
        );
      expect(broken).toEqual([]);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      );
    });
  }
}
