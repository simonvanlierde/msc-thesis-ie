import { expect, type Page } from "@playwright/test";

/** The map, profiles and impact views mount only near the viewport: scroll to each one's
 *  loading placeholder in turn until all three exist. */
export async function mountDetailViews(page: Page) {
  await expect(async () => {
    await page.evaluate(() =>
      document
        .querySelector("#detail .loading")
        ?.scrollIntoView({ block: "center", behavior: "instant" }),
    );
    await expect(page.locator("#map, #when, #impact")).toHaveCount(3, { timeout: 1000 });
  }).toPass({ timeout: 20_000 });
}
