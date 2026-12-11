import { expect, test } from "@playwright/test";
import { mountDetailViews } from "./helpers";

test("neighbourhood search shows the selected area's value and resets", async ({ page }) => {
  await page.goto("/");
  await mountDetailViews(page);
  const search = page.getByLabel("Find a neighbourhood");
  await search.fill("Schildersbuurt-Noord");
  const status = page.locator("#map .mapsearch__result");
  await expect(status).toContainText("Schildersbuurt-Noord:");
  await expect(status).toContainText("kWh/m²");
  // Click the visible label: the radio itself is a 1px transparent box under it.
  await page.locator("#map label", { hasText: "Total (GWh)" }).click();
  await expect(status).toContainText("GWh");
  await page.locator("#map").getByRole("button", { name: "Reset view" }).press("Enter");
  await expect(status).toHaveCount(0);
  await expect(search).toHaveValue("");
  await expect(search).toBeFocused();

  await search.fill("Schildersbuurt-Noord");
  await expect(status).toContainText("Schildersbuurt-Noord:");
  await search.fill("no-such-neighbourhood");
  await search.press("Enter");
  await expect(status).toHaveText("No matching neighbourhood.");
});
