import { expect, test } from "@playwright/test";
import { mountDetailViews } from "./helpers";

test("the open dashboard follows the OS until the reader chooses a theme", async ({ page }) => {
  const root = page.locator("html");
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/");
  await expect(root).toHaveAttribute("data-theme", "light");
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(root).toHaveAttribute("data-theme", "dark");

  await page.getByRole("button", { name: "Switch to light theme" }).click();
  await page.emulateMedia({ colorScheme: "light" });
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(root).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(root).toHaveAttribute("data-theme", "light");
});

test("a theme change cancels an obsolete initial map style", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  let releaseLight!: () => void;
  const lightGate = new Promise<void>((resolve) => {
    releaseLight = resolve;
  });
  let requestedLight!: () => void;
  const lightPending = new Promise<void>((resolve) => {
    requestedLight = resolve;
  });
  const style = (color: string) => ({
    version: 8,
    sources: {
      fixture: {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
        attribution: "Map fixture attribution",
      },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": color } },
      { id: "fixture", type: "fill", source: "fixture" },
    ],
  });
  await page.route("**/gl/positron-gl-style/style.json", async (route) => {
    requestedLight();
    await lightGate;
    await route.fulfill({ json: style("#ffffff") });
  });
  await page.route("**/gl/dark-matter-gl-style/style.json", (route) =>
    route.fulfill({ json: style("#000000") }),
  );
  await page.goto("/");
  // The basemap style is only requested once the map nears the viewport.
  await mountDetailViews(page);
  await page.locator("#map").scrollIntoViewIfNeeded();
  await lightPending;
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  releaseLight();
  const canvas = page.locator("#map canvas");
  await expect(canvas).toBeAttached();
  const background = () =>
    canvas.evaluate((element: HTMLCanvasElement) => {
      const copy = document.createElement("canvas");
      copy.width = element.width;
      copy.height = element.height;
      const context = copy.getContext("2d");
      if (!context) throw new Error("2D canvas is unavailable");
      context.drawImage(element, 0, 0);
      return Array.from(context.getImageData(2, 2, 1, 1).data).slice(0, 3);
    });
  await expect.poll(background).toEqual([0, 0, 0]);
  await expect(page.locator("#map .maplibregl-ctrl-attrib-inner")).toContainText(
    "Map fixture attribution",
  );
  const initialCanvas = await canvas.elementHandle();
  await page.getByRole("button", { name: "Switch to light theme" }).click();
  await expect.poll(background).toEqual([255, 255, 255]);
  expect(await canvas.evaluate((element, original) => element === original, initialCanvas)).toBe(
    true,
  );
});

test("the map code and basemap load only when the map nears the viewport", async ({ page }) => {
  const carto: string[] = [];
  const mapChunks: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.hostname.endsWith(".cartocdn.com")) carto.push(request.url());
    if (url.pathname.includes("/assets/MapView-")) mapChunks.push(request.url());
  });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /choose the path to 2050/i })).toBeVisible();
  await page.waitForTimeout(1000);
  expect(mapChunks).toEqual([]);
  expect(carto).toEqual([]);
  await expect(page.locator("#map")).toHaveCount(0);
  await mountDetailViews(page);
  await expect(page.locator("#map canvas")).toBeAttached();
  await expect.poll(() => carto.length).toBeGreaterThan(0);
  expect(mapChunks.length).toBeGreaterThan(0);
});
