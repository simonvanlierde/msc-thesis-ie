import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import scenarios from "../public/data/scenarios.json";
import temporal from "../public/data/temporal.json";
import { App } from "./App";

// The heavy views have their own tests; here they only need to mount.
vi.mock("./components/MapView", () => ({ MapView: () => null }));
vi.mock("./components/TemporalView", () => ({ TemporalView: () => null }));
vi.mock("./components/LcaView", () => ({ LcaView: () => null }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const bodies: Record<string, unknown> = { "scenarios.json": scenarios, "temporal.json": temporal };

it("shows only the error, with no section links, when the data fails; retry recovers", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  let online = false;
  vi.stubGlobal("fetch", (url: string) => {
    if (!online) return Promise.reject(new TypeError("Failed to fetch"));
    const name = url.split("/").pop() as string;
    return Promise.resolve(
      name in bodies
        ? ({ ok: true, status: 200, json: () => Promise.resolve(bodies[name]) } as Response)
        : ({ ok: false, status: 404 } as Response),
    );
  });
  render(<App />);
  const retry = await screen.findByRole("button", { name: "Try again" });
  expect(screen.getByRole("alert")).toHaveTextContent("The model results did not load");
  expect(screen.queryByRole("navigation", { name: "Sections" })).toBeNull();
  expect(screen.queryByRole("heading", { name: /choose the path/i })).toBeNull();

  online = true;
  retry.click();
  expect(await screen.findByRole("heading", { name: /choose the path/i })).toBeVisible();
  expect(screen.getByRole("navigation", { name: "Sections" })).toBeVisible();
  expect(screen.queryByRole("alert")).toBeNull();
});

it("renders when the link's #hash is not valid percent-encoding", async () => {
  vi.stubGlobal("fetch", (url: string) => {
    const name = url.split("/").pop() as string;
    return Promise.resolve(
      name in bodies
        ? ({ ok: true, status: 200, json: () => Promise.resolve(bodies[name]) } as Response)
        : ({ ok: false, status: 404 } as Response),
    );
  });
  window.history.replaceState(null, "", "/#100%");
  try {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /choose the path/i })).toBeVisible();
  } finally {
    window.history.replaceState(null, "", "/");
  }
});

it("shows a page-level fallback with links when the story fails to render", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const { SQ: _, ...rest } = scenarios.scenarios;
  const broken: Record<string, unknown> = {
    ...bodies,
    "scenarios.json": { ...scenarios, scenarios: rest },
  };
  vi.stubGlobal("fetch", (url: string) => {
    const name = url.split("/").pop() as string;
    return Promise.resolve(
      name in broken
        ? ({ ok: true, status: 200, json: () => Promise.resolve(broken[name]) } as Response)
        : ({ ok: false, status: 404 } as Response),
    );
  });
  render(<App />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not show the page");
  expect(screen.getByRole("link", { name: /thesis/i })).toBeVisible();
  expect(screen.getByRole("link", { name: /github/i })).toBeVisible();
});

/** Fetch stub over a name→body map; anything else 404s. */
const serve = (files: Record<string, unknown>) => (url: string) => {
  const name = url.split("/").pop() as string;
  return Promise.resolve(
    name in files
      ? ({ ok: true, status: 200, json: () => Promise.resolve(files[name]) } as Response)
      : ({ ok: false, status: 404 } as Response),
  );
};

it("ignores a stale failed load once a later load succeeds", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  // StrictMode runs the load effect twice: the first scenarios.json request fails late.
  let first = true;
  const ok = serve(bodies);
  vi.stubGlobal("fetch", (url: string) => {
    if (url.endsWith("scenarios.json") && first) {
      first = false;
      return new Promise((_, reject) => setTimeout(() => reject(new TypeError("late")), 50));
    }
    return ok(url);
  });
  render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
  expect(await screen.findByRole("heading", { name: /choose the path/i })).toBeVisible();
  await new Promise((r) => setTimeout(r, 100));
  expect(screen.queryByRole("alert")).toBeNull();
});

it("keeps the page up when the chosen scenario is missing from scenarios.json", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const { "2050_M": _, ...rest } = scenarios.scenarios;
  vi.stubGlobal("fetch", serve({ ...bodies, "scenarios.json": { ...scenarios, scenarios: rest } }));
  render(<App />);
  // Either the story or the page fallback, never a blank page.
  expect(await screen.findByText(/choose the path to 2050|could not show the page/i)).toBeVisible();
});

it("opens on the ?scenario= path and writes a new pick back, keeping other params and the #hash", async () => {
  vi.stubGlobal("fetch", serve(bodies));
  // jsdom has no scrollIntoView; the App calls it for the #hash once the data is in. A no-op
  // stub is safe to leave for later tests.
  Element.prototype.scrollIntoView = vi.fn();
  window.history.replaceState(null, "", "/?x=1&scenario=2050-h#detail");
  try {
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: /choose the path/i });
    const radio = (key: string) =>
      container.querySelector<HTMLInputElement>(`input[name="scenario"][value="${key}"]`);
    expect(radio("2050_H")).toBeChecked();
    expect(radio("2050_M")).not.toBeChecked();

    fireEvent.click(radio("2050_L") as HTMLInputElement);
    expect(radio("2050_L")).toBeChecked();
    expect(window.location.search).toBe("?x=1&scenario=2050-l");
    expect(window.location.hash).toBe("#detail");
  } finally {
    window.history.replaceState(null, "", "/");
  }
});
