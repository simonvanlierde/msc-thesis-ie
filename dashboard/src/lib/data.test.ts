import { afterEach, describe, expect, it, vi } from "vitest";
import { loadBuurten, loadScenarios, loadTemporal } from "./data";

/** Fetch stub: a name→body map; a number body is that HTTP status; anything else 404s. */
function stubFetch(bodies: Record<string, unknown>) {
  const fetch = vi.fn((url: string, _init?: RequestInit) => {
    const name = url.split("/").pop() as string;
    const body = bodies[name];
    if (!(name in bodies)) return Promise.resolve({ ok: false, status: 404 } as Response);
    if (typeof body === "number") return Promise.resolve({ ok: false, status: body } as Response);
    return Promise.resolve({
      ok: true,
      status: 200,
      json: () => Promise.resolve(body),
    } as Response);
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

afterEach(() => vi.unstubAllGlobals());

describe("dataset loaders", () => {
  it("load their own file", async () => {
    stubFetch({
      "scenarios.json": { s: 1 },
      "temporal.json": { t: 1 },
      "cooling_by_buurt.geojson": { b: 1 },
    });
    await expect(loadScenarios()).resolves.toEqual({ s: 1 });
    await expect(loadTemporal()).resolves.toEqual({ t: 1 });
    await expect(loadBuurten()).resolves.toEqual({ b: 1 });
  });

  it.each([404, 500])("throw on HTTP %i rather than hiding it as absent", async (status) => {
    stubFetch({ "cooling_by_buurt.geojson": status });
    await expect(loadBuurten()).rejects.toThrow(`cooling_by_buurt.geojson: ${status}`);
  });

  it("give every request a timeout signal", async () => {
    const fetch = stubFetch({
      "scenarios.json": {},
      "temporal.json": {},
      "cooling_by_buurt.geojson": {},
    });
    await Promise.all([loadScenarios(), loadTemporal(), loadBuurten()]);
    expect(fetch).toHaveBeenCalledTimes(3);
    for (const [, init] of fetch.mock.calls) expect(init?.signal).toBeInstanceOf(AbortSignal);
  });
});
