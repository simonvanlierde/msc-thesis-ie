import { afterEach, describe, expect, it, vi } from "vitest";
import { loadDatasets } from "./data";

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

describe("loadDatasets", () => {
  it("loads the three datasets", async () => {
    stubFetch({
      "scenarios.json": { s: 1 },
      "temporal.json": { t: 1 },
      "cooling_by_buurt.geojson": { b: 1 },
    });
    await expect(loadDatasets()).resolves.toEqual({
      scenarios: { s: 1 },
      temporal: { t: 1 },
      buurten: { b: 1 },
    });
  });

  it("tolerates missing geodata but not missing scenarios", async () => {
    stubFetch({ "scenarios.json": { s: 1 }, "temporal.json": { t: 1 } });
    await expect(loadDatasets()).resolves.toMatchObject({ buurten: null });

    stubFetch({ "temporal.json": { t: 1 } });
    await expect(loadDatasets()).rejects.toThrow("scenarios.json: 404");
  });

  it("fails on a geodata server error rather than hiding it as absent", async () => {
    stubFetch({ "scenarios.json": {}, "temporal.json": {}, "cooling_by_buurt.geojson": 500 });
    await expect(loadDatasets()).rejects.toThrow("cooling_by_buurt.geojson: 500");
  });

  it("gives every request a timeout signal", async () => {
    const fetch = stubFetch({ "scenarios.json": {}, "temporal.json": {} });
    await loadDatasets();
    expect(fetch).toHaveBeenCalledTimes(3);
    for (const [, init] of fetch.mock.calls) expect(init?.signal).toBeInstanceOf(AbortSignal);
  });
});
