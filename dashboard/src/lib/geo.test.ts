import { describe, expect, it } from "vitest";
import { bbox, findBuurt } from "./geo";
import type { BuurtCollection } from "./types";

const fc = (...geometries: unknown[]): BuurtCollection =>
  ({ type: "FeatureCollection", features: geometries.map((geometry) => ({ geometry })) }) as never;

describe("bbox", () => {
  it("spans a polygon's ring", () => {
    expect(
      bbox(
        fc({
          type: "Polygon",
          coordinates: [
            [
              [4.2, 52.0],
              [4.4, 52.1],
              [4.3, 52.2],
            ],
          ],
        }),
      ),
    ).toEqual([4.2, 52.0, 4.4, 52.2]);
  });

  it("spans every feature, at any nesting depth", () => {
    expect(
      bbox(
        fc(
          { type: "Polygon", coordinates: [[[4.3, 52.0]]] },
          {
            type: "MultiPolygon",
            coordinates: [[[[4.1, 51.9]]], [[[4.5, 52.3]]]],
          },
        ),
      ),
    ).toEqual([4.1, 51.9, 4.5, 52.3]);
  });
});

describe("findBuurt", () => {
  const buurten = ["Belgisch Park", "Duinoord", "Oud Scheveningen", "Scheveningen Haven"].map(
    (buurtnaam, i) => ({ properties: { buurtnaam, buurtcode: `BU${i}` } }),
  ) as never as BuurtCollection["features"];
  const name = (q: string, partial?: boolean) =>
    findBuurt(buurten, q, partial)?.properties.buurtnaam ?? null;

  it("matches a whole name in any case, trimmed", () => {
    expect(name("  duinoord ")).toBe("Duinoord");
  });
  it("takes a substring only when partial, and prefers an exact name", () => {
    expect(name("scheveningen")).toBeNull();
    expect(name("scheveningen", true)).toBe("Oud Scheveningen");
    expect(name("Scheveningen Haven", true)).toBe("Scheveningen Haven");
  });
  it("finds nothing for an empty query or an unknown name", () => {
    expect(name("   ", true)).toBeNull();
    expect(name("Atlantis", true)).toBeNull();
  });
});
