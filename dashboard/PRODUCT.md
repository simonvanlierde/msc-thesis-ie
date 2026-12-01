# Product

## What it is

A public, single-page dashboard for the results of an MSc Industrial Ecology thesis (Leiden
University and TU Delft): the cooling demand of The Hague's building stock and the life-cycle
climate impact of meeting it. It is a static site, built from the committed JSON in
`public/data/`.

## Who it is for

- Thesis readers, supervisors and examiners who want to check a number.
- Policy and energy-sector readers who open one link and want the main finding without the thesis.

## What it says

Offices fill about 11% of the floor area but drive about 79% of cooling-related greenhouse-gas
emissions. The page opens on that fact, then asks the reader to choose a path to 2050 and shows
what the choice costs the climate.

## Principles

- Research identity first: the opening is factual, every number traces to the model, and caveats
  stay visible.
- Say each fact once. Repetition between hero, charts and captions is cut, not the facts.
- Nothing is only a chart or only on hover: every chart and the map has a data table.
- Accessible by default: keyboard use, and axe (every WCAG 2.2 A and AA issue) runs in CI in
  light and dark, in forced colours and at 320 by 256 px. There has been no manual audit.
- No tracking, no font CDN, no API keys. Map tiles come from CARTO (basemaps.cartocdn.com), the
  only third-party request.

## Not in scope

Resource depletion (the thesis assessed it; this page tracks climate only), live data, user
accounts.
