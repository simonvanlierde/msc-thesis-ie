# Dashboard links and data

Add `?scenario=` to a dashboard link to open a specific scenario.
For example, [open 2050 High](https://simonvanlierde.com/msc-thesis-ie/?scenario=2050-h).

| Value    | Scenario    |
| -------- | ----------- |
| `sq`     | Today       |
| `2030`   | 2030        |
| `2050-l` | 2050 Low    |
| `2050-m` | 2050 Medium |
| `2050-h` | 2050 High   |

Values are case-insensitive, and `_` works in place of `-` (`2050_H` opens 2050 High).
The dashboard opens 2050 Medium if the parameter is missing or unrecognised.
Choosing a scenario updates the URL so you can copy and share it.

The [dashboard data files](../dashboard/README.md#where-the-data-comes-from) contain the current model results.
For the original thesis dataset, use [Zenodo](https://doi.org/10.5281/zenodo.8344580).
