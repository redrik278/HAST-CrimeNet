# Harmonized monthly data contract

The canonical file `data/processed/harmonized_monthly.csv` contains one row per:

`source × administrative_unit × month × crime_category`

## Required columns

| Column | Type | Meaning |
|---|---|---|
| `source` | string | `CrimeDataBD` or `DMP-CR` |
| `administrative_unit` | string | District, metropolitan unit, or verified aggregate |
| `month` | ISO date | First day of calendar month |
| `crime_category` | string | Harmonized category label |
| `count` | nonnegative number | Reported events during that month |
| `observed` | 0/1 | Whether a source observation was explicitly available |

## Optional contextual columns

`division`, `latitude`, `longitude`, `total_population`, `household`, `population_per_household`, `avg_temp`, `humidity`, `precip`, and `visibility`.

A missing source field remains missing and receives a missingness indicator. It must not be replaced with zero before training-only preprocessing.

## Temporal semantics

For a reference month `t`, all input variables must be known no later than the end of `t`. The target is the reported count and derived risk label for `t+1`. Split membership is assigned using the target month.
