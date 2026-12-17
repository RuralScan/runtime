# Design

## Boundary

| | Evidence repository (RuralScan/evidence) | this repository |
|---|---|---|
| Owns | Literature, registers, T4 and the curves (`t4/curves.py` and the skills) | Roles, datasets, the index, sensitivity, outputs |
| Changes curve values? | Yes, by rebuilding them | Never |
| Delivers | `t4/curves/<nbs>/<family>/<variable>.json` (+ `gates.json`) | Maps, rasters and a manifest per run |

The runtime reads the curves at the commit pinned in `config/evidence.toml`; `scripts/pull_evidence.py` fetches
them into `./evidence/` (ignored by git). `plan()` holds a run when the checkout is missing or at another commit.

A curve file:

```json
{
  "practice": "agroforestry", "family": "cross_family", "variable": "slope", "unit": "percent",
  "shape": "linear", "x": [2.5, 4.0, ...], "score": [1.0, 0.985, ...], "low": [...], "high": [...],
  "valid_range": ["none", 35.0], "limiting": true, "weight": null, "pct_of_papers": 31, "papers": [...]
}
```

`recipes.py` validates every file: `x` strictly increasing, one score per node, scores in 0-1, `low <= score <= high`
when a band is given, `weight` a number or null (not a list), `valid_range` numbers, `"none"` or null, and the file
sitting in the folder its `practice` and `family` name. A flat curve (score 1, a hard limit with no optimum, one node per limit) gets the role
"limit only": it rules land out and enters neither L nor M. `gates.json` is not a curve and is skipped. A file named
`<variable>__<suffix>.json` is a second curve for the same variable (`slope__degrees.json`); the one in the data's
unit is used. The evidence commit and the SHA-256 of each file are recorded in every run manifest.

The evidence's `limiting: true` means "this curve has a hard limit". It is kept as `Recipe.hard_limit` and is not
the limiting role, which comes from `config/roles.toml`.

## The index (approach 3)

```
S = L · G · M
L = min(z_j, j limiting)               no weights
G = 1 eligible land cover, 0 not       NaN where land cover is unknown
M = Σ w_j z_j, j modulating            recipe weights renormalised among the modulating variables
z_j = f_j(x_j)                         linear between the recipe's nodes
```

- **Roles** come from `config/roles.toml`, following the methodology's rule: what a project cannot change
  (climate) is limiting, what it can manage (soil, terrain, vegetation) is modulating. A limiting variable's
  recipe weight is ignored and `plan()` says so.
- **A curve without a role** is left out of the run, with a warning: `config/roles.toml` decides which of the
  evidence's curves enter the index.
- **Weights.** `weights = "recipe"` needs a weight in every modulating curve, and `plan()` holds the run when one
  is missing; `"equal"` gives each modulating variable the same weight; `"critic"` computes them from the data
  (`critic.py`, Diakoulaki et al. 1995): C_j = sd_j x sum_k (1 - r_jk) over the modulating scores of the cells that
  get a score, w_j = C_j / sum C. The scores are already 0-1 and point the same way, so they are not stretched
  again. CRITIC measures variation and disagreement in this area, not importance: the weights change with the
  area, the eligible classes and the hard limits, a score that barely varies gets almost no weight, and a
  near-duplicate is not merged (RuralScan/method, `critic-assessment-2026-11-24.md`, keeps it diagnostic for the
  T2/T5 priorities). With fewer than two varying scores no weights are invented: equal weights are used and the
  result says so. The leave-one-out test keeps the CRITIC weights of the base map, renormalised.
- **Beyond the nodes** (`outside`):
  - `"evidence"` (default) follows the evidence repository (`t4/README.md`): a value past a number in
    `valid_range` (a hard limit) makes the cell unsuitable whatever the other curves score (`HARD_LIMIT`, S = 0);
    anywhere else beyond the nodes the end score is held (`"none"` and null bounds).
  - `"unknown"`: a value beyond the first or last node has no evidence: the cell is `OUTSIDE_EVIDENCE` (not
    evaluated), and no hard limit is applied.
  - `"clamp"`: the end score is held everywhere, hard limits included. Labelled when used.
- **Unknown is never zero.** No data in any input, or unknown land cover, gives `NO_DATA`. Weights are never
  renormalised per pixel.
- **Families.** Each `<nbs>/<family>` folder is computed on its own. `aggregate_families` summarises several
  families per cell (mean with failing families counted as 0, breadth, quality), as the worked example does for
  species. The rule for one layer per practice is still to be agreed.

Pixel states, by precedence: `OUTSIDE_AOI` (outside the study area, only when `inside` is given; left out of every
count and of the CRITIC sample), `NOT_ELIGIBLE`, `HARD_LIMIT`, `NO_DATA`, `OUTSIDE_EVIDENCE`, `SCORED`. `Result` keeps L, G, M, every z and which limiting variable sets L, so any cell can be
explained step by step (`workflow.explain_pixel`).

**Classes.** Score 0 is its own class; positive scores are split into quintiles over the scored area (3 classes when
ties make quintiles inseparable, said in a note). Fixed limits can be passed instead. The absolute minimum, median
and maximum are always reported next to the classes.

## Sensitivity

Three tests that need nothing beyond the curves (pixels past a hard limit are left out of the comparisons: no
weight can move them):

1. **Equal weights**: the methodology's benchmark.
2. **Dirichlet**: draws of the modulating weights from Dirichlet(concentration × recipe weights). Per cell: median,
   5-95% range, probability of being in the top quintile. A cell in the top quintile in at least 80% of the draws
   is a robust hotspot. Only M changes, so L and G stay fixed and the draws are a matrix product; draw-level
   statistics use a sample of the scored cells.
3. **Leave one out**: the map without each variable in turn (weights renormalised), compared on the cells scored
   in both maps.

Recipe bands (`low`, `high`) are read and drawn when a recipe has them; the tests do not depend on them.

## Data

`config/variables.toml` is the catalog: source, band, dataset, unit, stored unit and scale, and how a variable is
derived (`variables.py` adds how it is shown). A curve is matched to its data by the variable id. The data is
converted to the curve's unit before scoring, only through an exact conversion listed in `units.py` (slope degrees
-> percent as tan x 100, soil carbon g/kg -> percent / 10, aridity x 10,000, annual mm); a pair with no conversion
is a hold.

- Earth Engine (`data/gee.py`): one image per variable, averaged to the grid in tiles that respect Earth Engine's
  memory limit. Slope is derived from the 30 m SRTM elevation before averaging; elevation is the mean of the 30 m
  values; NDVI is the median of one year of MODIS 16-day composites; land cover is the share of each WorldCover
  class in every cell.
- Files (`data/hf.py`): the Hugging Face dataset `dagudelo30/nbs-ruralscan-data` (WorldClim, aridity, HWSD, OSM
  roads), a local copy first, reading only the window over the area.
- Every Earth Engine layer is saved in a `LayerCache` (`cache/layers/<key>/`), keyed by the grid and the assets, so
  it is extracted once. Changing an asset or a parameter in the catalog gives a new key.

**Eligibility** (`eligibility.py`) reads the class shares: a cell is eligible when the eligible classes cover at
least `min_share` of it. Changing the classes never needs a new extraction. `mode = "skip"` treats every cell as
eligible, for a quick look, and is labelled. The eligible classes come from the evidence: each family's
`land_cover.json` lists the papers' included and excluded land-cover terms, `[land_cover.terms]` in `config/variables.toml`
maps each term to WorldCover classes (`eligibility.from_evidence`), and a class an excluded term names is never eligible. A run
file's `[eligibility] classes` overrides them; a family with no terms uses the default. The plan says which.

## Resolution

The grid is set per run. A finer grid than the coarsest input adds no information for that input (WorldClim is
1 km, MODIS NDVI 250 m). Earth Engine's cost is set by the fine pixels it reads (30 m slope, 10 m land cover), not by
the output resolution. `overview.py` summarises a fine result in coarse blocks (mean of scored cells; thin blocks
stay unknown); a block is never scored from an averaged input.

## Layout

```
config/evidence.toml  which evidence files, at which commit (scripts/pull_evidence.py -> evidence/)
config/variables.toml where each variable is read from, and its unit
config/roles.toml  limiting or modulating, per variable
config/runs/     one TOML per run
src/nbs_runtime/ recipes.py curves.py units.py suitability.py sensitivity.py   the index
                 eligibility.py plan.py runconfig.py workflow.py     what a run is and its steps
                 variables.py grid.py aoi.py overview.py viz.py audit.py
                 data/  variables_loader gee hf cache boundaries synthetic
scripts/         pull_evidence.py, demo_suitability.py (offline), check_gee.py (tiny-box check)
notebooks/       01_suitability (the workflow), 02_variable_audit (the variables)
tests/
```

## Open points

- The rule for going from families to one layer per practice (Pete).
- Weights for every modulating curve (the pinned evidence has none for slope and ndvi): until then
  `weights = "equal"`.
- Curves whose nodes cover little of the real range: soil organic carbon reaches 1 at 0.75 % (7.5 g/kg), so most
  soils score 1 and the variable barely discriminates.
- Roles for the curves left out (aridity, reference ET, bulk density, CEC, subsoil carbon and pH), and data for
  the ones not in `config/variables.toml`.
- The class gates in `gates.json` (land cover, drainage, texture...) are not read yet; G comes from WorldCover.
- Whether elevation, as a temperature proxy, should be limiting.
- Recipes and datasets for mangrove and forest restoration.
