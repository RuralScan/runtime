# nbs-ruralscan-runtime

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051716.svg)](https://doi.org/10.5281/zenodo.25051716)

Runtime for **NbS Rural Scan**. It takes the suitability curves of the evidence repository (one file per
variable: a function, its valid range and, when given, a weight; see `config/evidence.toml`) and turns them into
suitability maps, with the uncertainty that comes with them. The methodology is approach 3 of the RuralScan MCDA methodology:

**S = L · G · M**

- **L**: the lowest score among the *limiting* variables (no weights): the most limiting factor rules.
- **G**: 1 where the land cover is one where the NbS can be implemented, 0 where not.
- **M**: the weighted sum of the *modulating* scores: the curves' weights renormalised among them
  (`weights = "recipe"`), equal weights (`"equal"`, the default while the curves lack weights), or weights computed
  from the data with CRITIC (`"critic"`: more weight to a score that varies more and disagrees with the others in
  this area; it describes the data, not importance).

Beyond the nodes of a curve (`outside = "evidence"`, the evidence repository's rule): past a hard limit in
`valid_range` the cell is unsuitable (S = 0); elsewhere the end score is held. `outside = "unknown"` leaves those
cells *not evaluated* instead. Missing data is never 0.

## Citation and archive

[All versions on Zenodo](https://doi.org/10.5281/zenodo.25051716) · [Archived release v0.0.1](https://doi.org/10.5281/zenodo.25051717) · [RuralScan Zenodo collection](https://zenodo.org/communities/ruralscan/)

The DOI badge identifies this repository across all archived versions. For reproducibility,
cite the specific version you used; the default branch may contain changes made after that release.

## Inputs

| What | Where | Who writes it |
|---|---|---|
| Curves: function (`x`, `score`, linear), `valid_range` and `weight` per variable | `evidence/runtime_inputs/t4/curves/<nbs>/<family>/<variable>.json`, fetched from [RuralScan/evidence](https://github.com/RuralScan/evidence) at the commit in `config/evidence.toml` | the evidence repository (`t4/curves.py` and the skills) |
| Role of each variable: `limiting` or `modulating` | `config/roles.toml` (default, with per-NbS overrides) | runtime |
| Datasets: where each variable is read from, unit, scale | `config/variables.toml` | runtime |
| A run: area, grid, eligible land cover, sensitivity | `config/runs/*.toml` (and the notebook's parameters cell) | user |

The runtime never changes a curve. A curve that does not validate, a modulating variable with no weight (with
`weights = "recipe"`) or a unit the runtime cannot convert blocks the run (`plan()` lists it). A curve whose variable
has no role in `config/roles.toml` or no table in `config/variables.toml` is left out with a warning.

## Quickstart

```bash
uv sync                                                   # runtime and dev tools
uv run python scripts/pull_evidence.py                    # the curves, into ./evidence (again after changing config/evidence.toml)
uv run python scripts/pull_method.py                      # the poverty values and income groups, into ./method (config/method.toml)
uv run pytest                                             # tests
uv run ruff check .                                       # lint
uv run python scripts/demo_suitability.py --png demo.png  # the whole index on synthetic layers, no Earth Engine
```

Notebooks: select `.venv` as the kernel (VS Code), or `uv run --with jupyter jupyter lab`.

- `notebooks/00_rural_scan_guide.ipynb` is the step-by-step guide, in plain English: every parameter with a
  worked example, the suitability workflow section by section (curves, gates, roles, eligibility, scores, the
  three weighting options including CRITIC, the index, classes and the sensitivity analysis explained in detail),
  then project risk (the rules and one flag per factor) and the opportunity space (the suitability classes
  kept, minus the cells an excluding rule flags, in km² by class and by admin unit). One notebook for every
  NbS: change `RUN_CONFIG`, `NBS` and `FAMILY`.
- `notebooks/01_suitability.ipynb` runs the whole workflow, one step per section: the evidence curves,
  plan, grid, inputs, scores, L, G, M and S, one pixel explained step by step, classes, sensitivity
  (equal weights, Dirichlet weights, leave one variable out) and the outputs (GeoTIFFs, arrays and a manifest
  in `runs/<nbs>-<family>-<fingerprint>-<source>/`). Set `DATA_SOURCE = "synthetic"` to try it offline.
- `notebooks/02_variable_audit.ipynb` looks at every catalog variable of an area one by one (map, histogram,
  range, share with no data, a CHECK line when something looks wrong) and says where each is used in the curves.

Earth Engine: `uv sync --extra gee --extra viz --extra geo` and authenticate once (the project id is read from
`EE_PROJECT` in `.env`). Every extracted layer is saved in `cache/layers/`, so Earth Engine is called once per
grid. `scripts/check_gee.py` loads every variable of a family on a tiny box first.

```python
from nbs_runtime.recipes import load_family
from nbs_runtime.suitability import compute, classify

fam = load_family("agroforestry", "cross_family")   # from ./evidence (scripts/pull_evidence.py)
result = compute(fam, layers, eligible, weights="equal", outside="evidence")   # layers in each curve's unit
classes = classify(result.S)
```

## Adding an NbS or a family

1. The curves are in the evidence repository under `t4/curves/<nbs>/<family>/`. Add that path to
   `config/evidence.toml` (or move its commit) and run `scripts/pull_evidence.py`.
2. Give every new variable a role in `config/roles.toml` (or an override under `[<nbs>]`).
3. Give every new variable a table in `config/variables.toml` (source, unit, scale).
4. `uv run pytest tests/test_recipes.py tests/test_variables.py` checks all three.
5. Run the notebook with `NBS` and `FAMILY` set.

## Rules

- Unknown is never zero: no data leaves a cell not evaluated. Only a hard limit of the evidence gives S = 0.
- Limiting variables carry no weight; modulating weights are never renormalised per pixel.
- Operational factors (roads, market, tenure) and opportunity variables stay outside the suitability score.
- Every run records the evidence commit, the curve hashes, the roles, the weights used and the configuration (`manifest.json`).

## Files from the evidence repository

`config/evidence.toml` lists what the runtime reads from
[RuralScan/evidence](https://github.com/RuralScan/evidence) and at which commit. Fetch them once
after cloning, and again after changing that file:

```bash
uv run python scripts/pull_evidence.py     # into ./evidence, which git ignores
```

The files keep the paths they have in the evidence repository, for example
`evidence/runtime_inputs/t4/curves/agroforestry/cross_family/slope.json`.

To read something new, add its path to the list and run the script. To update, change the commit.

## Using your own data

`config/variables.toml` says where each variable is read from. To use other data, change the
variable's table. Nothing else needs editing.

```toml
[annual_precipitation]
label = "Annual precipitation"               # the title shown for the variable
source = "/data/haiti/rainfall_2020.tif"    # a local file, or hf://, s3://, https://
dataset = "Haiti rainfall 2020"              # the name shown in reports and plots
unit = "mm/year"                             # the unit the variable ends up in

[accessibility_travel_time]
source = "gee:projects/malariaatlasproject/assets/accessibility/accessibility_to_cities/2015_v1_0"    # an Earth Engine asset
band = "accessibility"
```

If the data is stored in another unit, say so and give the conversion:
`stored_unit = "pH x 10"` with `scale = 0.1`. The comments at the top of the file list every key.

## Project risk

What could stop a project or damage it: floods, landslides, cyclones, heat, drought, fire, volcanoes,
conflict and protected areas. Each is a layer in `config/variables.toml`, and `config/project_risk.toml`
says what counts as risky and whether a flagged cell is excluded, kept with a warning, or ignored. Each
factor is flagged on its own; there is no combined score. `notebooks/0X_project_risk.ipynb` maps the
flags and how much land each rule takes.

## Opportunity space

The cells where the practice can be considered: those in the suitability classes the run keeps, minus the
cells flagged by a project-risk rule whose action is "exclude" (`src/nbs_runtime/space.py`). The run file
says which classes are kept (`[space] keep`) and can replace the action of a rule (`[project_risk] actions`);
the limits stay in `config/project_risk.toml`, shared by every run. Every cell gets one state: in, out (by
class, by suitability or by risk) or unknown (suitability not evaluated, or an excluding rule with no data
there). Unknown is never counted as in or as out. Sections 4 and 5 of the guide notebook map the flags and
the space and add up its area. What is still to be agreed is listed in `docs/OPEN_DECISIONS.md`.

### What is in the space

Nine variables describe the land of the space: drought, flooding, soil erosion, heat, poverty, food
insecurity, biodiversity, carbon and water stress. Each is put into four classes (none or very little, low,
medium, high) with the limits agreed in RuralScan/method, written in `config/opportunity.toml` together with
the layer each one reads (`src/nbs_runtime/opportunity.py`). The limits are applied to a layer's own pixels
where it has them, and a cell takes the most common class of its assessed part. A place without data, and a
variable whose data is not connected yet, are "not assessed", never "none". Today flooding, heat, poverty
and water stress have data; the other five say what they are waiting for. The poverty values and the income
group of each country come from the method repository at the commit of `config/method.toml`
(`scripts/pull_method.py` fetches them into `./method`). Sections 5.7 to 5.9 of the guide notebook show the
classes on the map and how much of the space is in each.

### Where to start

The priority of a cell is the weighted average of the class scores of its variables (none 0, low 0.33,
medium 0.66, high 1), with the weights the user gives in `[priority] weights` of the run file; a hotspot is
a cell of the space whose priority reaches `[priority] threshold` (`src/nbs_runtime/hotspots.py`). A cell
where a weighted variable is not assessed has no priority: it is unknown, never 0. Nothing is rescaled.
The sum is done by the method's evaluator (`priority.py`, below), which is handed the class numbers; a numpy
version of the same sum redraws the interactive panel of the guide notebook (section 5.11,
`src/nbs_runtime/panel.py`, needs `ipywidgets`: `uv sync --extra audit`). The panel changes the four choices
the method leaves to the user (the suitability classes of the space, the action of each risk rule, the
weights and the threshold) and gives the lines to paste in the notebook's parameters to keep them.

Contact: Diego Agudelo, d.agudelo@cgiar.org

## Accepted AI scientific effects

New T3/T6 scientific judgments are authored by AI and accepted in the
[RuralScan/evidence synthesis workflow](https://github.com/RuralScan/evidence/blob/main/workflows/synthesis/README.md).
Runtime does not infer direction, strength, confidence, context or weights. Use an
accepted-effects package with an independently trusted manifest hash:

```python
from pathlib import Path
from nbs_runtime.accepted_effects import AcceptedEffects

accepted = AcceptedEffects(Path("/path/to/accepted-effects"), manifest_sha256=TRUSTED_SHA256)
row = accepted.row("agroforestry", "T6", "accepted_record_id")
provenance = accepted.provenance("agroforestry", "T6", "accepted_record_id")
```

The reader checks package inventory, file hashes and exact accepted-row provenance.
It returns the selected record unchanged. Missing, withdrawn, held or stale records
cannot become runtime values, and there is no nearest-context or historical fallback.
Packages may contain only some cells: consumers must explicitly report missing accepted
outputs. Withdrawal provenance remains readable.
This reader supplies accepted scientific values to consumers; it does not add a new
geospatial calculation or perform fresh scientific synthesis.

## Problem classes and priority weights (T2/T5)

The separate [priority evaluator](docs/priority.md) applies explicit class rules and user weights to
aligned inputs, preserving unknown values and provenance. It includes a synthetic executable example
and CRITIC sensitivity diagnostics. It does not change the T4 suitability notebook or supply real
country calibrations.

## Licence

The code and documentation in this repository are released under the MIT licence, given in
[LICENSE](LICENSE). Copyright (c) 2026 International Center for Tropical Agriculture (CIAT).

Files pulled from [RuralScan/evidence](https://github.com/RuralScan/evidence) and
[RuralScan/method](https://github.com/RuralScan/method) keep the licences of those repositories;
the evidence records and compiled tables are under Creative Commons Attribution 4.0 International
(CC BY 4.0). Datasets fetched at run time keep the terms of their providers.
