# nbs-ruralscan-runtime

Runtime for **NbS Rural Scan**. It reads the generated T4 developer package published by
[CIAT/nbs_ruralscan](https://github.com/CIAT/nbs_ruralscan) (methodology and evidence live
there) and turns it into spatial results. This repository holds no methodology.

Current scope: the approved **planted-silvoarable first pass** (agroforestry): slope 50%,
soil organic carbon 25%, pH 25%, plus a host gate and a legal-exclusion mask. It is a
partial terrain-and-soil index, not complete agroforestry suitability.

## Quickstart

```bash
uv sync                                            # .venv with the runtime and dev tools
uv run python scripts/sync_upstream.py --check     # pinned CIAT files are intact
uv run pytest                                      # CIAT's 40 + 6 cases, plus our own checks
uv run ruff check .                                # lint (optional type check: uv run ty check)
```

Notebooks: select `.venv` as the kernel (VS Code), or start Jupyter with `uv run --with jupyter jupyter lab`.

```python
from pathlib import Path
from nbs_runtime.plan import plan

p = plan(Path("config/runs/agroforestry_planted_first_pass.toml"))
print(p.package_version, p.package_ref[:8])
print(*p.holds, sep="\n")      # open decisions that block a run
```

The notebook `notebooks/01_agroforestry.ipynb` has one parameters cell (AOI, grid, decisions, simulation
settings, data source). It builds the run configuration, prints what is on hold, loads the layers (Earth Engine, or
synthetic data to test the pipeline), computes CIAT's partial terrain-and-soil index, runs the ordinal simulation,
compares both on maps and saves everything with a manifest to `runs/<fingerprint>/`.

Earth Engine: `uv sync --extra gee --extra viz` and authenticate once. The notebook works on a 250 m grid, has an
optional quick check (section 3a) that pulls a small box and maps each layer, and saves every extracted layer in
`cache/layers/` so Earth Engine is called once. See `docs/DESIGN.md` for why 250 m.

`notebooks/02_variable_audit.ipynb` looks at the variables of an area one by one, in four groups (Climate variables, Soil, Terrain and
land, Project risk): a map, a histogram, the range, the share with no data, and a CHECK line when something looks wrong. It reads the
Hugging Face dataset (a local copy first, then only the window over the area) and Earth Engine. Install what it needs with
`uv sync --extra audit`; the notebook tells you if something is missing in the Python it runs in.


## Files from the evidence repository

`config/evidence.toml` lists what the runtime reads from
[RuralScan/evidence](https://github.com/RuralScan/evidence) and at which commit. Fetch them once
after cloning, and again after changing that file:

```bash
uv run python scripts/pull_evidence.py     # into ./evidence, which git ignores
```

The files keep the paths they have in the evidence repository, for example
`evidence/t4/curves/agroforestry/cross_family/slope.json`.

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

## How it connects to CIAT

`upstream/` holds a read-only, hash-verified copy of one immutable package version
(about 0.7 MB). `upstream/PIN.json` records the CIAT commit and file hashes. To adopt a
newer package see [docs/DESIGN.md](docs/DESIGN.md#updating-from-ciat).

## Rules (from the CIAT handoff)

- Never edit `upstream/`; report contract gaps to CIAT instead of fixing values here.
- Unknown is never zero. Masks carry no weight. No per-pixel weight renormalisation.
- Operational factors (roads, market, tenure) stay outside the suitability score.
- Record the package pin, function fingerprints and decision references with every run.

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
