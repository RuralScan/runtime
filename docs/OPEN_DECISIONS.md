# Open decisions

What the integrated pipeline (suitability, project risk, opportunity space) had to assume to run, and who
can settle it. Each item says what the code does today and where to change it. Tick an item when it is agreed.

## 1. Opportunity space

- [ ] **Limits of the suitability classes.** The method names four classes (low, moderate, high, very high)
  and gives no limits. Today they are quartiles of the positive scores of the study area, so "very high"
  means the best quarter of the land here, and an area with poor conditions everywhere still gets a space.
  Change: `edges` under `[space]` in the run file. To agree: fixed limits (the same for every NbS?), or
  quantiles and with which shares (the mock-up used 15 / 25 / 30 / 30 %).
- [ ] **Classes kept by default.** High and very high, as in the mock-up. Change: `keep` under `[space]`.
- [ ] **A candidate cell where an excluding rule has no data.** Today it is "unknown": not in the space and
  not out. The other reading is "not flagged, so in". Code: `space.build`.
- [ ] **What a run may change in a risk rule.** Today only the action (`[project_risk] actions`). The limits
  are in `config/project_risk.toml`, the same for every NbS. A flood matters differently to agroforestry and
  to a mangrove: are limits per practice needed?
- [ ] **Reason reported for a cell.** Suitability decides first. A cell in a class that is not kept is
  reported as "class not kept" even if a rule also flags it, and a cell with unknown suitability stays
  unknown even if a rule flags it.
- [ ] **Areas.** Two are reported: the area of the cells in the space, and the eligible area (cell area times
  the share of eligible land cover). Which one goes in the scorecard?

## 2. Project risk

- [x] **Limits and actions.** Set by the project (Brayden Youngberg, 2026-12). Every action is `warn`, so by
  default no risk removes land. The table in section 5.4 of the guide shows what each rule would remove.
- [ ] **`blank = 0` on the flood and fire layers.** Where the source has no data the layer reads 0 (no flood),
  so those rules are never unknown. That suits the risk screen. The opportunity classes read their own
  flood layer and leave everything under 0.09 m not assessed, so "no data" is never called dry there.
- [ ] **Two meanings for `drought_hazard` and `heat_stress_hazard`.** In `config/variables.toml` they are the
  risk layers (rain in a 1-in-10 dry year from CHIRPS; days over 35 °C). The opportunity classes use the same
  names for other measures (share of years with crop stress from FAO ASI; days over 35 °C with other limits).
  They need separate ids, or one agreed measure.
- [ ] **Missing days in `days_above`.** A day without data counts as "not hot".
- [ ] **The land.** `0X_project_risk.ipynb` takes the cells where `landslide_hazard` has data as the land.
  The guide uses the study area instead; with a box as AOI the sea counts as "not flagged" for the layers with
  `blank = 0`. To agree: one land mask for every step.
- [ ] **Names missing from VONT:** `coastal_flood_hazard`, `landslide_hazard`, `volcano_hazard`.
- [ ] **`0X_project_risk.ipynb`.** Keep it as a stand-alone check, or retire it now that the guide has the
  same maps in section 4?
- [ ] **Unknown on the flag maps.** `viz.plot_flags` now draws "no data" in dark grey; it was almost the same
  grey as "not flagged".

## 3. Opportunity variables

Four of the nine have data and are classified: flooding, heat, poverty and water stress. The rules are in
`config/opportunity.toml`, each with the record of its decision in RuralScan/method.

- [ ] **One class per cell.** The limits are applied to a layer's own pixels, and the cell takes the most
  common class of its assessed part; a tie goes to the higher class. A cell needs `min_share` of its area
  assessed: 0.5 by default, 0.1 for flooding (a flood rarely covers half of a 1 km cell). Other readings: the
  highest class that covers a minimum share, or keep the shares and never reduce them to one class. Code:
  `opportunity.cell_classes`.
- [ ] **Flooding reads its own layer**, `flood_hazard_land`: the flood map of the project-risk rule without
  the pixels flagged as permanent water or as spurious depths, as the decision asks. The part of a cell under
  0.09 m is left not assessed, so no cell is ever "none". The name is not in VONT. Should the project-risk
  layer leave permanent water out too?
- [ ] **Heat.** The classes are approved in method pull request #155, which is not in `main`. The layer
  counts a day without data as not hot, so "none" is not checked against a complete record.
- [ ] **Poverty.** The values are read from `reference_samples.csv` of the method files (the same numbers as
  the atlas workbook, which would need an Excel reader) and joined by `geo_code` to the atlas's own area
  outlines. The limits follow the income group of the country, which the run names (`[opportunity] country`)
  unless its AOI is an official boundary. With a box that crosses a border, the neighbour's areas get this
  country's limits. Is that table meant to be read this way?
- [ ] **Rules written in two places.** `rules.json` holds poverty, erosion, water stress and chronic food
  insecurity; drought, heat, flood, biodiversity, carbon and acute food insecurity are approved in research
  notes only. All nine are copied into `config/opportunity.toml`, and a test compares the copies with
  `rules.json` where it has them. Every rule is still `runtime_ready = false`, so results are provisional.
- [ ] **Three variables without data.** (Drought now reads FAO's historic drought frequency, the World Bank's
  copy. Soil erosion reads a Haiti cut of GloSEM 1.3, cropland only, with limits of 20, 50 and 100 t/ha a year
  set by the project, since the approved 1, 3 and 5 put 97 % of Haiti's cropland in high.) Food insecurity: the IPC outlines of Haiti are incomplete. Biodiversity: the Key Biodiversity
  Area outlines are not available. Carbon: the soil and woody layers are not connected, their combination
  is a proposal, and method pull request #153 is not in `main`. Who connects each one?
- [ ] **Names.** `food_insecurity` is not in VONT. The catalog has a fifth group, "Opportunity space", with
  `rural_poverty` and `water_stress`.
- [ ] **Method files in CI.** They are pinned in `config/method.toml` and fetched by `scripts/pull_method.py`.
  CI does not fetch them, so the test that compares limits with `rules.json` is skipped there.

## 4. Priority and hotspots

- [ ] **How the evaluator is used.** `priority.py` takes three upper-inclusive limits or terciles, and several
  approved rules need more (categories, lower-inclusive limits, no "none" class, the larger of two classes).
  So the runtime classifies, and hands the evaluator the class numbers 0 to 3 with a rule that leaves them as
  they are (`hotspots.evaluate`). Is that an accepted use of the evaluator?
- [x] **Weights.** Decided (evidence#199): without any in the run file, they start from T6's 0-3 weights for the
  practice, which the user can copy into the run file and edit; a variable assessed on less than half
  of the space starts at 0 (`hotspots.default_weights`).
- [ ] **Flooding can hardly be weighted.** It is assessed only where the land floods (about 7 % of the space
  in Haiti), because dry land cannot be confirmed. A cell where a weighted variable is not assessed has no
  priority, so a weight on flooding leaves most of the space unknown. Should land inside the flood model's
  domain with no modelled depth count as "none"?
- [ ] **The hotspot threshold.** 0.66 ("medium on average") is a starting value. Nothing is rescaled, so an
  area where nothing is high may have no hotspots.
- [ ] **One measure for carbon.** If only the soil layer is connected, can it stand for carbon on its own?
- [ ] **CRITIC twice.** `priority.critic_weights` and `critic.py` do the same job for different inputs.
- [ ] **The interactive panel** (section 5.11 of the guide) needs `ipywidgets`, now in the `audit` extra and
  in `uv.lock`. It is not kept in a saved copy of the notebook.

## 5. Bringing it into `main`

- [ ] **One pull request or three.** `feat/integrated-pipeline` holds the suitability work, project risk
  (pull request #15) and the priority evaluator (pull request #11), merged, plus the opportunity space and
  its variables.
- [ ] **Windows.** `.gitattributes` keeps `priority_contract.json` byte-exact (its checksum failed on a
  Windows checkout). `test_symlink_rejected` fails on Windows without the privilege to create symlinks.
- [ ] **Changes outside the opportunity space, to confirm:** the audit test no longer assumes a single
  family in the evidence checkout; the synthetic hazard layers have ranges that flag part of the area; the
  classes of section 3.12 of the guide are now the four of the method (they were five).
- [ ] **The layer cache.** Adding an Earth Engine variable to the catalog starts a new cache folder.
  `LayerCache.adopt` now brings in the layers of the older folders that are still defined the same way, so
  they are not downloaded again.
- [ ] **Licences before sharing outputs:** BII and IPC are non-commercial; KBA restricts derived products.
