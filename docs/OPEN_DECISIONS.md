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

- [ ] **Limits and actions.** Only the 0.5 m flood depth is agreed. Every action is `warn`, so by default no
  risk removes land. The table in section 5.4 of the guide shows what each rule would remove. To agree: which
  rules exclude, and their limits.
- [ ] **`blank = 0` on the flood and fire layers.** Where the source has no data the layer reads 0 (no flood),
  so those rules are never unknown. That suits the risk screen. The flood variable of the opportunity classes
  needs "no data = not assessed", so the same layer cannot serve both as it is.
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

## 3. Opportunity classes and priority (next step)

- [ ] **Rules that exist only as text.** `method/priority/classifications/rules.json` holds poverty, erosion,
  water stress and chronic food insecurity. Drought, heat, flood, biodiversity (the larger of two classes),
  carbon and acute food insecurity are approved in research notes only, and every rule is marked
  `runtime_ready = false`. Until they are in `rules.json`, the runtime has to copy them, with a reference.
- [ ] **Pull requests in RuralScan/method that are not in `main` yet** (8 December): #153 (soil carbon),
  #154 (flood classes) and #155 (heat classes).
- [ ] **What the evaluator accepts.** `priority.py` takes three upper-inclusive limits or terciles. Several
  approved rules need more: classes that are categories (water stress, IPC phase), lower-inclusive limits
  (heat), no "none" class (poverty, carbon), the larger of two classes (biodiversity).
- [ ] **Flood: what counts as "confirmed dry".** In the Haiti test window no cell was confirmed dry, so
  everything without water was "not assessed".
- [ ] **From pixels to one class per cell.** Classify at the layer's own resolution and then take the largest
  share, or classify the cell average?
- [ ] **Weights and the hotspot threshold.** The method gives no default weights; the user chooses both. Is a
  preset needed for the first view?
- [ ] **CRITIC twice.** `priority.critic_weights` and `critic.py` do the same job for different inputs.
- [ ] **Data not available yet:** KBA polygons (access), IPC geometry for Haiti, how soil and woody carbon
  combine, which erosion source (100 m cropland only, or 25 km).
- [ ] **Names:** `food_insecurity` and the component layers (soil carbon, woody carbon, BII, distance to a
  KBA) are not in VONT.

## 4. Bringing it into `main`

- [ ] **One pull request or three.** `feat/integrated-pipeline` holds the suitability work, project risk
  (pull request #15) and the priority evaluator (pull request #11), merged, plus the opportunity space.
- [ ] **Windows.** `.gitattributes` keeps `priority_contract.json` byte-exact (its checksum failed on a
  Windows checkout). `test_symlink_rejected` fails on Windows without the privilege to create symlinks.
- [ ] **Changes outside the opportunity space, to confirm:** the audit test no longer assumes a single
  family in the evidence checkout; the synthetic hazard layers have ranges that flag part of the area; the
  classes of section 3.12 of the guide are now the four of the method (they were five).
- [ ] **Licences before sharing outputs:** BII and IPC are non-commercial; KBA restricts derived products.
