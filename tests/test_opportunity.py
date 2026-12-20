"""The nine opportunity variables: their rules, the class of a value, the class of a cell."""
import json
from pathlib import Path

import numpy as np
import pytest

from nbs_runtime import opportunity as opp
from nbs_runtime import priority, space
from nbs_runtime.data import gee
from nbs_runtime.data import variables_loader as loader
from nbs_runtime.data.synthetic import synthetic_variable
from nbs_runtime.data.variables_loader import LoadContext, VariableData
from nbs_runtime.grid import Grid
from nbs_runtime.opportunity import HIGH, LOW, MEDIUM, NONE, NOT_ASSESSED
from nbs_runtime.plan import plan
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.suitability import SCORED, Classes
from nbs_runtime.variables import BY_ID

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "runs" / "agroforestry_cross_family.toml"
GRID = Grid.from_bbox((-72.6, 18.3, -72.0, 18.8), 2000)
NAN = np.nan
requires_method = pytest.mark.skipif(not (opp.METHOD_DIR / "priority" / "classifications" / "rules.json").exists(),
                                     reason="needs the method files (uv run python scripts/pull_method.py)")


@pytest.fixture
def method(tmp_path):
    """A method checkout with only the income groups of three countries."""
    folder = tmp_path / "priority" / "classifications"
    folder.mkdir(parents=True)
    (folder / "country_groups.csv").write_text("country_code,income_group\nHTI,LMC\nETH,LIC\nUSA,HIC\n")
    return tmp_path


@pytest.fixture
def rules(method):
    return opp.read_rules("HTI", method_dir=method)


def write(tmp_path, text):
    path = tmp_path / "opportunity.toml"
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ the rules file

def test_the_nine_variables_of_the_method_are_there(rules):
    assert list(rules) == ["drought_hazard", "flood_hazard", "soil_erosion_risk", "heat_stress_hazard", "rural_poverty",
                           "food_insecurity", "biodiversity_priority", "carbon_sequestration_potential", "water_stress",
                           "coastal_flood_hazard", "wind_cyclone_hazard"]
    assert {v for v, r in rules.items() if r.ready} == {"flood_hazard", "heat_stress_hazard", "rural_poverty",
                                                       "water_stress", "coastal_flood_hazard", "wind_cyclone_hazard"}
    for r in rules.values():
        assert r.label and r.measure and r.status and r.decision          # each says where its rule stands
        assert r.ready or r.missing                                        # and, without data, why


def test_the_poverty_limits_follow_the_income_group_of_the_country(method):
    assert opp.read_rules("HTI", method_dir=method)["rural_poverty"].limits[1:] == ((">", 5.916666666666663),
                                                                                    (">", 39.486666666666665))
    assert opp.read_rules("eth", method_dir=method)["rural_poverty"].limits[1:] == ((">", 40.86),
                                                                                    (">", 67.17333333333333))
    for country, why in ((None, "does not name the country"), ("USA", "no limits are agreed"), ("XXX", "no income group")):
        rule = opp.read_rules(country, method_dir=method)["rural_poverty"]
        assert not rule.ready and why in rule.missing
    missing = opp.read_rules("HTI", method_dir=method / "nowhere")["rural_poverty"].missing
    assert "pull_method.py" in missing


def test_class_numbers_are_those_of_the_priority_contract():
    policy, _ = priority.contract()
    assert policy["class_order"] == list(opp.CLASS_NAMES)                  # so class 2 scores as "medium" there
    assert [opp.LABELS[c] for c in (NONE, LOW, MEDIUM, HIGH)] == ["none or very little", "low", "medium", "high"]


@pytest.mark.parametrize("text, why", [
    ('[x]\nlayer = "flood_hazard"\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"\ncolour = "red"', "unknown keys"),
    ('[x]\nlayer = "flood_hazard"\nlow = "more than 1"\nmedium = "> 3"\nhigh = "> 5"', "must be a limit"),
    ('[x]\nlayer = "flood_hazard"\nlow = "> 4"\nmedium = "> 3"\nhigh = "> 5"', "must not decrease"),
    ('[x]\nlayer = "floods"\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"', "not in config/variables.toml"),
    ('[x]\nlayer = ""\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"', "must say why"),
    ('[x]\nlayer = "flood_hazard"', "needs low, medium and high"),
    ('[x]\nlayer = "flood_hazard"\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"\nbelow_low = "zero"', "below_low"),
    ('[x]\nlayer = "flood_hazard"\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"\nmin_share = 0', "min_share"),
    ('[x]\nlayer = "flood_hazard"\nby = "region"\nlow = "> 1"\nmedium = "> 3"\nhigh = "> 5"', "income_group"),
])
def test_a_rule_that_cannot_be_read_is_an_error(tmp_path, text, why):
    with pytest.raises(ValueError, match=why):
        opp.read_rules(path=write(tmp_path, text))


def test_the_classes_are_described_in_words(rules):
    assert rules["heat_stress_hazard"].describe() == {
        "none": "up to 0 days a year", "low": "over 0 days a year", "medium": "from 14 days a year",
        "high": "from 28 days a year"}
    assert rules["flood_hazard"].describe()["none"] == "(no such class)"
    assert rules["water_stress"].describe()["high"] == "High, Extremely high, Arid and low water use"
    assert rules["biodiversity_priority"].words and not rules["biodiversity_priority"].describe()["low"]


# ------------------------------------------------------------------ the class of a value, as in the method's table

@pytest.mark.parametrize("variable, values, classes", [
    # heat: zero / over 0 and under 14 / from 14 and under 28 / from 28 days a year
    ("heat_stress_hazard", [0, 0.1, 13.99, 14, 27.9, 28, 200, NAN],
     [NONE, LOW, LOW, MEDIUM, MEDIUM, HIGH, HIGH, NOT_ASSESSED]),
    # flood: from 0.09 and under 1 m / from 1 and under 3 / from 3; shallower is not confirmed dry
    ("flood_hazard", [0, 0.05, 0.09, 0.99, 1, 2.9, 3, NAN],
     [NOT_ASSESSED, NOT_ASSESSED, LOW, LOW, MEDIUM, MEDIUM, HIGH, NOT_ASSESSED]),
    # erosion: 0-1 / over 1 to 3 / over 3 to 5 / over 5 t/ha a year
    ("soil_erosion_risk", [0, 1, 1.01, 3, 3.01, 5, 5.01, NAN],
     [NONE, NONE, LOW, LOW, MEDIUM, MEDIUM, HIGH, NOT_ASSESSED]),
    # drought: 0 % / over 0 to 10 / over 10 to 20 / over 20 % of the years
    ("drought_hazard", [0, 2.4, 10, 10.1, 20, 20.1], [NONE, LOW, LOW, MEDIUM, MEDIUM, HIGH]),
    # poverty in a lower-middle-income country: no "none"; a value on a limit stays in the lower class
    ("rural_poverty", [0, 5.916666666666663, 5.92, 39.486666666666665, 39.49, 71.44, NAN],
     [LOW, LOW, MEDIUM, MEDIUM, HIGH, HIGH, NOT_ASSESSED]),
    # water stress: Aqueduct categories; arid and low use (-1) is high, and no data (-9999) is not assessed
    ("water_stress", [0, 1, 2, 3, 4, -1, -9999, NAN],
     [NONE, LOW, MEDIUM, HIGH, HIGH, HIGH, NOT_ASSESSED, NOT_ASSESSED]),
    # food insecurity: IPC acute phase 1 / 2 / 3 / 4 and 5
    ("food_insecurity", [1, 2, 3, 4, 5, 0], [NONE, LOW, MEDIUM, HIGH, HIGH, NOT_ASSESSED]),
])
def test_values_get_the_class_of_the_method_table(rules, variable, values, classes):
    assert list(opp.classify_values(values, rules[variable])) == classes


def test_haiti_departments_get_the_classes_of_the_method_check(rules):
    # priority/research/2026-12-02-poverty-haiti-binding.md: nine departments high, Ouest medium
    values = [45.85, 64.74, 69.46, 57.31, 55.34, 71.44, 70.87, 26.07, 54.97, 50.87]
    assert list(opp.classify_values(values, rules["rural_poverty"])) == [HIGH] * 7 + [MEDIUM] + [HIGH] * 2


# ------------------------------------------------------------------ the class of a cell

def shares(*cells):
    """(4, 1, n) from one (none, low, medium, high) tuple per cell."""
    return np.array(cells, dtype=float).T[:, None, :]


def test_a_cell_gets_the_most_common_class_of_its_assessed_part():
    s = shares((0.6, 0.3, 0.1, 0), (0.2, 0.2, 0.5, 0.1), (0, 0.4, 0.4, 0.2), (0, 0.12, 0.03, 0), (0, 0.04, 0.01, 0),
               (NAN, NAN, NAN, NAN), (0, 0, 0, 0))
    assert list(opp.cell_classes(s, 0.5)[0]) == [NONE, MEDIUM, MEDIUM, NOT_ASSESSED, NOT_ASSESSED, NOT_ASSESSED,
                                                 NOT_ASSESSED]              # the third is a tie: the higher class
    assert list(opp.cell_classes(s, 0.1)[0, 3:5]) == [LOW, NOT_ASSESSED]    # 15 % assessed is enough, 5 % is not


def test_limits_applied_to_pixels_give_the_part_of_the_cell_in_each_class(rules, monkeypatch):
    # a flood map finer than the grid: 70 % of the cell under 0.09 m, 90 % under 1 m, 98 % under 3 m
    under = {0.09: 0.70, 1.0: 0.90, 3.0: 0.98}

    def fake(spec, ctx, *, above=None, below=None, curve=None):
        assert spec.id == "flood_hazard_land" and above is None       # "from 0.09" asks for the share under it
        return VariableData(spec, np.full(GRID.shape, under[below]), "test")

    monkeypatch.setattr(opp, "load_variable", fake)
    got = opp.classify({"flood_hazard": rules["flood_hazard"]}, LoadContext(GRID))["flood_hazard"]
    assert got.shares[:, 0, 0] == pytest.approx([0, 0.20, 0.08, 0.02])    # the part under 0.09 m is not assessed
    assert (got.classes == LOW).all()                                     # 30 % assessed (over 10 %), mostly low


def test_both_ways_of_classifying_agree_when_a_cell_is_one_pixel(rules):
    # synthetic layers have one value per cell, so shares from limits must give the class of that value
    ctx = LoadContext(GRID, synthetic=True, verbose=False, seed=7)
    got = opp.classify(rules, ctx)
    for variable in ("flood_hazard", "water_stress"):                     # limits with "from", and categories
        assert loader.keeps_its_pixels(BY_ID[rules[variable].layer])
        values = synthetic_variable(BY_ID[rules[variable].layer], GRID, 7)
        assert np.array_equal(got[variable].classes, opp.classify_values(values, rules[variable]))
        assert set(np.unique(got[variable].classes)) > {NOT_ASSESSED}
    assert not loader.keeps_its_pixels(BY_ID["heat_stress_hazard"]) and got["heat_stress_hazard"].notes


def test_a_variable_without_data_or_whose_layer_fails_is_not_assessed_and_says_why(rules, monkeypatch):
    def broken(spec, ctx, **limits):
        return VariableData(spec, None, error="EEException: quota")

    monkeypatch.setattr(opp, "load_variable", broken)
    got = opp.classify(rules, LoadContext(GRID))
    assert all((c.classes == NOT_ASSESSED).all() and not c.assessed for c in got.values())
    assert "not connected yet" in got["drought_hazard"].reason
    assert got["heat_stress_hazard"].reason == "its layer did not load: EEException: quota"


def test_cells_outside_the_study_area_are_not_assessed(rules):
    inside = np.ones(GRID.shape, dtype=bool)
    inside[:, :4] = False
    got = opp.classify(rules, LoadContext(GRID, synthetic=True, verbose=False), inside)["heat_stress_hazard"]
    assert (got.classes[:, :4] == NOT_ASSESSED).all() and (got.classes[:, 4:] != NOT_ASSESSED).any()


def test_areas_of_the_space_by_class_add_up(rules):
    got = opp.classify(rules, LoadContext(GRID, synthetic=True, verbose=False))
    classes = np.full(GRID.shape, 4)
    classes[:5] = 1
    s = space.build(np.full(GRID.shape, SCORED), Classes(classes, np.linspace(0, 1, 5), 4, {}), keep=(4,))
    rows = opp.areas(got, s, GRID)
    total = space.areas(s, GRID)["space"]["km2"]
    assert [r["variable"] for r in rows] == list(rules)
    for r in rows:
        assert r["space_km2"] == pytest.approx(total)
        assert sum(r["km2"].values()) + r["not_assessed_km2"] == pytest.approx(total)
        assert (r["assessed_share"] > 0.9) if r["variable"] in ("heat_stress_hazard", "water_stress") else True
    drought = rows[0]
    assert not drought["assessed"] and drought["assessed_share"] == 0 and "FAO" in drought["reason"]


# ------------------------------------------------------------------ the layers, the run and the plan

def test_the_water_stress_basins_are_drawn_at_their_own_size():
    spec = BY_ID["water_stress"]
    assert spec.derive == "polygon_value" in gee.IMAGE_STEPS and gee.native_m(spec) == 250
    assert spec.class_labels[-1] == "Arid and low water use" and spec.group == "Opportunity space"


def test_poverty_needs_the_method_files(monkeypatch, tmp_path):
    monkeypatch.setattr(gee, "REPO_ROOT", tmp_path)
    data = loader.load_variable(BY_ID["rural_poverty"], LoadContext(GRID))
    assert not data.ok and "pull_method.py" in data.error


def test_each_cell_gets_the_value_of_its_area(tmp_path):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    import zipfile

    from shapely import box

    from nbs_runtime.data import hf

    left, right, bottom, top = GRID.extent
    middle = (left + right) / 2
    areas = gpd.GeoDataFrame({"geo_code": ["A", "B", "C"]}, crs=4326, geometry=[
        box(left, bottom, middle, top), box(middle, (bottom + top) / 2, right, top), box(middle, bottom, right, (bottom + top) / 2)])
    areas.to_file(tmp_path / "ATLAS.shp")
    with zipfile.ZipFile(tmp_path / "ATLAS.ZIP", "w") as archive:           # upper case, as the atlas is published
        for part in tmp_path.glob("ATLAS.*"):
            if part.suffix != ".ZIP":
                archive.write(part, part.name)
    values, matched = hf.area_values_to_grid(f"/vsizip/{tmp_path.as_posix()}/ATLAS.ZIP/ATLAS.shp", "geo_code",
                                             {"A": 45.85, "B": 5.916666666666663}, GRID)
    assert matched == 2 and values.shape == GRID.shape
    assert values[0, 0] == 45.85 and values[0, -1] == 5.916666666666663     # exact: a limit value stays on its limit
    assert np.isnan(values[-1, -1])                                         # area C has no value: never filled in


def test_poverty_is_loaded_from_the_area_outlines_and_the_method_values(tmp_path, monkeypatch):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    from dataclasses import replace

    from shapely import box

    left, right, bottom, top = GRID.extent
    gpd.GeoDataFrame({"geo_code": ["HTI_1", "HTI_2"]}, crs=4326, geometry=[
        box(left, bottom, (left + right) / 2, top), box((left + right) / 2, bottom, right, top)]).to_file(tmp_path / "areas.gpkg")
    table = tmp_path / "method" / "priority" / "classifications" / "reference_samples.csv"
    table.parent.mkdir(parents=True)
    table.write_text("reference_sample_id,country_code,area_id,reference_year,value,survey_year\n"
                     "poverty_lmc,HTI,HTI_1,2024,26.07,2012\npoverty_lmc,HTI,HTI_2,2024,71.44,2012\n")
    monkeypatch.setattr(gee, "REPO_ROOT", tmp_path)
    spec = replace(BY_ID["rural_poverty"], path=str(tmp_path / "areas.gpkg"), params={
        "key": "geo_code", "values": "method/priority/classifications/reference_samples.csv"})
    data = loader.load_variable(spec, LoadContext(GRID))
    assert data.ok and data.origin == "local" and data.notes == ["2 areas with a value over this grid"]
    assert (data.values[:, 0] == 26.07).all() and (data.values[:, -1] == 71.44).all()
    over_limit = loader.load_variable(spec, LoadContext(GRID), above=39.486666666666665)      # asked for by a rule
    assert (over_limit.values[:, 0] == 0).all() and (over_limit.values[:, -1] == 1).all()


def test_the_run_names_the_country_or_takes_it_from_an_official_boundary():
    assert RunConfig.load(CFG).country() == "HTI"
    admin = RunConfig.from_dict({"aoi": {"kind": "admin", "admin_code": "KEN001", "admin_level": 1},
                                 "opportunity": {"country": "HTI"}})
    assert admin.country() == "KEN"                                     # the boundary says it; the name is not needed
    assert RunConfig.from_dict({"aoi": {"bbox": [0, 0, 1, 1]}}).country() == ""
    bad = RunConfig.from_dict({"aoi": {"bbox": [0, 0, 1, 1]}, "opportunity": {"country": "Haiti"}})
    assert any("three-letter" in problem for problem in bad.validate())


def test_the_plan_says_which_variables_are_not_assessed():
    warnings = " | ".join(plan(RunConfig.load(CFG)).warnings)
    assert "variables can be classified; not assessed in this run: Drought, Soil erosion" in warnings


def test_the_figure_of_the_classes_is_written(rules, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from nbs_runtime import viz

    got = opp.classify(rules, LoadContext(GRID, synthetic=True, verbose=False))
    s = space.build(np.full(GRID.shape, SCORED), Classes(np.full(GRID.shape, 4), np.linspace(0, 1, 5), 4, {}), keep=(4,))
    viz.plot_opportunity(got, s, GRID, True, tmp_path / "opportunity.png")
    assert (tmp_path / "opportunity.png").stat().st_size > 5000


# ------------------------------------------------------------------ against the method files, when they are here

@requires_method
def test_the_limits_written_here_are_those_of_the_method_files():
    bundle = json.loads((opp.METHOD_DIR / "priority" / "classifications" / "rules.json").read_text(encoding="utf-8"))
    assert [v["variable_id"] for v in bundle["visual_variables"]] == list(opp.read_rules("HTI"))[:9]
    by_id = {r["classification_id"]: r for r in bundle["rules"]}
    for country, rule_id in (("ETH", "poverty_wb_lic"), ("HTI", "poverty_wb_lmc"), ("BRA", "poverty_wb_umc")):
        ours = opp.read_rules(country)["rural_poverty"]
        assert [limit for _, limit in ours.limits[1:]] == by_id[rule_id]["cuts"]
        assert by_id[rule_id]["endpoint"] == "upper_inclusive" and {op for op, _ in ours.limits[1:]} == {">"}
    erosion = opp.read_rules()["soil_erosion_risk"]
    assert [limit for _, limit in erosion.limits] == by_id["soil_erosion_glosem"]["cuts"]
    water = opp.read_rules()["water_stress"]
    mapped = {float(code): cls for code, cls in by_id["water_stress_aqueduct_categories"]["category_map"].items()
              if code.lstrip("-").isdigit()}
    assert {code: opp.CLASS_NAMES[c] for c, codes in enumerate(water.codes) for code in codes} == mapped


def test_method_files_that_are_missing_or_at_another_commit_are_reported(tmp_path):
    assert "pull_method.py" in opp.method_problems(tmp_path)[0]
    (tmp_path / "priority" / "classifications").mkdir(parents=True)
    assert opp.method_problems(tmp_path) == []                           # not a git checkout: nothing to compare


def test_area_values_can_come_from_a_table_and_a_folder_inside_downloaded_zips(tmp_path, monkeypatch):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    import zipfile
    from dataclasses import replace

    from shapely import box

    from nbs_runtime.data import hf

    left, right, bottom, top = GRID.extent
    gpd.GeoDataFrame({"Type": ["Delta_1", "Lagoon_2"]}, crs=4326, geometry=[
        box(left, bottom, (left + right) / 2, top), box((left + right) / 2, bottom, right, top)]).to_file(tmp_path / "Units.shp")
    with zipfile.ZipFile(tmp_path / "Units.zip", "w") as archive:          # the shapes in a folder, as Worthington publishes them
        for part in tmp_path.glob("Units.*"):
            if part.suffix != ".zip":
                archive.write(part, f"Units/{part.name}")
    with zipfile.ZipFile(tmp_path / "Exports.zip", "w") as archive:
        archive.writestr("Exports/Index.csv", '"Type","OVERALL_SCORE"\n"Delta_1",0.8\n"Lagoon_2",0\n')
    downloads = {"https://example.org/Units.zip": tmp_path / "Units.zip", "https://example.org/Exports.zip": tmp_path / "Exports.zip"}
    monkeypatch.setattr(hf, "fetch_once", lambda url: downloads[url])
    spec = replace(BY_ID["mangrove_restoration_ease_index"], path="https://example.org/Units.zip", params={
        "source_inside": "Units", "key": "Type", "values": "https://example.org/Exports.zip",
        "values_inside": "Exports/Index.csv", "values_columns": ["Type", "OVERALL_SCORE"]})
    data = loader.load_variable(spec, LoadContext(GRID))
    assert data.ok and data.notes == ["2 areas with a value over this grid"]
    assert (data.values[:, 0] == 0.8).all() and (data.values[:, -1] == 0).all()
