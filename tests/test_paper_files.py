"""The tables and figures of the paper are generated from the result files, so they can be checked."""
import json
import os
import re

import pytest

from escalate import baselines, figures, tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


@pytest.mark.parametrize("name", tables.TABLES)
def test_committed_tables_are_up_to_date(name):
    with open(os.path.join(RESULTS, "tables", f"{name}.tex")) as f:
        assert f.read() == tables.TABLES[name](RESULTS)


@pytest.mark.parametrize("name", tables.TABLES)
def test_every_row_has_the_same_number_of_columns(name):
    rows = [r for r in tables.TABLES[name](RESULTS).splitlines() if r != r"\midrule"]
    assert len({r.count("&") for r in rows}) == 1 and all(r.endswith(r"\\") for r in rows)


def test_main_table_matches_the_results():
    row = next(r for r in tables.main_table(RESULTS).splitlines() if r.startswith(r"5\% & Geometry"))
    cells = [c.strip() for c in row.rstrip("\\ ").split("&")]
    assert cells[2:9] == ["40.8", "115", "72.2", "5.8", "81.5", "22.2", "0.68"]


def test_rounding_is_half_up():
    assert tables.rounded(0.8005, 3) == "0.801" and tables.pct(0.0585) == "5.9"


def test_baseline_table(tmp_path):
    o = {"escalation_rate": 0.4, "small_tokens_before_escalation": 99.6, "accuracy": 0.7, "unrescued_errors": 0.05,
         "compute_vs_always_large": 0.655}
    for ds, kinds in (("math", ("geom", "prompt")), ("mmlu_pro", ("geom",))):
        os.makedirs(tmp_path / ds)
        with open(tmp_path / ds / f"{ds}_baselines.json", "w") as f:
            json.dump({k: {"by_alpha": {"0.05": o}} for k in kinds}, f)
    prompt, geom = tables.baseline_table(str(tmp_path)).splitlines()
    assert prompt == r"Prompt state & before & 40.0 & 100 & 70.0 & 5.0 & 0.66 &  & -- & -- & -- & -- & -- \\"
    assert geom.count("40.0") == 2


def test_every_baseline_except_both_has_a_table_row():
    assert set(baselines.ROWS) - set(tables.BASELINES) == {"both"}       # "both" is in the main table


def test_figures_can_be_drawn(monkeypatch):
    monkeypatch.setattr(figures, "TEX", False)
    for draw in figures.FIGURES.values():
        assert draw(RESULTS).axes
    pytest.importorskip("joblib")
    assert len(figures.trajectories(os.path.join(ROOT, "live")).axes) == 2


def test_new_kaggle_jobs_name_existing_splits():
    with open(os.path.join(ROOT, "kaggle", "run_job.py")) as f:
        src = f.read()
    for path in set(re.findall(r'"((?:math|mmlu_pro)/\w+)', src)):
        assert os.path.exists(os.path.join(ROOT, "splits", f"{path}.jsonl")), path
    assert all(f'"{job}"' in src for job in ("prompts", "verbalmath", "verbalmmlu"))
