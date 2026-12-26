"""CLI regression tests.

`simulate` once refused model-dependent policies (eloss, swh, oracle) because no downstream model was
passed to make_policy (L-23). It must now accept them and agree with run_grid, which the experiments use.
"""

from pathlib import Path

import pytest

from calibrisk.cli import main
from calibrisk.experiment import _run_seed
from calibrisk.simulation import load_scenario

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "scenario_ad_default.yaml"


@pytest.fixture()
def short_config(tmp_path):
    text = CONFIG.read_text(encoding="utf-8").replace("horizon_days: 730", "horizon_days: 120")
    p = tmp_path / "short.yaml"
    p.write_text(text, encoding="utf-8")
    return p


@pytest.mark.parametrize("spec", ["eloss:30", "swh:0.05:14", "oracle:30", "eloss:30:0", "fixed:60"])
def test_simulate_accepts_every_policy_family(short_config, spec, capsys, tmp_path):
    out = tmp_path / "events.csv"
    assert main(["simulate", "--config", str(short_config), "--seed", "3", "--policy", spec,
                 "--events-out", str(out)]) == 0
    assert "DATA: SYNTHETIC" in capsys.readouterr().out
    assert out.exists()


def test_simulate_matches_run_grid(short_config, capsys):
    import json
    main(["simulate", "--config", str(short_config), "--seed", "3", "--policy", "eloss:30"])
    text = capsys.readouterr().out
    summary = json.loads(text[text.index("{"):text.index("}") + 1])
    rows, _ = _run_seed(load_scenario(short_config), 3, ["eloss:30"], ["ridge"])
    assert summary["cost_total"] == pytest.approx(rows[0]["cost_total"])
