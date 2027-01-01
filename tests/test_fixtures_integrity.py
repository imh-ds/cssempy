"""Sanity checks for the exported golden R fixtures."""

import json
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_manifest_lists_all_fixtures() -> None:
    manifest = _load("manifest.json")
    assert manifest["baseline_sha"] == "8e44457"
    assert manifest["cssem_version"] == "0.6.0"
    for filename in manifest["fixtures"]:
        assert (FIXTURES_DIR / filename).is_file()


def test_interaction_eiv_coding_invariance_in_fixture() -> None:
    fx = _load("interactions_eiv.json")
    c01 = fx["coding_01"]["corrected_effects"]
    cpm = fx["coding_pm"]["corrected_effects"]
    idx01 = c01["predictor"].index("X:W")
    idxpm = cpm["predictor"].index("X:W")
    # Recoding W from 0/1 to -1/1 halves the interaction coefficient slope scale.
    ratio = c01["corrected_estimate"][idx01] / cpm["corrected_estimate"][idxpm]
    assert abs(ratio - 2.0) < 1e-6


def test_higher_order_and_gated_fixture_shapes() -> None:
    fx = _load("higher_order_gated.json")
    assert "H" in fx["fit"]["scores"]
    assert "D" in fx["fit"]["scores"]
    assert len(fx["higher_order_diagnostics"]["component"]) == 3


def test_splines_and_polr_micro_fixture() -> None:
    fx = _load("splines_and_polr.json")
    assert len(fx["ns3"]["basis"]) == len(fx["x"])
    assert len(fx["ns3"]["basis"][0]) == 3
    assert len(fx["ns4"]["basis"][0]) == 4
    assert len(fx["polr"]["coef"]) == 2
    assert len(fx["polr"]["zeta"]) == 3
