import numpy as np
import pandas as pd

from khp.policy import volume_did, volume_panel, wild_cluster_bootstrap


def _panel(effect: float, seed: int = 0) -> pd.DataFrame:
    """30 clusters with a cluster-level shock; half the clusters are treated."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(30), 40)
    treated = (g < 15).astype(int)
    y = effect * treated + rng.normal(0, 0.5, 30)[g] * 0.3 + rng.normal(0, 1, g.size)
    return pd.DataFrame({"y": y, "treated": treated, "g": g})


def test_wild_cluster_bootstrap_detects_large_effect():
    out = wild_cluster_bootstrap("y ~ treated", _panel(effect=1.0), "treated", "g", reps=199)
    assert out["clusters"] == 30
    assert out["p_value"] < 0.05


def test_wild_cluster_bootstrap_no_effect_is_not_significant():
    out = wild_cluster_bootstrap("y ~ treated", _panel(effect=0.0, seed=3), "treated", "g", reps=199)
    assert 0.0 < out["p_value"] <= 1.0
    assert out["p_value"] > 0.05


def test_volume_did_recovers_effect_with_an_empty_district_quarter():
    """Small-unit deals halve after 2024Q3; one district has no deals at all in one quarter."""
    quarters = pd.period_range("2023Q3", "2025Q4", freq="Q")
    rows = []
    for d in range(8):
        for q in quarters:
            if d == 0 and q == quarters[1]:
                continue
            after = q > pd.Period("2024Q3")
            for segment, n in (("small", 20 if after else 40), ("family", 60)):
                rows += [{"district": f"d{d}", "segment": segment, "trade_date": q.start_time}] * (n + d)
    panel = volume_panel(pd.DataFrame(rows))
    assert panel.groupby("dq")["deals"].sum().min() > 0
    effect = np.exp(volume_did(panel).params["small_post"])
    assert 0.5 < effect < 0.6
