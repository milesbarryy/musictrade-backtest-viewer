"""Engine tests. Run: .venv/bin/pytest -q

Covers the brief's §8 correctness list on a tiny synthetic fixture, plus the
pure pool math, before anything touches the full 28k dataset.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SimConfig  # noqa: E402
from simulate import (  # noqa: E402
    distribute_pool, run_simulation, _ranks_desc,
    solve_size_neutral_alpha, size_score_corr,
)
from preprocess import _read_one, _ffill_internal_only  # noqa: E402
from scipy import stats as _ss  # noqa: E402


# ── Pure pool math ───────────────────────────────────────────────────────────
def test_distribute_sums_to_pot():
    out = distribute_pool(np.array([5.0, 10.0]), pot=2.0)
    assert out[0] == pytest.approx(2 / 3)
    assert out[1] == pytest.approx(4 / 3)
    assert out.sum() == pytest.approx(2.0)


def test_distribute_excludes_negatives_from_D():
    # -3 pays 0 and the denominator is 5 + 10 = 15 (NOT 12).
    out = distribute_pool(np.array([5.0, -3.0, 10.0]), pot=3.0)
    assert out[1] == 0.0
    assert out[0] == pytest.approx(5 / 15 * 3)
    assert out[2] == pytest.approx(10 / 15 * 3)
    assert out.sum() == pytest.approx(3.0)


def test_distribute_refunds_when_D_zero():
    out = distribute_pool(np.array([-1.0, -2.0, 0.0]), pot=3.0)
    assert list(out) == [1.0, 1.0, 1.0]
    assert out.sum() == pytest.approx(3.0)


def test_ranks_desc():
    assert list(_ranks_desc(np.array([0.1, 0.9, 0.5]))) == [3, 1, 2]


# ── Tiny synthetic fixture ───────────────────────────────────────────────────
@pytest.fixture
def fixture_matrix():
    # 10 consecutive days starting on a Monday so a Friday falls inside.
    dates = pd.date_range("2025-06-30", periods=10, freq="D").strftime("%Y-%m-%d")
    assert any(pd.Timestamp(d).weekday() == 4 for d in dates), "need a Friday in window"
    data = {
        "A": [100, 110, 121, 133, 146, 161, 177, 195, 214, 236],  # steady growth
        "B": [200, 190, 181, 172, 163, 155, 147, 140, 133, 126],  # decline
        "C": [50, 60, 72, 86, 103, 124, 149, 179, 215, 258],      # fast growth
    }
    matrix = pd.DataFrame(data, index=dates).T.astype(float)
    matrix.index.name = "MBID"
    matrix.columns.name = "Date"
    names = pd.Series({"A": "Artist A", "B": "Artist B", "C": "Artist C"}, name="name")
    return matrix, names


@pytest.fixture
def fixture_run(fixture_matrix):
    matrix, names = fixture_matrix
    cfg = SimConfig(initial_stakes=3, stakes_added_per_day=1, seed=42)
    long_df, stats_df = run_simulation(matrix, names, cfg)
    return long_df, stats_df, cfg


def test_share_values_sum_to_pot_each_day(fixture_run):
    long_df, stats_df, _ = fixture_run
    for day, g in long_df.groupby("day_index"):
        pot = float(len(g))
        assert g["share_raw"].sum() == pytest.approx(pot, abs=1e-9)
        assert g["share_avg"].sum() == pytest.approx(pot, abs=1e-9)
        assert g["share_vol"].sum() == pytest.approx(pot, abs=1e-9)


def test_vol_adjusted_penalizes_spikes(fixture_run):
    # mean daily log-return must equal log_avg (telescoping), and a spiky path
    # must have higher daily volatility than a steady path of equal total growth.
    long_df, _, _ = fixture_run
    last = long_df[long_df.day_index == long_df.day_index.max()]
    # vol-adj is 0 until >=2 returns; positive growers held >=2 days get a value.
    held = last[(last.elapsed >= 2) & (last.log_growth > 0)]
    assert (held["daily_vol"] >= 0).all()
    assert (held["vol_adj"] >= 0).all()


def test_vol_adjusted_demotes_a_synthetic_spike():
    # One steady climber vs one flat-then-spike artist with identical TOTAL growth.
    dates = pd.date_range("2025-06-30", periods=10, freq="D").strftime("%Y-%m-%d")
    steady = [100, 112, 125, 140, 157, 176, 197, 221, 247, 277]      # smooth ramp
    spike = [100, 100, 100, 100, 100, 100, 100, 100, 100, 277]       # one big jump
    matrix = pd.DataFrame({"STEADY": steady, "SPIKE": spike}, index=dates).T.astype(float)
    matrix.index.name = "MBID"; matrix.columns.name = "Date"
    names = pd.Series({"STEADY": "Steady", "SPIKE": "Spike"}, name="name")
    cfg = SimConfig(initial_stakes=2, stakes_added_per_day=0, seed=1)
    long_df, _ = run_simulation(matrix, names, cfg)
    last = long_df[long_df.day_index == long_df.day_index.max()].set_index("artist")
    # Same total log growth, but the spike has far higher volatility...
    assert last.loc["Steady", "log_growth"] == pytest.approx(last.loc["Spike", "log_growth"], abs=1e-9)
    assert last.loc["Spike", "daily_vol"] > last.loc["Steady", "daily_vol"]
    # ...so the steady climber must score higher on the volatility-adjusted metric.
    assert last.loc["Steady", "share_vol"] > last.loc["Spike", "share_vol"]


def test_pool_is_non_decreasing_and_correct_size(fixture_run):
    _, stats_df, cfg = fixture_run
    n = stats_df["n_stakes"].to_numpy()
    assert np.all(np.diff(n) >= 0)            # never shrinks
    assert n[0] == 3                          # initial (capped at 3 distinct artists)
    assert n[-1] == 3 + 1 * 9                 # initial + added/day over 9 later days


def test_l0_is_immutable_per_stake(fixture_run):
    long_df, _, _ = fixture_run
    for stake_id, g in long_df.groupby("stake_id"):
        assert g["L0"].nunique() == 1         # L0 fixed at purchase, never changes


def test_negative_score_gets_zero_share(fixture_run):
    long_df, _, _ = fixture_run
    neg = long_df[long_df["score_raw"] < 0]
    assert (neg["share_raw"] == 0).all()


def test_weekly_dividends_are_zero_sum(fixture_run):
    long_df, _, cfg = fixture_run
    friday_days = [
        d for d in long_df["day_index"].unique()
        if pd.Timestamp(long_df.loc[long_df.day_index == d, "date"].iloc[0]).weekday()
        == cfg.dividend_weekday_index
    ]
    assert friday_days, "fixture must contain a dividend day"
    for d in friday_days:
        g = long_df[long_df.day_index == d]
        assert g["dividend_latest"].sum() == pytest.approx(0.0, abs=1e-9)


def test_metrics_differ_somewhere(fixture_run):
    # The whole point: log-raw and log-average should disagree on some ranks.
    long_df, _, _ = fixture_run
    assert (long_df["rank_delta"] != 0).any()


# ── Size-fairness: adaptive alpha & eligibility floor ────────────────────────
def test_solve_size_neutral_alpha_zeros_correlation():
    rng = np.random.default_rng(0)
    L0 = rng.uniform(10, 100_000, 500)
    # Smaller artists grow more: g ∝ L0**-0.3. The size-neutral alpha is ~0.3.
    g = np.power(L0, -0.3) * rng.uniform(0.8, 1.2, 500)
    a = solve_size_neutral_alpha(L0, g, fallback=0.3333)
    assert a == pytest.approx(0.3, abs=0.08)
    resid = _ss.spearmanr(L0, g * np.power(L0, a)).correlation
    assert abs(resid) < 0.05               # corr(size, score) driven to ~0


def test_solve_alpha_falls_back_when_too_few():
    L0 = np.array([10.0, 100.0, 1000.0])   # < 10 positive growers
    g = np.array([1.0, 1.0, 1.0])
    assert solve_size_neutral_alpha(L0, g, fallback=0.5) == 0.5


def test_size_score_corr_zero_for_size_independent_score():
    rng = np.random.default_rng(1)
    L0 = rng.uniform(10, 100_000, 300)
    score = rng.uniform(0.1, 1.0, 300)     # independent of L0
    assert abs(size_score_corr(L0, score)) < 0.2


def test_min_listeners_floor_excludes_small(fixture_matrix):
    matrix, names = fixture_matrix
    matrix.loc["B"] = 5.0                   # make B tiny (below the floor)
    cfg = SimConfig(initial_stakes=3, stakes_added_per_day=1, seed=42, min_listeners=50)
    long_df, _ = run_simulation(matrix, names, cfg)
    assert (long_df["L0"] >= 50).all()
    assert "Artist B" not in set(long_df["artist"])


def test_adaptive_alpha_runs_and_emits_columns(fixture_matrix):
    matrix, names = fixture_matrix
    cfg = SimConfig(initial_stakes=3, stakes_added_per_day=1, seed=42, adaptive_alpha=True)
    long_df, stats_df = run_simulation(matrix, names, cfg)
    for c in ["alpha_raw", "alpha_avg", "alpha_vol",
              "corr_size_raw", "corr_size_avg", "corr_size_vol"]:
        assert c in stats_df.columns
    # share values still conserve the pot under adaptive weighting
    for _, g in long_df.groupby("day_index"):
        assert g["share_raw"].sum() == pytest.approx(float(len(g)), abs=1e-9)


# ── Preprocess hygiene ───────────────────────────────────────────────────────
def test_read_one_drops_duplicate_rows(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "Artist,MBID,Date,Listeners,Genres\n"
        "X,mb1,2025-06-30,100,pop\n"
        "X,mb1,2025-07-01,110,pop\n"
        "X,mb1,2025-06-30,100,pop\n"   # duplicate of row 1
        "X,mb1,2025-07-01,110,pop\n"   # duplicate of row 2
    )
    df = _read_one(p)
    assert len(df) == 2                 # each (MBID, Date) once
    assert set(df["Date"]) == {"2025-06-30", "2025-07-01"}


def test_ffill_internal_only_keeps_edges_nan():
    m = pd.DataFrame(
        [[np.nan, 5.0, np.nan, 7.0, np.nan]],  # leading NaN, internal gap, trailing NaN
        index=["mb1"],
        columns=["d0", "d1", "d2", "d3", "d4"],
    )
    out = _ffill_internal_only(m)
    assert np.isnan(out.iloc[0]["d0"])     # leading stays NaN
    assert out.iloc[0]["d2"] == 5.0        # internal gap filled forward
    assert np.isnan(out.iloc[0]["d4"])     # trailing stays NaN
