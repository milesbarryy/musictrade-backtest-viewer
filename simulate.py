"""Pure backtest engine. No UI.

Runs the pari-mutuel pool over the entire data window and emits, for every day,
a record per active stake plus per-day pool/agreement stats. Both growth metrics
(log-raw and log-average) are computed every day so the UI can toggle and the
rank-disagreement stats are always available.

Model (see the brief, §3):
  stake          = (artist, purchase_day), $1, records L0 = listeners at purchase
  Lt             = listeners on display day t
  elapsed        = t - purchase_day
  log_growth     = ln(Lt / L0)
  log_avg        = log_growth / elapsed          (0 at elapsed 0)
  g              = log_growth (raw) | log_avg (average)        <- the toggle
  score          = g * L0**alpha
  pot            = N_t (number of active stakes, $1 each)
  D              = sum(max(score, 0))             (positives only)
  share_value    = max(score,0)/D * pot           (1 refund if D == 0)
  weekly dividend (Fridays, zero-sum):
      pw         = ln(Lt / L_{t-7}) * L0**alpha   (ln(Lt/L0)*L0**alpha if elapsed<7)
      budget     = kappa * pot
      dividend   = budget * (pw - mean(pw)) / sum(max(pw - mean(pw), 0))   (0 if T==0)
  cumulative_dividends accumulates dividends across Fridays
  share_with_div = share_value + cumulative_dividends   (separate wallet; pot unchanged)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import config
from config import SimConfig


# ── Pure pool math ───────────────────────────────────────────────────────────
def distribute_pool(scores: np.ndarray, pot: float) -> np.ndarray:
    """Pari-mutuel share values for `scores` over `pot`.

    Negative scores -> 0 and excluded from the denominator D (NOT subtracted).
    If D == 0 (nobody grew) every stake is refunded $1 (sums to pot = n stakes).
    """
    n = scores.shape[0]
    if n == 0:
        return np.zeros(0)
    pos = np.clip(scores, 0.0, None)
    d = pos.sum()
    if d > 0:
        return pos / d * pot
    return np.ones(n)  # refund $1 each; pot == n


def _ranks_desc(values: np.ndarray) -> np.ndarray:
    """Competition-free dense-ish ranks, 1 = highest value. Ties broken by order."""
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(values.shape[0], dtype=np.int64)
    ranks[order] = np.arange(1, values.shape[0] + 1)
    return ranks


def size_score_corr(l0: np.ndarray, score: np.ndarray) -> float:
    """Spearman corr between starting size and score, over pot-contributing stakes.

    ~0 means a stake's payout can't be predicted from the artist's size (fair).
    """
    pos = score > 0
    if pos.sum() < 3 or np.unique(l0[pos]).size < 2:
        return float("nan")
    c = stats.spearmanr(l0[pos], score[pos]).correlation
    return float(c) if c == c else float("nan")  # NaN-safe


def solve_size_neutral_alpha(
    l0: np.ndarray, g: np.ndarray, fallback: float, lo: float = -2.0, hi: float = 4.0
) -> float:
    """Find the alpha making score = g * L0**alpha size-neutral (corr(L0,score)=0).

    Optimizes over positive-growth stakes (the only ones that win the pot). Because
    every L0 >= 1, corr(L0, score) rises monotonically in alpha, so a unique root
    exists when the bracket changes sign; otherwise we fall back to `fallback`.
    """
    pos = g > 0
    if pos.sum() < 10:
        return fallback
    L, G = l0[pos], g[pos]
    if np.unique(L).size < 3:
        return fallback

    def corr(a: float) -> float:
        c = stats.spearmanr(L, G * np.power(L, a)).correlation
        return 0.0 if c != c else c  # treat NaN as 0

    if corr(lo) > 0 or corr(hi) < 0:  # no sign change in the bracket
        return fallback
    try:
        return float(brentq(corr, lo, hi, xtol=1e-3, maxiter=100))
    except Exception:
        return fallback


# ── Stake sampling ───────────────────────────────────────────────────────────
@dataclass
class Stakes:
    mbid_row: np.ndarray      # int row index into the engine matrix
    purchase_idx: np.ndarray  # int day index of purchase
    l0: np.ndarray            # float, listeners at purchase (floored)


def _sample_stakes(
    eligible_per_day: list[np.ndarray],
    engine_matrix: np.ndarray,
    cfg: SimConfig,
) -> Stakes:
    """Draw the full stake set for the run, reproducibly.

    With replacement *across* days; within a single day's additions the artists
    are distinct (sampled without replacement from that day's eligible set).
    """
    rng = np.random.default_rng(cfg.seed)
    n_days = len(eligible_per_day)

    rows: list[int] = []
    pidx: list[int] = []

    def add_for_day(t: int, count: int) -> None:
        elig = eligible_per_day[t]
        if elig.size == 0 or count <= 0:
            return
        k = min(count, elig.size)  # can't draw more distinct artists than exist
        chosen = rng.choice(elig, size=k, replace=False)
        rows.extend(int(r) for r in chosen)
        pidx.extend([t] * k)

    for t in range(n_days):
        add_for_day(t, cfg.initial_stakes if t == 0 else cfg.stakes_added_per_day)

    rows_arr = np.array(rows, dtype=np.int64)
    pidx_arr = np.array(pidx, dtype=np.int64)
    l0 = engine_matrix[rows_arr, pidx_arr]
    return Stakes(rows_arr, pidx_arr, l0)


# ── Engine ───────────────────────────────────────────────────────────────────
def run_simulation(
    raw_matrix: pd.DataFrame,
    names: pd.Series,
    cfg: SimConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the whole backtest.

    Args:
      raw_matrix: artists (MBID, rows) × dates (cols) listeners; internal gaps
                  filled, leading/trailing NaN (from preprocess).
      names:      MBID -> display name.
      cfg:        simulation config.

    Returns:
      (long_df, stats_df)
        long_df : one row per (day, active stake) with all display columns.
        stats_df: one row per day with pool + rank-agreement stats.
    """
    dates = list(raw_matrix.columns)
    n_days = len(dates)
    mbids = list(raw_matrix.index)

    # Engine matrix: carry the last observation forward (so a staked artist stays
    # scoreable through trailing gaps) and floor before any log. Leading NaN stays
    # NaN -> such (artist, day) cells are ineligible for sampling.
    engine = raw_matrix.ffill(axis=1)
    engine_vals = engine.to_numpy(dtype=float)
    floored = np.where(np.isnan(engine_vals), np.nan, np.maximum(engine_vals, cfg.listener_floor))

    # Eligible to be staked on day t: has a (carried-forward) listener value that
    # day AND meets the minimum-listeners threshold. NaN fails the comparison, so
    # this also excludes pre-debut cells. min_listeners=1 == "any artist with data".
    eligible_per_day = [
        np.nonzero(floored[:, t] >= cfg.min_listeners)[0] for t in range(n_days)
    ]

    # Daily log-returns and their cumulative sums, for the volatility-adjusted
    # ("Sharpe") metric. Over any window the sum of daily log-returns telescopes
    # to ln(Lt/L0), so mean daily return == log_avg; volatility is the new info.
    with np.errstate(divide="ignore", invalid="ignore"):
        logret = np.log(floored[:, 1:] / floored[:, :-1])
    logret = np.concatenate([np.zeros((floored.shape[0], 1)), logret], axis=1)
    logret = np.nan_to_num(logret, nan=0.0, posinf=0.0, neginf=0.0)
    cum_r = np.cumsum(logret, axis=1)        # Σ r up to day d
    cum_r2 = np.cumsum(logret ** 2, axis=1)  # Σ r² up to day d

    stakes = _sample_stakes(eligible_per_day, floored, cfg)
    n_stakes = stakes.mbid_row.shape[0]
    alpha = cfg.alpha
    stake_mbids = np.array([mbids[r] for r in stakes.mbid_row])
    artist_names = np.array([names.get(m, m) for m in stake_mbids])

    # Per-stake accumulators across the run.
    cumulative_div = np.zeros(n_stakes)
    latest_div = np.zeros(n_stakes)

    long_rows: list[pd.DataFrame] = []
    stats_rows: list[dict] = []

    for t in range(n_days):
        active = stakes.purchase_idx <= t
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            stats_rows.append(
                dict(day_index=t, date=dates[t], n_stakes=0, distinct_artists=0,
                     pot=0.0, spearman_rho=np.nan, kendall_tau=np.nan,
                     alpha_raw=alpha, alpha_avg=alpha, alpha_vol=alpha,
                     corr_size_raw=np.nan, corr_size_avg=np.nan, corr_size_vol=np.nan)
            )
            continue

        rows = stakes.mbid_row[idx]
        l0 = stakes.l0[idx]
        lt = floored[rows, t]
        elapsed = t - stakes.purchase_idx[idx]

        log_growth = np.log(lt / l0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_avg = np.where(elapsed >= 1, log_growth / np.maximum(elapsed, 1), 0.0)

        # Volatility-adjusted metric: mean daily log-return (== log_avg) divided
        # by the daily-return volatility over the holding window. A predictable
        # end-of-period spike has high mean but high volatility -> demoted; a
        # steady climber has low volatility -> promoted. Needs >= 2 returns.
        p = stakes.purchase_idx[idx]
        m = np.maximum(elapsed, 1)
        sumsq = cum_r2[rows, t] - cum_r2[rows, p]
        var = np.clip(sumsq / m - log_avg ** 2, 0.0, None)
        daily_vol = np.sqrt(var)
        with np.errstate(divide="ignore", invalid="ignore"):
            vol_adj = np.where(elapsed >= 2, log_avg / (daily_vol + cfg.vol_floor), 0.0)

        pot = float(idx.size)  # $1 per active stake

        # Size-fairness weighting L0**alpha. In adaptive mode, alpha is solved each
        # day, per metric, to make score statistically independent of artist size
        # (corr(L0, score) -> 0). Otherwise the fixed cfg.alpha is used everywhere.
        if cfg.adaptive_alpha:
            a_raw = solve_size_neutral_alpha(l0, log_growth, alpha)
            a_avg = solve_size_neutral_alpha(l0, log_avg, alpha)
            a_vol = solve_size_neutral_alpha(l0, vol_adj, alpha)
        else:
            a_raw = a_avg = a_vol = alpha
        a_div = a_raw  # dividends are metric-agnostic; weight by the log-growth alpha

        score_raw = log_growth * np.power(l0, a_raw)
        score_avg = log_avg * np.power(l0, a_avg)
        score_vol = vol_adj * np.power(l0, a_vol)
        share_raw = distribute_pool(score_raw, pot)
        share_avg = distribute_pool(score_avg, pot)
        share_vol = distribute_pool(score_vol, pot)

        # ── Weekly dividend on the configured weekday ──
        is_div_day = pd.Timestamp(dates[t]).weekday() == cfg.dividend_weekday_index
        if is_div_day:
            ref = l0.copy()  # elapsed < 7 -> reference is L0
            has_week = elapsed >= 7
            if has_week.any():
                t7_rows = rows[has_week]
                ref[has_week] = floored[t7_rows, t - 7]
            pw = np.log(lt / ref) * np.power(l0, a_div)
            pw_bar = pw.mean()
            centered = pw - pw_bar
            T = np.clip(centered, 0, None).sum()
            budget = cfg.kappa * pot
            div = (budget * centered / T) if T > 0 else np.zeros_like(pw)
            cumulative_div[idx] += div
            latest_div[idx] = div

        cum = cumulative_div[idx]
        share_with_div_raw = share_raw + cum
        share_with_div_avg = share_avg + cum
        share_with_div_vol = share_vol + cum

        rank_raw = _ranks_desc(share_raw)
        rank_avg = _ranks_desc(share_avg)
        rank_delta = rank_raw - rank_avg

        # Rank-agreement between the two metrics (over all active stakes today).
        if idx.size >= 3 and np.ptp(share_raw) > 0 and np.ptp(share_avg) > 0:
            rho = stats.spearmanr(share_raw, share_avg).correlation
            tau = stats.kendalltau(share_raw, share_avg).correlation
        else:
            rho = np.nan
            tau = np.nan

        long_rows.append(pd.DataFrame({
            "day_index": t,
            "date": dates[t],
            "stake_id": idx,
            "mbid": stake_mbids[idx],
            "artist": artist_names[idx],
            "purchase_date": [dates[p] for p in stakes.purchase_idx[idx]],
            "L0": l0,
            "Lt": lt,
            "elapsed": elapsed,
            "log_growth": log_growth,
            "log_avg": log_avg,
            "daily_vol": daily_vol,
            "vol_adj": vol_adj,
            "score_raw": score_raw,
            "score_avg": score_avg,
            "score_vol": score_vol,
            "share_raw": share_raw,
            "share_avg": share_avg,
            "share_vol": share_vol,
            "dividend_latest": latest_div[idx],
            "cumulative_dividends": cum,
            "share_with_div_raw": share_with_div_raw,
            "share_with_div_avg": share_with_div_avg,
            "share_with_div_vol": share_with_div_vol,
            "rank_raw": rank_raw,
            "rank_avg": rank_avg,
            "rank_delta": rank_delta,
        }))

        stats_rows.append(dict(
            day_index=t,
            date=dates[t],
            n_stakes=int(idx.size),
            distinct_artists=int(np.unique(rows).size),
            pot=pot,
            spearman_rho=rho,
            kendall_tau=tau,
            # applied size-fairness exponent per metric (== cfg.alpha if not adaptive)
            alpha_raw=a_raw,
            alpha_avg=a_avg,
            alpha_vol=a_vol,
            # residual size bias after weighting: corr(L0, score). ~0 == fair.
            corr_size_raw=size_score_corr(l0, score_raw),
            corr_size_avg=size_score_corr(l0, score_avg),
            corr_size_vol=size_score_corr(l0, score_vol),
        ))

    long_df = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    stats_df = pd.DataFrame(stats_rows)
    return long_df, stats_df


# ── Result caching / CLI ─────────────────────────────────────────────────────
def _result_paths(cfg: SimConfig) -> tuple[str, str]:
    key = cfg.cache_key()
    return (
        os.path.join(config.CACHE_DIR, f"results_long_{key}.parquet"),
        os.path.join(config.CACHE_DIR, f"results_stats_{key}.parquet"),
    )


def build_or_load_results(
    cfg: SimConfig, force: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cached per-day results for `cfg`, building them if needed."""
    from preprocess import build_matrix

    long_path, stats_path = _result_paths(cfg)
    if not force and os.path.exists(long_path) and os.path.exists(stats_path):
        return pd.read_parquet(long_path), pd.read_parquet(stats_path)

    matrix, names = build_matrix()
    print(f"Running simulation [{cfg.cache_key()}] ...", flush=True)
    long_df, stats_df = run_simulation(matrix, names, cfg)
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    long_df.to_parquet(long_path)
    stats_df.to_parquet(stats_path)
    print(
        f"Done: {len(stats_df)} days, {stats_df['n_stakes'].iloc[-1]} stakes by the end.",
        flush=True,
    )
    return long_df, stats_df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build + cache the backtest per-day records.")
    ap.add_argument("--force", action="store_true", help="Recompute even if cached.")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--kappa", type=float, default=config.KAPPA)
    ap.add_argument("--initial", type=int, default=config.INITIAL_STAKES)
    ap.add_argument("--add", type=int, default=config.STAKES_ADDED_PER_DAY)
    args = ap.parse_args()

    cfg = SimConfig(
        seed=args.seed,
        initial_stakes=args.initial,
        stakes_added_per_day=args.add,
        alpha=args.alpha,
        kappa=args.kappa,
    )
    build_or_load_results(cfg, force=args.force)
