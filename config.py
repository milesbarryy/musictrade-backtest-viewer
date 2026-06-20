"""Central configuration for the MusicTrade historical backtest.

All tunable model constants live here so a run is fully reproducible from this
file + the data + the SEED.
"""
from __future__ import annotations

from dataclasses import dataclass

# ── Data ─────────────────────────────────────────────────────────────────────
DATA_DIR = "/Users/milesbarry/Desktop/lastfm_random_artists_2"
CACHE_DIR = "cache"  # relative to this project

# ── Model defaults ───────────────────────────────────────────────────────────
SEED = 42
INITIAL_STAKES = 200
STAKES_ADDED_PER_DAY = 15
ALPHA = 1.0 / 3.0          # base-size multiplier exponent; set 0 for pure-metric comparison
KAPPA = 0.10               # weekly dividend budget as a fraction of the pot
DIVIDEND_WEEKDAY = "Friday"
LISTENER_FLOOR = 1         # floor listeners before any log

# Volatility-adjusted ("Sharpe-style") metric: minimum daily log-return std used
# in the denominator, so steady growers don't divide by ~0. Tunable.
VOL_FLOOR = 0.01

# Eligibility floor (NOT the log floor): the minimum listeners an artist must have
# on the purchase day to be staked at all. 1 = stake anyone with data. Raising
# this (e.g. 1000) removes tiny/noise artists from the pool — which is what makes
# a large alpha unnecessary. Distinct from LISTENER_FLOOR (which floors values
# before the log; leave that at 1).
MIN_LISTENERS = 1


_WEEKDAYS = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}


@dataclass(frozen=True)
class SimConfig:
    """A complete, hashable description of one simulation run."""

    seed: int = SEED
    initial_stakes: int = INITIAL_STAKES
    stakes_added_per_day: int = STAKES_ADDED_PER_DAY
    alpha: float = ALPHA
    kappa: float = KAPPA
    dividend_weekday: str = DIVIDEND_WEEKDAY
    listener_floor: int = LISTENER_FLOOR
    vol_floor: float = VOL_FLOOR
    min_listeners: int = MIN_LISTENERS      # eligibility floor: don't stake artists below this
    adaptive_alpha: bool = False            # solve a size-neutral alpha each day, per metric

    @property
    def dividend_weekday_index(self) -> int:
        return _WEEKDAYS[self.dividend_weekday]

    def cache_key(self) -> str:
        """Stable string identifying this config, for cache filenames.

        The vN suffix is the result-schema version — bump it when the columns
        emitted by the engine change, so old caches are not reused.
        """
        return (
            f"v4_seed{self.seed}_init{self.initial_stakes}_add{self.stakes_added_per_day}"
            f"_a{self.alpha:.4f}_k{self.kappa:.4f}_{self.dividend_weekday}"
            f"_floor{self.listener_floor}_vf{self.vol_floor:.4f}"
            f"_min{self.min_listeners}_adapt{int(self.adaptive_alpha)}"
        )
