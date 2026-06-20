# MusicTrade — Historical Backtest Viewer

A single-user, local analysis tool. It replays a play-money **pari-mutuel pool**
on real historical Last.fm data and lets you scrub the leaderboard day by day.

**Central question:** is *raw log growth* or *per-day-average log growth* the
better way to rank musician success? The viewer computes both every day, toggles
between them, and quantifies how much they disagree (Spearman ρ / Kendall τ,
per-row rank deltas, biggest-disagreement panel, agreement-over-time chart).

## Layout

| File | Role |
|------|------|
| `config.py` | All tunable constants + `SimConfig`. |
| `preprocess.py` | Loads the ~28k CSVs → cached pivoted matrix (Parquet). |
| `simulate.py` | Pure engine. Runs the whole window, emits per-day records, caches them. No UI. |
| `app.py` | Streamlit viewer. Reads precomputed records; rendering only. |
| `tests/test_engine.py` | Pure-math + tiny 3-artist/10-day fixture covering §8. |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
# 1) Build the data cache (first run reads all 28k CSVs; later runs are instant)
.venv/bin/python preprocess.py

# 2) Build + cache the per-day backtest records
.venv/bin/python simulate.py            # or: --alpha 0 --kappa 0.1 --seed 42 --force

# 3) Scrub the leaderboard
.venv/bin/streamlit run app.py

# tests
.venv/bin/pytest -q
```

`app.py` will build any missing caches on demand, so you can also just run step 3.

## Deploy as a website (Streamlit Community Cloud)

You do **not** upload the 28k CSVs (1.2 GB). The app only needs the two cached
Parquet files (`cache/listeners_raw.parquet` + `cache/names.parquet`, ~13 MB total)
— they *are* the CSVs, preprocessed. Everything else is regenerated on demand.
`.gitignore` is already set so `git add -A` commits only those two plus the source.

1. Push this folder to a **GitHub** repo:
   ```bash
   git add -A && git commit -m "MusicTrade backtest"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. Go to **share.streamlit.io** → "Create app" → pick the repo, branch `main`,
   main file `app.py` → Deploy. You get a public `https://<app>.streamlit.app` URL.

Notes for the hosted version (handled automatically):
- The inline artist trend is rebuilt from the cached matrix (no CSVs on the server).
- "Open in Excel / Reveal in Finder" are local-only and are replaced by a
  **Download CSV** button when hosted (those OS actions would run on the server).
- The first load of each parameter set computes + caches results in the container
  (~1–2 s); it's instant afterwards until the container restarts.

Alternatives: **Hugging Face Spaces** (also free, handles large data via Git LFS)
or a container host (Render/Railway/Fly.io) if you later want the full 1.2 GB of
CSVs available server-side.

## Model (summary)

A stake = (artist, purchase day), $1, recording `L0` (listeners that day).
On day `t`, for each active stake:

```
log_growth  = ln(Lt / L0)
log_avg     = log_growth / elapsed
daily_vol   = std of daily log-returns over the hold
vol_adj     = log_avg / (daily_vol + VOL_FLOOR)         # Sharpe-style
g           = log_growth (raw) | log_avg (average) | vol_adj (volatility-adjusted)   # the toggle
score       = g * L0**ALPHA
pot         = N_t                                        # active stakes, $1 each
share_value = max(score,0) / Σ max(score,0) * pot        # refund $1 each if Σ == 0
```

The **volatility-adjusted** metric exists to handle seasonal/Christmas artists: a
predictable end-of-year spike has high mean growth *but high volatility*, so it
is demoted relative to a steady climber. It reduces — but does not eliminate —
seasonal bias (a 5×+ spike is large enough to rank well even after the penalty);
log-average happens to neutralize this particular pattern most. With only ~6
months of single-cycle data you cannot truly deseasonalize; the high-recall
complement is a seasonality flag (genre tags + a December-spike detector).

Weekly **dividends** (Fridays, zero-sum) redistribute `KAPPA * pot` from
below-average to above-average recent growers; they accumulate in a separate
wallet and are added on top (`share_with_div = share_value + cumulative_dividends`)
— the pot itself is never drawn down.

## Notes / deliberate choices

- **Duplicate rows** in every CSV are dropped on `(MBID, Date)`.
- The date window is **derived** from the data, not hardcoded.
- Internal listener gaps are forward-filled; **leading/trailing gaps stay NaN**
  in the cached matrix. The engine carries the last observation forward so a
  staked artist remains scoreable through trailing gaps, and floors listeners at
  `LISTENER_FLOOR` (1) before any log.
- Sampling is **with replacement across days** but **distinct within a day**, with
  a fixed `SEED`, so the stake set is fully reproducible. The same artist can
  appear in multiple rows (different purchase days / `L0`) — intended.
- Set **`ALPHA = 0`** (sidebar) to make share value a pure function of the chosen
  growth metric, for clean metric comparison.

## Size fairness (alpha & the eligibility floor)

`L0**ALPHA` is the size-fairness knob: small artists have larger, noisier
log-growth (1→10 is a 10× move), so `g` is negatively correlated with size and
`L0**ALPHA` pushes back. "Fair" = score statistically independent of size, i.e.
`corr(L0, score) ≈ 0`.

- **Daily-optimal α** (sidebar checkbox): solves α each day, per metric, so
  `corr(L0, score) → 0`. Drives the residual correlation to ~0 (vs ~0.13 at a
  fixed α=⅓). Stable around 0.28 with no floor.
- **Min listeners to stake** (eligibility floor, sidebar): excludes tiny/noise
  artists from being sampled — distinct from `LISTENER_FLOOR` (which floors values
  before the log; leave at 1). Raising it to ~1000 removes most of the pool's
  noise and pushes the size-neutral α toward **0** on its own.
- The floor and α solve the *same* problem. Applying the floor while keeping
  α=⅓ actually *increases* size bias (⅓ was calibrated for the noisy pool), so
  pair a floor with a lower (or adaptive) α. See the "Size-fairness" section and
  the α / corr(size, score) over-time charts in the app.
