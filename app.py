"""MusicTrade — Historical Backtest Viewer (Streamlit).

Scrub the pari-mutuel leaderboard day by day over the data window and compare
two growth definitions: log-raw vs log-average. The engine (simulate.py) does
all the work once and caches per-day records; this file only renders them.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from config import SimConfig
from simulate import build_or_load_results

st.set_page_config(page_title="MusicTrade Backtest", layout="wide")

# Local vs hosted: the raw CSV folder only exists on the author's machine. When
# it's absent (e.g. Streamlit Community Cloud) we run in "hosted mode": the inline
# trend is reconstructed from the cached matrix, and the OS open buttons (which
# would run on the *server*, not the viewer's machine) are hidden.
LOCAL_MODE = os.path.isdir(config.DATA_DIR)


def csv_path_for(mbid: str) -> str:
    return os.path.join(config.DATA_DIR, f"{mbid}.csv")


def open_csv(mbid: str, app: str | None = None) -> tuple[bool, str]:
    """Open an artist CSV in the OS (default app, or a named app like Excel).

    Disabled when MT_DISABLE_OPEN=1 (used by the headless test harness so we
    don't spawn GUI apps during verification).
    """
    path = csv_path_for(mbid)
    if not os.path.exists(path):
        return False, f"CSV not found: {path}"
    if os.environ.get("MT_DISABLE_OPEN") == "1":
        return True, f"(open suppressed) would open {path}"
    cmd = ["open", "-a", app, path] if app else ["open", path]
    try:
        subprocess.run(cmd, check=False)
        return True, f"Opened {os.path.basename(path)}"
    except Exception as e:  # pragma: no cover
        return False, str(e)


@st.cache_data(show_spinner=False)
def _cached_matrix() -> pd.DataFrame:
    """The preprocessed listeners matrix (artists × dates). Works without CSVs."""
    from preprocess import RAW_MATRIX_PATH
    return pd.read_parquet(RAW_MATRIX_PATH)


@st.cache_data(show_spinner=False)
def artist_series(mbid: str) -> pd.DataFrame | None:
    """Return [Date, Listeners] for one artist.

    Prefers the raw CSV when running locally; otherwise reconstructs the series
    from the cached matrix, so the inline trend works on a host with no CSVs.
    """
    path = csv_path_for(mbid)
    if os.path.exists(path):
        df = pd.read_csv(path, usecols=["MBID", "Date", "Listeners"])
        df = df.drop_duplicates(subset=["MBID", "Date"])[["Date", "Listeners"]]
    else:
        m = _cached_matrix()
        if mbid not in m.index:
            return None
        s = m.loc[mbid].dropna()
        df = pd.DataFrame({"Date": s.index, "Listeners": s.values})
    df = df.sort_values("Date")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def log_binned_counts(groups: dict[str, pd.Series], nbins: int = 36) -> pd.DataFrame:
    """Bin values into equal log10-width bins, in Python.

    Returns long-format (log10_x, count, Group). Binning here — rather than in
    plotly.js with log_x=True — guarantees the chart populates (JS histogram
    autobinning is broken on log axes) and lets us verify the counts.
    """
    allv = pd.concat([v for v in groups.values()])
    hi = float(np.log10(max(allv.max(), 10)))
    edges = np.linspace(0.0, hi, nbins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    out = []
    for name, vals in groups.items():
        counts, _ = np.histogram(np.log10(np.clip(vals.to_numpy(), 1, None)), bins=edges)
        out.append(pd.DataFrame({"log10_x": centers, "count": counts, "Group": name}))
    return pd.concat(out, ignore_index=True)


def _delta_bg(v: float) -> str:
    """Diverging red/blue background for Rank Δ (no matplotlib dependency)."""
    if pd.isna(v) or v == 0:
        return ""
    mag = min(abs(v) / 20.0, 1.0)
    a = 0.15 + 0.55 * mag
    rgb = "214,96,77" if v > 0 else "69,117,180"  # +Δ rose, −Δ blue
    return f"background-color: rgba({rgb},{a:.2f})"


@st.cache_data(show_spinner="Running / loading simulation …")
def load_results(seed, initial, add, alpha, kappa, min_listeners, adaptive_alpha):
    cfg = SimConfig(
        seed=seed, initial_stakes=initial, stakes_added_per_day=add,
        alpha=alpha, kappa=kappa, min_listeners=min_listeners,
        adaptive_alpha=adaptive_alpha,
    )
    long_df, stats_df = build_or_load_results(cfg)
    return long_df, stats_df


# ── Sidebar: model controls ──────────────────────────────────────────────────
st.sidebar.header("Model parameters")
adaptive = st.sidebar.checkbox(
    "Daily-optimal α (size-neutral)", value=False,
    help="Solve α each day, per metric, so corr(artist size, score) → 0. "
         "Overrides the ALPHA slider below.",
)
alpha = st.sidebar.slider("ALPHA (base-size exponent)", 0.0, 1.0, float(config.ALPHA), 0.0333,
                          help="Used only when daily-optimal α is OFF. "
                               "0 makes share value a pure function of the growth metric.",
                          disabled=adaptive)
kappa = st.sidebar.slider("KAPPA (weekly dividend budget)", 0.0, 0.5, float(config.KAPPA), 0.01)
with st.sidebar.expander("Stake sampling", expanded=False):
    seed = st.number_input("SEED", value=config.SEED, step=1)
    initial = st.number_input("Initial stakes", value=config.INITIAL_STAKES, step=10)
    add = st.number_input("Stakes added / day", value=config.STAKES_ADDED_PER_DAY, step=1)
    min_listeners = st.number_input(
        "Min listeners to stake (eligibility floor)", value=config.MIN_LISTENERS,
        min_value=1, step=100,
        help="Exclude artists below this size from being staked at all. Removes "
             "tiny/noise artists (the 1→10 problem). NOT the log floor.",
    )
st.sidebar.caption(
    "Changing any parameter re-runs the engine (cached per parameter set)."
)

long_df, stats_df = load_results(int(seed), int(initial), int(add), float(alpha),
                                 float(kappa), int(min_listeners), bool(adaptive))

dates = stats_df["date"].tolist()
date_to_idx = {d: i for i, d in enumerate(dates)}

# ── Top controls: day + growth metric ────────────────────────────────────────
st.title("🎵 MusicTrade — Historical Backtest")

c_slider, c_metric, c_sort = st.columns([3, 1.4, 1.4])
with c_slider:
    sel_date = st.select_slider("Display day", options=dates, value=dates[-1])
with c_metric:
    metric = st.radio("Growth metric (share-value definition)",
                      ["Log-raw", "Log-average", "Volatility-adjusted"], horizontal=False)
with c_sort:
    sort_by = st.radio("Sort leaderboard by",
                       ["Share value", "Share price WITH dividends"], horizontal=False)

# Growth-metric -> (share column, share-with-dividends column).
METRIC_COLS = {
    "Log-raw": ("share_raw", "share_with_div_raw"),
    "Log-average": ("share_avg", "share_with_div_avg"),
    "Volatility-adjusted": ("share_vol", "share_with_div_vol"),
}
ALPHA_COL = {"Log-raw": "alpha_raw", "Log-average": "alpha_avg", "Volatility-adjusted": "alpha_vol"}
CORR_COL = {"Log-raw": "corr_size_raw", "Log-average": "corr_size_avg", "Volatility-adjusted": "corr_size_vol"}
t = date_to_idx[sel_date]
share_col, share_div_col = METRIC_COLS[metric]
alpha_col, corr_col = ALPHA_COL[metric], CORR_COL[metric]
sort_col = share_div_col if sort_by == "Share price WITH dividends" else share_col

day = long_df[long_df["day_index"] == t].copy()
row_stats = stats_df[stats_df["day_index"] == t].iloc[0]

# ── Top metrics ──────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Stakes in pool (n)", int(row_stats["n_stakes"]))
m2.metric("Distinct artists", int(row_stats["distinct_artists"]))
m3.metric("Pot ($)", f"{row_stats['pot']:.0f}")
m4.metric("Spearman ρ (raw vs avg)",
          "—" if pd.isna(row_stats["spearman_rho"]) else f"{row_stats['spearman_rho']:.3f}")
m5.metric("Kendall τ (raw vs avg)",
          "—" if pd.isna(row_stats["kendall_tau"]) else f"{row_stats['kendall_tau']:.3f}")

st.caption(
    "ρ / τ near 1 → the two growth metrics rank stakes the same way; lower → they disagree."
)

if day.empty:
    st.info("No active stakes on this day yet.")
    st.stop()

# ── Leaderboard ──────────────────────────────────────────────────────────────
st.subheader(f"Leaderboard — top 15 by {sort_by.lower()} ({metric})")
st.caption(
    "Select a row to "
    + ("open that artist's CSV and " if LOCAL_MODE else "")
    + "preview its listener trend below."
)

board = day.sort_values(sort_col, ascending=False).head(15).reset_index(drop=True)
display = pd.DataFrame({
    "Artist Name": board["artist"],
    "Share value": board[share_col],
    "Share price WITH dividends": board[share_div_col],
    "Dividend value (latest Fri)": board["dividend_latest"],
    "Contract start": board["purchase_date"],
    "Held (days)": board["elapsed"].astype(int),
    "Start listeners (L0)": board["L0"].astype(int),
    "Current listeners (Lt)": board["Lt"].astype(int),
    "Log growth": board["log_growth"],
    "Log average growth": board["log_avg"],
    "Daily σ": board["daily_vol"],
    "Vol-adj (Sharpe)": board["vol_adj"],
    "Rank (log-raw)": board["rank_raw"],
    "Rank (log-average)": board["rank_avg"],
    "Rank Δ": board["rank_delta"],
})
event = st.dataframe(
    display.style.format({
        "Share value": "${:.3f}",
        "Share price WITH dividends": "${:.3f}",
        "Dividend value (latest Fri)": "${:+.3f}",
        "Log growth": "{:.4f}",
        "Log average growth": "{:.5f}",
        "Daily σ": "{:.4f}",
        "Vol-adj (Sharpe)": "{:.3f}",
    }).map(_delta_bg, subset=["Rank Δ"]),
    width="stretch",
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="leaderboard",
)

# ── Click-to-open + inline trend preview ─────────────────────────────────────
selected_rows = event.selection.rows if event and event.selection else []
if selected_rows:
    sel = board.iloc[selected_rows[0]]
    sel_mbid, sel_name = sel["mbid"], sel["artist"]

    # Auto-open the CSV once per new selection — local only (it would otherwise
    # run on the hosting server, not the viewer's machine).
    if LOCAL_MODE and st.session_state.get("_last_opened") != sel_mbid:
        ok, msg = open_csv(sel_mbid, app="Microsoft Excel")
        if not ok:  # fall back to the OS default app
            ok, msg = open_csv(sel_mbid)
        st.session_state["_last_opened"] = sel_mbid
        (st.toast if ok else st.warning)(msg)

    artist_df = artist_series(sel_mbid)

    st.markdown(f"### {sel_name}")
    cinfo, cbtns = st.columns([3, 1])
    with cinfo:
        st.caption(f"MBID `{sel_mbid}` · contract start {sel['purchase_date']} · "
                   f"L0 {int(sel['L0'])} → Lt {int(sel['Lt'])} ({int(sel['elapsed'])} days held)")
    with cbtns:
        if LOCAL_MODE:
            if st.button("Open in Excel ↗", width="stretch"):
                ok, msg = open_csv(sel_mbid, app="Microsoft Excel")
                (st.toast if ok else st.warning)(msg)
            if st.button("Reveal in Finder", width="stretch"):
                subprocess.run(["open", "-R", csv_path_for(sel_mbid)], check=False)
        elif artist_df is not None:
            st.download_button("Download CSV ↓",
                               artist_df.to_csv(index=False).encode(),
                               file_name=f"{sel_mbid}.csv", mime="text/csv",
                               width="stretch")

    if artist_df is not None and not artist_df.empty:
        trend = px.line(artist_df, x="Date", y="Listeners",
                        title=f"{sel_name} — daily listeners (full history)")
        trend.add_vline(x=pd.Timestamp(sel["purchase_date"]), line_dash="dash",
                        line_color="green", annotation_text="contract start")
        trend.add_vline(x=pd.Timestamp(sel_date), line_dash="dot",
                        line_color="gray", annotation_text="display day")
        trend.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(trend, width="stretch")
    else:
        st.info("No listener series available for this artist.")

# ── Metric-disagreement section ──────────────────────────────────────────────
left, right = st.columns(2)

with left:
    st.subheader("Biggest rank disagreements today")
    disagree = day.assign(abs_delta=day["rank_delta"].abs()).sort_values(
        "abs_delta", ascending=False
    ).head(10)
    st.dataframe(
        pd.DataFrame({
            "Artist": disagree["artist"],
            "Rank (raw)": disagree["rank_raw"],
            "Rank (avg)": disagree["rank_avg"],
            "Δ": disagree["rank_delta"],
            "Log growth": disagree["log_growth"].round(4),
            "Log avg": disagree["log_avg"].round(5),
        }),
        width="stretch", hide_index=True,
    )

with right:
    st.subheader("Rank vs rank (this day)")
    fig = px.scatter(
        day, x="rank_raw", y="rank_avg",
        hover_data=["artist", "elapsed", "log_growth", "log_avg"],
        labels={"rank_raw": "Rank — log-raw", "rank_avg": "Rank — log-average"},
    )
    lim = max(day["rank_raw"].max(), day["rank_avg"].max())
    fig.add_shape(type="line", x0=1, y0=1, x1=lim, y1=lim,
                  line=dict(dash="dot", color="gray"))
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

# ── Agreement over time ──────────────────────────────────────────────────────
st.subheader("Metric agreement over the season")
agg = stats_df.melt(
    id_vars=["date"], value_vars=["spearman_rho", "kendall_tau"],
    var_name="metric", value_name="correlation",
).replace({"spearman_rho": "Spearman ρ", "kendall_tau": "Kendall τ"})
agg["date"] = pd.to_datetime(agg["date"])  # date axis (not categorical) so add_vline works
line = px.line(agg, x="date", y="correlation", color="metric")
line.add_vline(x=pd.Timestamp(sel_date), line_dash="dash", line_color="gray")
line.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_range=[0, 1.02])
st.plotly_chart(line, width="stretch")

# ── Contract-length / start-date analysis ────────────────────────────────────
from scipy import stats as _scipy_stats  # local import keeps the header tidy

st.header("Contract length & start-date — is any holding length favored?")
st.caption(
    "Across ALL active stakes on the displayed day, split into top-25% vs the rest "
    f"by «{sort_by}» ({metric}). If the system were fair to all contract lengths, "
    "the two start-date distributions would overlap and the rank↔length correlation "
    "would sit near 0."
)

day_plot = day.copy()
day_plot["Contract start"] = pd.to_datetime(day_plot["purchase_date"])
thr = day_plot[sort_col].quantile(0.75)
day_plot["Performance"] = np.where(day_plot[sort_col] >= thr, "Top 25%", "Rest")

# Quantify favoritism: Spearman between holding length and the share metric.
if len(day_plot) >= 3 and day_plot["elapsed"].nunique() > 1 and day_plot[sort_col].nunique() > 1:
    rho_len = _scipy_stats.spearmanr(day_plot["elapsed"], day_plot[sort_col]).correlation
else:
    rho_len = float("nan")

q1, q2, q3 = st.columns(3)
q1.metric("Spearman: holding length ↔ share value",
          "—" if pd.isna(rho_len) else f"{rho_len:+.3f}",
          help="≈0 → length-neutral. >0 → longer-held stakes score higher; <0 → shorter favored.")
q2.metric("Median hold — Top 25%", f"{int(day_plot.loc[day_plot.Performance=='Top 25%','elapsed'].median())} d"
          if (day_plot.Performance=='Top 25%').any() else "—")
q3.metric("Median hold — Rest", f"{int(day_plot.loc[day_plot.Performance=='Rest','elapsed'].median())} d"
          if (day_plot.Performance=='Rest').any() else "—")

ca, cb = st.columns(2)
with ca:
    h = px.histogram(day_plot, x="Contract start", color="Performance", barmode="overlay",
                     nbins=40, title="Contract start dates, by performance tier")
    h.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(h, width="stretch")
with cb:
    b = px.box(day_plot, x="Performance", y="elapsed", points="all",
               labels={"elapsed": "Held (days)"}, title="Holding length by tier")
    b.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(b, width="stretch")

st.caption(
    "Tip: watch this while scrubbing the day slider — a stable near-zero correlation "
    "over the whole season is the evidence that no contract length is structurally favored."
)

# ── Start-listeners (L0) distribution & KAPPA sensitivity ─────────────────────
st.header("Start-listeners (L0) distribution")
st.caption(
    "The **overall** L0 distribution is fixed by SEED — KAPPA does not change which "
    "stakes exist. What moves with KAPPA is the L0 mix of the **winners**: change the "
    "KAPPA slider in the sidebar and watch the top-performers' distribution shift "
    "(does a bigger dividend budget reward larger or smaller starting artists?)."
)

top_n = max(15, int(len(day) * 0.10))
top_perf = day.sort_values(share_div_col, ascending=False).head(top_n)
combo = pd.concat([
    day[["L0"]].assign(Group="All active"),
    top_perf[["L0"]].assign(Group=f"Top performers (n={top_n}, by share+div)"),
])

k1, k2, k3 = st.columns(3)
k1.metric("KAPPA (current)", f"{float(kappa):.2f}")
k2.metric("Median L0 — all active", f"{int(day['L0'].median())}")
k3.metric("Median L0 — top performers", f"{int(top_perf['L0'].median())}",
          delta=f"{int(top_perf['L0'].median()) - int(day['L0'].median())} vs all")

hb = log_binned_counts({
    "All active": day["L0"],
    f"Top performers (n={top_n})": top_perf["L0"],
})
hist = px.bar(hb, x="log10_x", y="count", color="Group", barmode="overlay",
              title="Start listeners L0 (log-scaled x): all active vs winners")
# Relabel the log10 axis with human-readable listener counts.
_tickvals = [0, 1, 2, 3, 4, 5, 6]
_ticktext = ["1", "10", "100", "1k", "10k", "100k", "1M"]
hist.update_xaxes(tickvals=_tickvals, ticktext=_ticktext, title="Start listeners (L0)")
hist.update_yaxes(title="Stakes")
hist.update_traces(marker_line_width=0, opacity=0.7)
hist.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0))
st.plotly_chart(hist, width="stretch")

# ── Size-fairness: alpha & size↔score correlation over time ───────────────────
st.header("Size-fairness: α and size↔score correlation")
st.caption(
    "Goal: make a stake's payout independent of the artist's starting size. "
    "corr(size, score) ≈ 0 means large and small artists compete fairly. With "
    "**Daily-optimal α** on, α is solved each day to drive that correlation to 0."
)

af1, af2, af3 = st.columns(3)
af1.metric("Mode", "Daily-optimal α" if adaptive else f"Fixed α = {alpha:.3f}")
af2.metric(f"α applied today · {metric}", f"{row_stats[alpha_col]:.3f}")
af3.metric(f"corr(size, score) today · {metric}",
           "—" if pd.isna(row_stats[corr_col]) else f"{row_stats[corr_col]:+.3f}",
           help="≈0 → score is independent of artist size (fair). "
                ">0 favors large artists; <0 favors small.")

_METRIC_RENAME = {"alpha_raw": "Log-raw", "alpha_avg": "Log-average", "alpha_vol": "Volatility-adj",
                  "corr_size_raw": "Log-raw", "corr_size_avg": "Log-average", "corr_size_vol": "Volatility-adj"}
afc, cfc = st.columns(2)
with afc:
    adf = stats_df.melt(id_vars=["date"], value_vars=["alpha_raw", "alpha_avg", "alpha_vol"],
                        var_name="metric", value_name="alpha").replace(_METRIC_RENAME)
    adf["date"] = pd.to_datetime(adf["date"])
    af = px.line(adf, x="date", y="alpha", color="metric", title="Applied α over time")
    af.add_vline(x=pd.Timestamp(sel_date), line_dash="dash", line_color="gray")
    af.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(af, width="stretch")
with cfc:
    cdf = stats_df.melt(id_vars=["date"], value_vars=["corr_size_raw", "corr_size_avg", "corr_size_vol"],
                        var_name="metric", value_name="corr").replace(_METRIC_RENAME)
    cdf["date"] = pd.to_datetime(cdf["date"])
    cf = px.line(cdf, x="date", y="corr", color="metric", title="corr(size, score) over time")
    cf.add_hline(y=0, line_dash="dot", line_color="gray")
    cf.add_vline(x=pd.Timestamp(sel_date), line_dash="dash", line_color="gray")
    cf.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0), yaxis_range=[-1, 1])
    st.plotly_chart(cf, width="stretch")
st.caption(
    "Toggle **Daily-optimal α** and watch the right chart collapse toward 0. "
    "Raising the min-listeners floor (sidebar) pushes the size-neutral α toward 0 "
    "on its own — the floor and α solve the same problem."
)
