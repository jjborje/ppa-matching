"""
24/7 Hourly PPA Matching Explorer — Streamlit App
==================================================
Analyses how well a portfolio of renewable and nuclear PPAs covers
electricity consumption on an hour-by-hour basis, versus the simpler
annual matching approach.

The model:
  - Uses actual ENTSO-E hourly generation data as the PPA production profile.
  - The user sets what share of annual consumption each PPA source covers.
  - Each hour: clean delivery = actual_gen_h × (PPA_volume / annual_gen).
  - Hourly matching rate = min(clean delivery, consumption) / consumption.
  - The gap between annual matching claim and actual hourly rate is the key finding.

Run with:  streamlit run emission_factors_web.py
"""

import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

try:
    from entsoe import EntsoePandasClient
except ImportError:
    st.error("'entsoe-py' is not installed. Run: pip install entsoe-py")
    st.stop()

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(SCRIPT_DIR, "data")
YEAR       = 2025

# ── Clean PPA sources (excludes fossil and pumped storage as a consumer) ──────
CLEAN_SOURCES = [
    "Wind Onshore",
    "Wind Offshore",
    "Solar",
    "Nuclear",
    "Hydro Run-of-river and poundage",
    "Hydro Water Reservoir",
    "Biomass",
    "Other renewable",
    "Geothermal",
    "Marine",
]

# ── Consistent colors ─────────────────────────────────────────────────────────
SOURCE_COLORS = {
    "Wind Onshore":                    "#00BFFF",
    "Wind Offshore":                   "#87CEEB",
    "Solar":                           "#FFD700",
    "Nuclear":                         "#FF69B4",
    "Hydro Run-of-river and poundage": "#1E90FF",
    "Hydro Water Reservoir":           "#00008B",
    "Biomass":                         "#228B22",
    "Other renewable":                 "#32CD32",
    "Geothermal":                      "#DC143C",
    "Marine":                          "#00CED1",
}

# ── EU Bidding Zones ──────────────────────────────────────────────────────────
EU_BIDDING_ZONES = {
    "AT":     "Austria",
    "BE":     "Belgium",
    "BG":     "Bulgaria",
    "CZ":     "Czech Republic",
    "DE_LU":  "Germany-Luxembourg",
    "DK_1":   "Denmark West",
    "DK_2":   "Denmark East",
    "EE":     "Estonia",
    "ES":     "Spain",
    "FI":     "Finland",
    "FR":     "France",
    "GR":     "Greece",
    "HR":     "Croatia",
    "HU":     "Hungary",
    "IE_SEM": "Ireland (SEM)",
    "IT_CNOR":"Italy Centre-North",
    "IT_CSUD":"Italy Centre-South",
    "IT_NORD":"Italy North",
    "IT_SARD":"Italy Sardinia",
    "IT_SICI":"Italy Sicily",
    "IT_SUD": "Italy South",
    "LT":     "Lithuania",
    "LV":     "Latvia",
    "NL":     "Netherlands",
    "NO_1":   "Norway 1",
    "NO_2":   "Norway 2",
    "NO_3":   "Norway 3",
    "NO_4":   "Norway 4",
    "NO_5":   "Norway 5",
    "PL":     "Poland",
    "PT":     "Portugal",
    "RO":     "Romania",
    "SE_1":   "Sweden 1",
    "SE_2":   "Sweden 2",
    "SE_3":   "Sweden 3",
    "SE_4":   "Sweden 4",
    "SI":     "Slovenia",
    "SK":     "Slovakia",
}

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

# ── Pre-loaded demo zones (parquet files committed to GitHub repo) ─────────────
# Users can explore these instantly without an API key.
# All other zones require an ENTSO-E API key to fetch on demand.
DEMO_ZONES = ["SE_2", "SE_3", "FI", "NO_1", "NO_2",
              "DK_1", "DK_2", "DE_LU", "FR", "NL"]


# ═════════════════════════════════════════════════════════════════════════════
# Data helpers
# ═════════════════════════════════════════════════════════════════════════════

def parquet_path(zone):
    return os.path.join(DATA_DIR, f"gen_{zone}_{YEAR}.parquet")

def data_is_cached(zone):
    return os.path.exists(parquet_path(zone))

def load_zone(zone):
    return pd.read_parquet(parquet_path(zone))

def fetch_and_cache(zone, api_key):
    os.makedirs(DATA_DIR, exist_ok=True)
    client = EntsoePandasClient(api_key=api_key)
    start  = pd.Timestamp(f"{YEAR}-01-01", tz="Europe/Brussels")
    end    = pd.Timestamp(f"{YEAR+1}-01-01", tz="Europe/Brussels")
    gen_df = client.query_generation(zone, start=start, end=end)
    if isinstance(gen_df, tuple):
        gen_df = gen_df[0]
    if isinstance(gen_df.columns, pd.MultiIndex):
        gen_df.columns = gen_df.columns.get_level_values(0)
    gen_df = gen_df.T.groupby(level=0).mean().T
    gen_df = gen_df.dropna(how="all").resample("h").mean().dropna(how="all")
    gen_df.to_parquet(parquet_path(zone))
    return gen_df

def apply_time_filter(df, month, week_of_month, weekday, hour_range):
    mask = pd.Series(True, index=df.index)
    if month != "All":
        mask &= df.index.month == (MONTH_NAMES.index(month) + 1)
    if week_of_month != "All":
        wn = int(week_of_month.split()[1])
        mask &= ((df.index.day - 1) // 7 + 1) == wn
    if weekday != "All":
        day_map = {"Mon":0,"Tue":1,"Wed":2,"Thu":3,"Fri":4,"Sat":5,"Sun":6}
        mask &= df.index.dayofweek == day_map[weekday]
    mask &= (df.index.hour >= hour_range[0]) & (df.index.hour <= hour_range[1])
    return df[mask]


# ═════════════════════════════════════════════════════════════════════════════
# Core matching model
# ═════════════════════════════════════════════════════════════════════════════

def make_consumption(index, mode, mw=1.0, uploaded_series=None):
    """
    Returns a Series of MWh consumption per hour aligned to `index`.

    mode options:
      "Flat (24/7)"              — mw MWh every hour of the year
      "Office hours (09-18 weekdays)" — mw MWh during 09:00-17:59 Mon-Fri, 0 otherwise
      "Upload hourly profile"    — uses uploaded_series (MWh per hour), reindexed to index
    """
    if mode == "Flat (24/7)":
        return pd.Series(float(mw), index=index)

    elif mode == "Office hours (09-18 weekdays)":
        on = (index.hour >= 9) & (index.hour < 18) & (index.dayofweek < 5)
        return pd.Series(on.astype(float) * float(mw), index=index)

    else:  # Upload hourly profile
        if uploaded_series is None:
            # Fall back to flat if nothing uploaded yet
            return pd.Series(float(mw), index=index)
        # Reindex uploaded data to match the generation index.
        # Forward-fill small gaps, zero-fill anything outside the uploaded range.
        aligned = uploaded_series.reindex(index, method="nearest", tolerance="30min")
        aligned = aligned.fillna(0.0)
        return aligned


def parse_uploaded_consumption(uploaded_file, reference_index):
    """
    Parses an uploaded CSV file into an hourly MWh Series aligned to reference_index.

    Accepted formats:
      A) Two columns: timestamp (any parseable format) + MWh values
      B) One column:  MWh values only — assumed to start at 2025-01-01 00:00 UTC+1,
                      one row per hour

    Returns a pd.Series with a timezone-aware DatetimeIndex, or None on failure.
    """
    try:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip()

        if df.shape[1] >= 2:
            # First column = timestamps, second = MWh
            ts_col  = df.columns[0]
            mwh_col = df.columns[1]
            df[ts_col] = pd.to_datetime(df[ts_col], utc=False)
            # If no timezone info, assume Europe/Brussels
            if df[ts_col].dt.tz is None:
                df[ts_col] = df[ts_col].dt.tz_localize("Europe/Brussels",
                                                         ambiguous="infer",
                                                         nonexistent="shift_forward")
            else:
                df[ts_col] = df[ts_col].dt.tz_convert("Europe/Brussels")
            series = df.set_index(ts_col)[mwh_col].astype(float)
        else:
            # Single column: MWh values, build hourly index from start of year
            mwh_col = df.columns[0]
            start   = pd.Timestamp(f"{YEAR}-01-01", tz="Europe/Brussels")
            idx     = pd.date_range(start, periods=len(df), freq="h")
            series  = pd.Series(df[mwh_col].astype(float).values, index=idx)

        # Resample to hourly if finer granularity
        series = series.resample("h").sum()
        return series

    except Exception as e:
        return str(e)   # Return error string so caller can show it


def compute_matching(full_df, window_df, ppa_shares, full_consumption, window_consumption):
    """
    Computes hourly PPA coverage and matching rates.

    Parameters
    ----------
    full_df           : full-year generation DataFrame (for scaling PPA volumes)
    window_df         : filtered window DataFrame (what we're analysing)
    ppa_shares        : dict {source: fraction of annual consumption, e.g. 0.4 = 40%}
    full_consumption  : Series of MWh/hour for the full year (for PPA scaling)
    window_consumption: Series of MWh/hour for the display window

    Returns
    -------
    result_df : DataFrame with columns:
                  consumption, coverage, ppa_<source>, surplus, shortfall, match_rate
    """
    annual_consumption_mwh = float(full_consumption.sum())

    result = pd.DataFrame(index=window_df.index)
    result["consumption"] = window_consumption.values

    total_coverage = pd.Series(0.0, index=window_df.index)

    for source, share in ppa_shares.items():
        if share == 0 or source not in full_df.columns:
            continue
        annual_gen = full_df[source].sum()   # MWh generated in full year
        if annual_gen <= 0:
            continue
        # PPA volume = share × your total annual consumption (in MWh)
        ppa_volume = share * annual_consumption_mwh
        # Scale: how much of the zone's generation fleet you "own"
        scale      = ppa_volume / annual_gen
        col = window_df[source] * scale if source in window_df.columns else pd.Series(0.0, index=window_df.index)
        result[f"ppa_{source}"] = col.values
        total_coverage += col.values

    wc = pd.Series(window_consumption.values, index=window_df.index)

    result["coverage"]  = total_coverage
    result["surplus"]   = (total_coverage - wc).clip(lower=0)
    result["shortfall"] = (wc - total_coverage).clip(lower=0)
    result["match_rate"] = (
        np.minimum(total_coverage, wc) / wc.replace(0, np.nan)
    ).fillna(np.nan)

    return result


def summary_metrics(result_df, ppa_shares):
    """Compute the headline KPI numbers."""
    on = result_df["consumption"] > 0   # hours when consumption is non-zero

    annual_claim    = sum(ppa_shares.values()) * 100           # % claimed under annual matching
    hourly_rate     = result_df.loc[on, "match_rate"].mean() * 100
    fully_covered   = (result_df.loc[on, "match_rate"] >= 1.0).sum()
    shortfall_hours = (result_df.loc[on, "match_rate"] < 1.0).sum()
    zero_hours      = (result_df.loc[on, "match_rate"] == 0).sum()
    matching_gap    = annual_claim - hourly_rate

    return {
        "Annual claim (%)":        round(annual_claim, 1),
        "Hourly matching rate (%)":round(hourly_rate, 1),
        "Matching gap (pp)":       round(matching_gap, 1),
        "Hours fully covered":     int(fully_covered),
        "Hours with shortfall":    int(shortfall_hours),
        "Hours with zero coverage":int(zero_hours),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Streamlit App
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="24/7 PPA Matching Explorer",
    page_icon="⚡",
    layout="wide",
)

st.title(f"⚡ 24/7 Hourly PPA Matching Explorer — {YEAR}")
st.markdown(
    "Design a portfolio of **renewable and nuclear PPAs** and see how well they cover "
    "consumption **hour by hour** — versus the simpler annual matching claim. "
    "Generation data from [ENTSO-E Transparency Platform](https://transparency.entsoe.eu)."
)
st.info(
    "**10 EU bidding zones pre-loaded** — no account needed. "
    "Select a zone in the sidebar and adjust the PPA sliders to explore. "
    "Other zones can be fetched with an ENTSO-E API key.",
    icon="💡",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # ── Zone ──────────────────────────────────────────────────────────────
    st.header("🗺️ Zone")

    # Build zone list: demo zones first (marked ✅), then the rest
    def zone_label(z):
        tag = "✅ " if z in DEMO_ZONES else "🔑 "
        return f"{tag}{z} — {EU_BIDDING_ZONES[z]}"

    all_zones    = DEMO_ZONES + [z for z in EU_BIDDING_ZONES if z not in DEMO_ZONES]
    default_idx  = all_zones.index("DE_LU")

    zone = st.selectbox(
        "Bidding zone",
        all_zones,
        format_func=zone_label,
        index=default_idx,
    )
    st.caption("✅ Pre-loaded  ·  🔑 Requires ENTSO-E API key")

    cached = data_is_cached(zone)
    if cached:
        st.success(f"✅ {YEAR} data ready")
    else:
        st.warning(f"No data for {zone} yet")
        with st.expander("🔑 Fetch with ENTSO-E API key"):
            st.markdown(
                "Register free at [transparency.entsoe.eu](https://transparency.entsoe.eu) "
                "and email `transparency@entsoe.eu` to request API access."
            )
            api_key = st.text_input("API key", type="password")
            if st.button("📡 Fetch full year 2025", type="primary"):
                if not api_key:
                    st.error("API key required")
                else:
                    with st.spinner(f"Fetching {zone} for {YEAR}…"):
                        try:
                            fetch_and_cache(zone, api_key)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
        st.stop()

    st.markdown("---")

    # ── Consumption profile ────────────────────────────────────────────────
    st.header("🏢 Consumption Profile")
    profile = st.radio(
        "Load shape",
        ["Flat (24/7)", "Office hours (09-18 weekdays)", "Upload hourly profile"],
    )

    if profile in ("Flat (24/7)", "Office hours (09-18 weekdays)"):
        load_mw = st.number_input(
            "Consumption (MW)",
            min_value=0.1, max_value=10000.0,
            value=1.0, step=0.5, format="%.1f",
            help="Your constant load in MW. 1 MW = 8,760 MWh/year.",
        )
        uploaded_series = None

    else:  # Upload
        load_mw = 1.0   # not used but keep a default
        st.caption(
            "Upload a CSV with hourly MWh for 2025.\n\n"
            "**Format A** — two columns: `timestamp, MWh`\n\n"
            "**Format B** — one column: `MWh` only (8,760 rows, "
            "starting 2025-01-01 00:00)."
        )
        uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

        if uploaded_file is not None:
            result = parse_uploaded_consumption(uploaded_file, None)
            if isinstance(result, str):
                st.error(f"Could not parse file: {result}")
                uploaded_series = None
            else:
                uploaded_series = result
                st.success(
                    f"✅ Loaded {len(uploaded_series):,} hours  "
                    f"| Total: {uploaded_series.sum():,.0f} MWh  "
                    f"| Avg: {uploaded_series.mean():.2f} MWh/h"
                )
                # Preview chart
                preview = uploaded_series.resample("D").sum().reset_index()
                preview.columns = ["Date", "MWh"]
                st.altair_chart(
                    alt.Chart(preview)
                    .mark_area(color="#4682B4", opacity=0.7)
                    .encode(x="Date:T", y="MWh:Q")
                    .properties(height=120, title="Uploaded profile (daily MWh)"),
                    use_container_width=True,
                )
                st.session_state["uploaded_series"] = uploaded_series
        else:
            # Restore from session if user navigates away and back
            uploaded_series = st.session_state.get("uploaded_series", None)
            if uploaded_series is None:
                st.info("No file uploaded yet — using flat 1 MW as fallback.")

    st.markdown("---")

    # ── Time window for display ────────────────────────────────────────────
    st.header("🗓️ Display Window")
    st.caption("Zoom in on a period. PPA volumes are always annual.")
    month        = st.selectbox("Month",        ["All"] + MONTH_NAMES)
    week_of_month= st.selectbox("Week of month",["All","Week 1","Week 2","Week 3","Week 4"]) if month != "All" else "All"
    weekday      = st.selectbox("Day of week",  ["All","Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
    hour_range   = st.slider("Hour of day", 0, 23, (0, 23))


# ── Load data ─────────────────────────────────────────────────────────────────
full_df   = load_zone(zone)
all_clean = [s for s in CLEAN_SOURCES if s in full_df.columns and full_df[s].sum() > 0]
window_df = apply_time_filter(full_df, month, week_of_month, weekday, hour_range)

window_parts = []
if month        != "All": window_parts.append(month)
if week_of_month!= "All": window_parts.append(week_of_month.lower())
if weekday      != "All": window_parts.append(weekday)
if hour_range   != (0,23): window_parts.append(f"{hour_range[0]:02d}:00–{hour_range[1]+1:02d}:00")
window_label = ", ".join(window_parts) if window_parts else "Full year"

st.subheader(f"{zone} — {EU_BIDDING_ZONES[zone]}  ·  {window_label}  ·  {len(window_df):,} hours")

if window_df.empty:
    st.warning("No data for this filter combination.")
    st.stop()


# ═════════════════════════════════════════════════════════════════════════════
# Build consumption series first — needed for PPA context numbers
# ═════════════════════════════════════════════════════════════════════════════

# Full-year consumption (used to scale PPA volumes to the right annual MWh target)
full_consumption   = make_consumption(full_df.index,   profile, load_mw, uploaded_series)
# Window consumption (used hour-by-hour in the matching calculation)
window_consumption = make_consumption(window_df.index, profile, load_mw, uploaded_series)

if window_consumption.sum() == 0:
    st.warning("Consumption is zero for this window — check your profile or time filter.")
    st.stop()

annual_consumption_mwh = float(full_consumption.sum())

# ═════════════════════════════════════════════════════════════════════════════
# PPA Portfolio Designer
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("### 🎛️ PPA Portfolio — share of annual consumption covered per source")
st.caption(
    "Each slider sets how many % of your annual consumption a PPA with that source covers. "
    "Sliders are independent — total can exceed 100% (overcoverage strategy). "
    "The table below shows the implied PPA volume and its scale relative to the zone's actual generation."
)

# Annual generation per clean source in this zone (from ENTSO-E actual data)
annual_clean       = {s: full_df[s].sum() for s in all_clean}   # MWh
annual_total_clean = sum(annual_clean.values())

# Show sliders in a 3-column grid
slider_cols = st.columns(3)
ppa_shares  = {}  # {source: fraction (0-1)}

for i, source in enumerate(all_clean):
    with slider_cols[i % 3]:
        pct_avail = annual_clean[source] / annual_total_clean * 100 if annual_total_clean > 0 else 0
        val = st.slider(
            source,
            min_value=0, max_value=150, value=0, step=5,
            help=f"This source produced {annual_clean[source]:,.0f} MWh in {YEAR} "
                 f"({pct_avail:.0f}% of zone clean generation).",
            key=f"ppa_{source}",
        )
        ppa_shares[source] = val / 100.0

total_ppa_pct = sum(ppa_shares.values()) * 100

# ── PPA context table ─────────────────────────────────────────────────────────
# Show for sources where the slider > 0
active_ppas = {s: v for s, v in ppa_shares.items() if v > 0}

if active_ppas:
    context_rows = []
    for source, share in active_ppas.items():
        ppa_vol      = share * annual_consumption_mwh          # MWh/year buyer needs
        zone_gen     = annual_clean.get(source, 0)             # MWh/year zone produces
        pct_of_zone  = ppa_vol / zone_gen * 100 if zone_gen > 0 else float("inf")
        context_rows.append({
            "Source":                    source,
            "Slider (% of consumption)": f"{share*100:.0f}%",
            "PPA volume (MWh/year)":     f"{ppa_vol:,.0f}",
            "Zone generation (MWh/year)":f"{zone_gen:,.0f}",
            "Your share of zone output": f"{pct_of_zone:.2f}%",
            "Realistic?":                "✅" if pct_of_zone <= 20 else
                                         "⚠️ Large" if pct_of_zone <= 50 else
                                         "❌ Implausible",
        })

    context_df = pd.DataFrame(context_rows)
    st.dataframe(context_df, hide_index=True, use_container_width=True)
    st.caption(
        "**Your share of zone output** = your PPA volume ÷ what the zone actually generated from that source. "
        "✅ ≤ 20% is comfortably realistic for a single buyer. "
        "⚠️ 20–50% is large but possible for industrial-scale buyers. "
        "❌ > 50% would mean one buyer controls the majority of a source — implausible in practice."
    )

result_df = compute_matching(full_df, window_df, ppa_shares, full_consumption, window_consumption)
metrics   = summary_metrics(result_df, ppa_shares)

# ── KPI row ───────────────────────────────────────────────────────────────────
st.markdown("---")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total PPA coverage",  f"{total_ppa_pct:.0f}%",
          help="Sum of all slider values — your annual matching claim")
k2.metric("Annual matching claim", f"{metrics['Annual claim (%)']:.0f}%",
          help="What you'd claim under simple annual matching")
k3.metric("Actual hourly rate",  f"{metrics['Hourly matching rate (%)']:.0f}%",
          delta=f"{-metrics['Matching gap (pp)']:.1f} pp vs claim",
          delta_color="inverse",
          help="Average % of consumption actually covered each hour")
k4.metric("Matching gap",        f"{metrics['Matching gap (pp)']:.1f} pp",
          help="How much hourly matching underperforms the annual claim")
k5.metric("Hours fully covered", f"{metrics['Hours fully covered']:,}",
          help="Hours where clean delivery ≥ consumption")
k6.metric("Hours with shortfall",f"{metrics['Hours with shortfall']:,}",
          help="Hours where clean delivery < consumption")

st.markdown("---")


# ═════════════════════════════════════════════════════════════════════════════
# Charts
# ═════════════════════════════════════════════════════════════════════════════
left, right = st.columns([3, 2], gap="large")


# ── LEFT: Hourly matching rate + coverage chart ───────────────────────────────
with left:

    # Resample for readability
    plot = result_df[["consumption","coverage","match_rate"]].copy()
    if len(plot) > 14 * 24:
        plot = plot.resample("D").agg(
            {"consumption":"sum", "coverage":"sum", "match_rate":"mean"}
        )
        time_label = "Daily"
    elif len(plot) > 48:
        plot = plot.resample("3h").agg(
            {"consumption":"sum", "coverage":"sum", "match_rate":"mean"}
        )
        time_label = "3-hourly"
    else:
        time_label = "Hourly"

    # ── Matching rate over time ──
    st.subheader("📈 Hourly Matching Rate")
    st.caption(f"Min(clean delivery, consumption) / consumption — {time_label} avg")

    match_plot = plot["match_rate"].clip(upper=1.0).reset_index()
    match_plot.columns = ["Timestamp", "Matching rate"]
    match_plot["Matching rate"] *= 100

    avg_match = metrics["Hourly matching rate (%)"]

    match_line = (
        alt.Chart(match_plot)
        .mark_area(color="#2ca02c", opacity=0.6, line={"color":"#2ca02c"})
        .encode(
            x=alt.X("Timestamp:T", title=""),
            y=alt.Y("Matching rate:Q", title="Matching rate (%)",
                     scale=alt.Scale(domain=[0, 100])),
            tooltip=["Timestamp:T", alt.Tooltip("Matching rate:Q", format=".1f")],
        )
    )
    avg_rule = (
        alt.Chart(pd.DataFrame({"y": [avg_match]}))
        .mark_rule(color="orange", strokeDash=[6,3], strokeWidth=2)
        .encode(y="y:Q")
    )
    st.altair_chart((match_line + avg_rule).properties(height=250),
                    use_container_width=True)

    # ── Coverage vs consumption stacked ──
    st.subheader("📊 Clean Delivery vs Consumption")
    st.caption("Orange = shortfall (uncovered consumption), Blue = matched, Green = surplus (excess clean)")

    cov_plot = plot[["consumption","coverage"]].copy()
    cov_plot["matched"]   = np.minimum(cov_plot["consumption"], cov_plot["coverage"])
    cov_plot["shortfall"] = (cov_plot["consumption"] - cov_plot["coverage"]).clip(lower=0)
    cov_plot["surplus"]   = (cov_plot["coverage"]    - cov_plot["consumption"]).clip(lower=0)

    bar_data = cov_plot[["matched","shortfall","surplus"]].reset_index().melt(
        id_vars=cov_plot.index.name or "index",
        var_name="Type",
        value_name="Value",
    )
    bar_data.rename(columns={bar_data.columns[0]: "Timestamp"}, inplace=True)

    color_map = {"matched":"#2ca02c", "shortfall":"#ff7f0e", "surplus":"#1f77b4"}

    cov_chart = (
        alt.Chart(bar_data)
        .mark_area()
        .encode(
            x="Timestamp:T",
            y=alt.Y("Value:Q", stack="zero", title="Units of consumption"),
            color=alt.Color(
                "Type:N",
                scale=alt.Scale(
                    domain=list(color_map.keys()),
                    range=list(color_map.values()),
                ),
                legend=alt.Legend(title=""),
            ),
            tooltip=["Timestamp:T","Type:N",
                     alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(height=220)
    )
    st.altair_chart(cov_chart, use_container_width=True)


# ── RIGHT: Heatmap + distribution ────────────────────────────────────────────
with right:

    # ── Heatmap: Day-of-year × Hour ──────────────────────────────────────
    st.subheader("🕐 Clean Coverage — Full Year Heatmap")
    st.caption(
        "Each cell = one specific hour on one specific day (8,760 cells). "
        "X axis = day of year, Y axis = hour of day. "
        "Always uses flat consumption so the pattern reflects PPA generation only. "
        "Dark green = fully covered, red = uncovered, grey = no data."
    )

    if any(v > 0 for v in ppa_shares.values()):
        # Compute full-year matching with flat consumption = 1
        flat_ones = pd.Series(1.0, index=full_df.index)
        hm_result = compute_matching(full_df, full_df, ppa_shares, flat_ones, flat_ones)
        hm_src    = (hm_result["match_rate"] * 100).clip(upper=100)

        # Build a DataFrame with one row per hour: day-of-year + hour-of-day
        hm_df = pd.DataFrame({
            "match_rate": hm_src.values,
            "Hour":       hm_src.index.hour,
            "Day":        hm_src.index.dayofyear,   # 1–365
            # Keep a readable date label for the tooltip
            "Date":       hm_src.index.strftime("%d %b"),
        }).dropna(subset=["match_rate"])

        color_enc = alt.Color(
            "match_rate:Q",
            scale=alt.Scale(domain=[0, 100], scheme="redyellowgreen"),
            title="Match %",
            legend=alt.Legend(gradientLength=200, orient="bottom"),
        )

        # Month boundary lines — vertical rules at day 1 of each month
        month_starts = (
            pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="MS")
            .dayofyear.tolist()
        )
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        month_df = pd.DataFrame({
            "Day":   month_starts,
            "Label": month_labels,
        })

        heatmap = (
            alt.Chart(hm_df)
            .mark_rect()
            .encode(
                x=alt.X(
                    "Day:O",
                    title="Day of year",
                    axis=alt.Axis(
                        # Only label the month-start days to avoid clutter
                        values=month_starts,
                        labelExpr=(
                            "['','Jan','Feb','Mar','Apr','May','Jun',"
                            "'Jul','Aug','Sep','Oct','Nov','Dec']"
                            "[indexof([1,32,60,91,121,152,182,213,244,274,305,335],"
                            "datum.value)]"
                        ),
                        labelAngle=0,
                    ),
                ),
                y=alt.Y(
                    "Hour:O",
                    title="Hour of day",
                    scale=alt.Scale(domain=list(range(24))),
                    sort="ascending",
                ),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("Date:N", title="Date"),
                    alt.Tooltip("Hour:O", title="Hour"),
                    alt.Tooltip("match_rate:Q", format=".1f", title="Match %"),
                ],
            )
            .properties(height=420)
        )

        st.altair_chart(heatmap, use_container_width=True)
    else:
        st.info("Set at least one PPA slider above 0% to see the heatmap.")

    # ── Distribution of hourly matching rates ──
    st.subheader("📉 Distribution of Hourly Matching Rates")

    dist_data = (result_df[result_df["consumption"] > 0]["match_rate"].dropna() * 100).clip(upper=100)

    if len(dist_data) > 0:
        hist_df = pd.DataFrame({"Match rate (%)": dist_data.values})

        hist = (
            alt.Chart(hist_df)
            .mark_bar(color="#2ca02c", opacity=0.8)
            .encode(
                x=alt.X("Match rate (%):Q",
                          bin=alt.Bin(step=5),
                          title="Hourly matching rate (%)"),
                y=alt.Y("count()", title="Number of hours"),
                tooltip=[alt.Tooltip("Match rate (%):Q", bin=alt.Bin(step=5)),
                          "count()"],
            )
            .properties(height=220)
        )
        st.altair_chart(hist, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PPA source breakdown (how each source contributes)
# ═════════════════════════════════════════════════════════════════════════════
if any(v > 0 for v in ppa_shares.values()):
    st.markdown("---")
    st.subheader("🔋 PPA Source Breakdown")

    src_cols = [f"ppa_{s}" for s in all_clean if ppa_shares.get(s,0) > 0 and f"ppa_{s}" in result_df.columns]

    if src_cols:
        src_plot = result_df[src_cols].copy()
        if len(src_plot) > 14 * 24:
            src_plot = src_plot.resample("D").mean()
        elif len(src_plot) > 48:
            src_plot = src_plot.resample("3h").mean()

        src_long = src_plot.reset_index().melt(
            id_vars=src_plot.index.name or "index",
            var_name="Source", value_name="Delivery",
        )
        src_long.rename(columns={src_long.columns[0]: "Timestamp"}, inplace=True)
        src_long["Source"] = src_long["Source"].str.replace("ppa_", "", regex=False)

        color_domain = [s for s in all_clean if ppa_shares.get(s,0) > 0]
        color_range  = [SOURCE_COLORS.get(s, "#C0C0C0") for s in color_domain]

        src_area = (
            alt.Chart(src_long)
            .mark_area()
            .encode(
                x="Timestamp:T",
                y=alt.Y("Delivery:Q", stack="zero",
                         title="Hourly delivery (units of consumption)"),
                color=alt.Color(
                    "Source:N",
                    scale=alt.Scale(domain=color_domain, range=color_range),
                    legend=alt.Legend(title="PPA source"),
                ),
                tooltip=["Timestamp:T","Source:N",
                          alt.Tooltip("Delivery:Q", format=".3f")],
            )
            .properties(height=250)
        )
        st.altair_chart(src_area, use_container_width=True)


# ── Download ──────────────────────────────────────────────────────────────────
st.markdown("---")
export_df = result_df[["consumption","coverage","surplus","shortfall","match_rate"]].copy()
export_df["match_rate"] = (export_df["match_rate"] * 100).round(1)
export_df.columns      = ["Consumption (MWh)","Clean coverage (MWh)",
                           "Surplus (MWh)","Shortfall (MWh)","Match rate (%)"]

st.download_button(
    "💾 Download hourly results (CSV)",
    data=export_df.to_csv(),
    file_name=f"ppa_matching_{zone}_{window_label.replace(', ','_')}.csv",
    mime="text/csv",
)

# ── About ─────────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("ℹ️ About this tool"):
    st.markdown(f"""
**What this tool models**

For each clean energy source (wind, solar, nuclear, hydro…), your PPA is modelled as
a proportional slice of the zone's actual {YEAR} generation profile from ENTSO-E.
If you set Wind = 40%, your PPA delivers 40% of your annual consumption as wind energy —
but distributed exactly as wind actually blew that year, hour by hour.

**Key metric — the matching gap**

Under *annual matching*, buying 100% wind PPAs lets you claim 100% renewable.
Under *hourly matching* (24/7 CFE / EnergyTag standard), the same PPAs may only
cover 60–70% of your consumption hours because surplus windy hours cannot compensate
for calm hours. The **matching gap** is the difference between these two claims.

**Data source**

Actual generation per production type (Article 16.1.B&C, EU Regulation 543/2013)
from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu).
Data is for the full calendar year {YEAR}.

**Pre-loaded zones**

{", ".join(f"`{z}`" for z in DEMO_ZONES)}

Additional zones can be fetched using a free ENTSO-E API key.

**Limitations**

- The model uses the *zone aggregate* generation profile as a proxy for a PPA,
  not a specific power plant. This is appropriate for financial PPAs referenced
  against a generation index, but not for physical PPAs from named assets.
- Consumption is assumed flat or office-hours unless you upload your own profile.
- Transmission constraints and grid losses are not modelled.
""")

