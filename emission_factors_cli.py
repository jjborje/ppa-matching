"""
Emission Factors CLI
====================
Fetches hourly electricity generation data from the ENTSO-E Transparency Platform
for EU Bidding Zones, then calculates a weighted average emission factor (gCO2/kWh)
per zone per hour based on the fuel mix.

How it works:
1. You enter your ENTSO-E API key, a date range, and which bidding zones to query.
2. The script calls the ENTSO-E API to get actual generation per production type (MW).
3. Each production type has a known CO2 emission factor (gCO2/kWh).
4. For each hour, we calculate: sum(generation_MW * emission_factor) / sum(generation_MW)
   This gives the carbon intensity of the electricity mix in gCO2/kWh.
5. Results are saved to a CSV file.
"""

import sys
import time
import pandas as pd
from datetime import datetime

# ── Try to import entsoe-py ──────────────────────────────────────────────────
try:
    from entsoe import EntsoePandasClient
except ImportError:
    print("ERROR: 'entsoe-py' is not installed.")
    print("Install it by running:  pip install entsoe-py")
    sys.exit(1)


# ── Emission factors per production type (gCO2/kWh, direct combustion) ───────
# These are direct (stack) emission factors, not lifecycle.
# Renewables and nuclear have ~0 direct emissions.
# Sources: IPCC 2014, EU ETS benchmarks, EEA.
EMISSION_FACTORS = {
    "Biomass":                        0,    # Considered carbon-neutral under EU ETS
    "Fossil Brown coal/Lignite":   1050,    # Lignite power plants
    "Fossil Coal-derived gas":      700,    # Gas derived from coal
    "Fossil Gas":                   490,    # Natural gas CCGT
    "Fossil Hard coal":             950,    # Hard coal power plants
    "Fossil Oil":                   700,    # Oil-fired plants
    "Fossil Oil shale":            1100,    # Oil shale combustion
    "Fossil Peat":                 1100,    # Peat combustion
    "Geothermal":                     0,    # Near-zero direct emissions
    "Hydro Pumped Storage":           0,    # Storage, not primary generation
    "Hydro Run-of-river and poundage": 0,
    "Hydro Water Reservoir":          0,
    "Marine":                         0,
    "Nuclear":                        0,    # Zero direct CO2
    "Other renewable":                0,
    "Solar":                          0,
    "Waste":                        330,    # Mixed waste incineration
    "Wind Offshore":                  0,
    "Wind Onshore":                   0,
    "Other":                        500,    # Unknown mix, conservative estimate
}


# ── EU Bidding Zones ─────────────────────────────────────────────────────────
# These are the codes used by entsoe-py. Not all zones have generation data.
EU_BIDDING_ZONES = {
    "AT":    "Austria",
    "BE":    "Belgium",
    "BG":    "Bulgaria",
    "CZ":    "Czech Republic",
    "DE_LU": "Germany-Luxembourg",
    "DK_1":  "Denmark West",
    "DK_2":  "Denmark East",
    "EE":    "Estonia",
    "ES":    "Spain",
    "FI":    "Finland",
    "FR":    "France",
    "GR":    "Greece",
    "HR":    "Croatia",
    "HU":    "Hungary",
    "IE_SEM":"Ireland (SEM)",
    "IT_CNOR":"Italy Centre-North",
    "IT_CSUD":"Italy Centre-South",
    "IT_NORD":"Italy North",
    "IT_SARD":"Italy Sardinia",
    "IT_SICI":"Italy Sicily",
    "IT_SUD": "Italy South",
    "LT":    "Lithuania",
    "LV":    "Latvia",
    "NL":    "Netherlands",
    "NO_1":  "Norway 1",
    "NO_2":  "Norway 2",
    "NO_3":  "Norway 3",
    "NO_4":  "Norway 4",
    "NO_5":  "Norway 5",
    "PL":    "Poland",
    "PT":    "Portugal",
    "RO":    "Romania",
    "SE_1":  "Sweden 1",
    "SE_2":  "Sweden 2",
    "SE_3":  "Sweden 3",
    "SE_4":  "Sweden 4",
    "SI":    "Slovenia",
    "SK":    "Slovakia",
}


def calculate_emission_factor(generation_df):
    """
    Takes a DataFrame of generation per production type (columns=fuel types, index=timestamps)
    and returns a Series of weighted average emission factors (gCO2/kWh) per hour.

    Formula for each hour:
        emission_factor = sum(MW_i * EF_i) / sum(MW_i)
    where MW_i is generation from fuel type i, and EF_i is its emission factor.
    """
    # Build a Series of emission factors matching the DataFrame columns
    ef_series = generation_df.columns.map(
        lambda col: EMISSION_FACTORS.get(col, 500)  # Default 500 if unknown type
    )

    # Multiply each column by its emission factor, then sum across columns
    weighted_emissions = generation_df.multiply(ef_series, axis=1).sum(axis=1)

    # Total generation per hour
    total_generation = generation_df.sum(axis=1)

    # Weighted average emission factor (avoid division by zero)
    emission_factor = weighted_emissions / total_generation.replace(0, float("nan"))

    return emission_factor


def fetch_zone_data(client, zone_code, start, end):
    """
    Fetches generation data for one bidding zone and returns the emission factor Series.
    Returns None if the query fails (e.g., no data available for that zone).
    """
    try:
        # query_generation returns a DataFrame with columns per production type
        gen_df = client.query_generation(zone_code, start=start, end=end)

        # Some zones return a tuple (generation, consumption) — we want generation only
        if isinstance(gen_df, tuple):
            gen_df = gen_df[0]

        # The DataFrame may have MultiIndex columns (type, "Actual Aggregated")
        # Flatten to just the production type names
        if isinstance(gen_df.columns, pd.MultiIndex):
            gen_df.columns = gen_df.columns.get_level_values(0)

        # Merge duplicate columns (same fuel type reported at different resolutions)
        gen_df = gen_df.T.groupby(level=0).mean().T

        gen_df = gen_df.dropna(how="all")

        # Always resample to hourly means — some zones have mixed resolutions
        gen_df = gen_df.resample("h").mean()
        gen_df = gen_df.dropna(how="all")

        # Calculate emission factor
        ef = calculate_emission_factor(gen_df)
        return ef

    except Exception as e:
        print(f"  WARNING: Could not fetch data for {zone_code}: {e}")
        return None


def main():
    print("=" * 60)
    print("  EU Electricity Emission Factors Calculator")
    print("  (Hourly, per Bidding Zone)")
    print("=" * 60)
    print()

    # ── Step 1: Get API key ──────────────────────────────────────────────
    api_key = input("Enter your ENTSO-E API key: ").strip()
    if not api_key:
        print("ERROR: API key is required.")
        return

    # ── Step 2: Get date range ───────────────────────────────────────────
    print()
    print("Enter the date range to query (format: YYYY-MM-DD)")
    start_str = input("Start date: ").strip()
    end_str = input("End date:   ").strip()

    try:
        start = pd.Timestamp(start_str, tz="Europe/Brussels")
        end = pd.Timestamp(end_str, tz="Europe/Brussels")
    except Exception:
        print("ERROR: Invalid date format. Use YYYY-MM-DD.")
        return

    if start >= end:
        print("ERROR: Start date must be before end date.")
        return

    # ── Step 3: Choose zones ─────────────────────────────────────────────
    print()
    print("Available bidding zones:")
    for i, (code, name) in enumerate(EU_BIDDING_ZONES.items(), 1):
        print(f"  {i:2d}. {code:10s} — {name}")
    print()
    print("Enter zone numbers separated by commas, or 'all' for all zones:")
    zone_input = input("Zones: ").strip()

    zone_codes = list(EU_BIDDING_ZONES.keys())
    if zone_input.lower() == "all":
        selected_zones = zone_codes
    else:
        try:
            indices = [int(x.strip()) - 1 for x in zone_input.split(",")]
            selected_zones = [zone_codes[i] for i in indices]
        except (ValueError, IndexError):
            print("ERROR: Invalid zone selection.")
            return

    print()
    print(f"Fetching data for {len(selected_zones)} zone(s) from {start_str} to {end_str}...")
    print()

    # ── Step 4: Fetch data for each zone ────────────────────────────────
    client = EntsoePandasClient(api_key=api_key)
    results = {}

    for i, zone in enumerate(selected_zones, 1):
        zone_name = EU_BIDDING_ZONES[zone]
        print(f"  [{i}/{len(selected_zones)}] Fetching {zone} ({zone_name})...")

        ef = fetch_zone_data(client, zone, start, end)
        if ef is not None:
            results[zone] = ef

        # Respect rate limit: wait 0.5s between API calls
        if i < len(selected_zones):
            time.sleep(0.5)

    if not results:
        print("ERROR: No data was retrieved for any zone.")
        return

    # ── Step 5: Combine results into a single DataFrame ─────────────────
    # Each column = one bidding zone, each row = one hour, values = gCO2/kWh
    result_df = pd.DataFrame(results)
    result_df.index.name = "Timestamp (UTC)"

    # Round to 1 decimal place
    result_df = result_df.round(1)

    # ── Step 6: Save to CSV ─────────────────────────────────────────────
    filename = f"emission_factors_{start_str}_to_{end_str}.csv"
    result_df.to_csv(filename)
    print()
    print(f"Results saved to: {filename}")
    print()

    # ── Step 7: Variability analysis ──────────────────────────────────────
    print("=" * 60)
    print("  VARIABILITY ANALYSIS")
    print("  Does hourly resolution matter?")
    print("=" * 60)
    print()

    # Calculate key stats per zone
    annual_avg = result_df.mean()
    std_dev = result_df.std()
    cv = (std_dev / annual_avg * 100).round(1)

    # Absolute error from using annual average
    abs_error = result_df.subtract(annual_avg, axis=1).abs()

    summary = pd.DataFrame({
        "Zone": result_df.columns,
        "Avg (gCO2/kWh)": annual_avg.round(0).astype(int),
        "Std Dev": std_dev.round(0).astype(int),
        "CV (%)": cv,
        "Min": result_df.min().round(0).astype(int),
        "Max": result_df.max().round(0).astype(int),
        "Mean Error": abs_error.mean().round(0).astype(int),
    }).sort_values("CV (%)", ascending=False).reset_index(drop=True)

    print(summary.to_string(index=False))
    print()

    # Save the variability summary too
    summary_file = f"variability_summary_{start_str}_to_{end_str}.csv"
    summary.to_csv(summary_file, index=False)
    print(f"Variability summary saved to: {summary_file}")
    print()

    # Categorise zones
    high = summary[summary["CV (%)"] > 40]
    mid = summary[(summary["CV (%)"] > 15) & (summary["CV (%)"] <= 40)]
    low = summary[summary["CV (%)"] <= 15]

    print("KEY FINDINGS:")
    print(f"  {len(high)} zone(s) with CV > 40%  → Hourly resolution ESSENTIAL")
    if len(high) > 0:
        print(f"    {', '.join(high['Zone'].tolist())}")
    print(f"  {len(mid)} zone(s) with CV 15-40% → Hourly data ADDS VALUE")
    if len(mid) > 0:
        print(f"    {', '.join(mid['Zone'].tolist())}")
    print(f"  {len(low)} zone(s) with CV < 15%  → Annual average is OK")
    if len(low) > 0:
        print(f"    {', '.join(low['Zone'].tolist())}")
    print()
    print("CV% = Coefficient of Variation (how spread out hourly values are)")
    print("Mean Error = avg absolute error if you use the annual average instead of hourly")


if __name__ == "__main__":
    main()
