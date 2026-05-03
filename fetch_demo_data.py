"""
fetch_demo_data.py
==================
Run this script ONCE locally before deploying to Streamlit Cloud.
It fetches full-year 2025 generation data for all demo zones and
saves them as parquet files in the data/ folder.

These parquet files must be committed to your GitHub repository
so Streamlit Cloud can serve the app without requiring an API key.

Usage:
    python fetch_demo_data.py
"""

import os
import time
import pandas as pd

try:
    from entsoe import EntsoePandasClient
except ImportError:
    print("ERROR: entsoe-py not installed. Run: pip install entsoe-py")
    exit(1)

# ── Settings ─────────────────────────────────────────────────────────────────
YEAR     = 2025
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ── Demo zones to pre-load ───────────────────────────────────────────────────
DEMO_ZONES = {
    "SE_2":  "Sweden 2 (North-mid)",
    "SE_3":  "Sweden 3 (Central, incl. Stockholm)",
    "FI":    "Finland",
    "NO_1":  "Norway 1 (West coast)",
    "NO_2":  "Norway 2 (South)",
    "DK_1":  "Denmark West (wind-heavy)",
    "DK_2":  "Denmark East (Nordic-connected)",
    "DE_LU": "Germany-Luxembourg",
    "FR":    "France",
    "NL":    "Netherlands",
}


def fetch_zone(client, zone, zone_name):
    """Fetch and save one zone. Returns True on success."""
    path = os.path.join(DATA_DIR, f"gen_{zone}_{YEAR}.parquet")

    if os.path.exists(path):
        size_kb = os.path.getsize(path) / 1024
        print(f"  ✅ {zone} ({zone_name}) — already cached ({size_kb:.0f} KB), skipping.")
        return True

    print(f"  📡 Fetching {zone} ({zone_name})…", end=" ", flush=True)
    try:
        start  = pd.Timestamp(f"{YEAR}-01-01", tz="Europe/Brussels")
        end    = pd.Timestamp(f"{YEAR+1}-01-01", tz="Europe/Brussels")

        gen_df = client.query_generation(zone, start=start, end=end)

        if isinstance(gen_df, tuple):
            gen_df = gen_df[0]
        if isinstance(gen_df.columns, pd.MultiIndex):
            gen_df.columns = gen_df.columns.get_level_values(0)

        # Merge duplicate columns, resample to hourly
        gen_df = gen_df.T.groupby(level=0).mean().T
        gen_df = gen_df.dropna(how="all")
        gen_df = gen_df.resample("h").mean()
        gen_df = gen_df.dropna(how="all")

        gen_df.to_parquet(path)
        size_kb = os.path.getsize(path) / 1024
        print(f"done. {len(gen_df):,} hours, {size_kb:.0f} KB saved.")
        return True

    except Exception as e:
        print(f"FAILED — {e}")
        return False


def main():
    print("=" * 60)
    print(f"  Fetching demo zone data for {YEAR}")
    print("=" * 60)
    print()

    api_key = input("Enter your ENTSO-E API key: ").strip()
    if not api_key:
        print("ERROR: API key required.")
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    client = EntsoePandasClient(api_key=api_key)

    print()
    results = {}
    for i, (zone, name) in enumerate(DEMO_ZONES.items(), 1):
        print(f"[{i}/{len(DEMO_ZONES)}]", end=" ")
        results[zone] = fetch_zone(client, zone, name)
        # Rate limit: wait between calls
        if i < len(DEMO_ZONES):
            time.sleep(1.0)

    print()
    print("=" * 60)
    succeeded = sum(results.values())
    print(f"  Done: {succeeded}/{len(DEMO_ZONES)} zones fetched successfully.")
    if succeeded < len(DEMO_ZONES):
        failed = [z for z, ok in results.items() if not ok]
        print(f"  Failed zones: {', '.join(failed)}")
    print()
    print("  Next steps:")
    print("  1. Commit the data/ folder to your GitHub repository")
    print("  2. Deploy the app on share.streamlit.io")
    print("=" * 60)


if __name__ == "__main__":
    main()
