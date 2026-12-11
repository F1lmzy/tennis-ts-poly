"""
Combine match data (tml-data) with odds data for tennis matches.
"""

import pandas as pd
import os
from pathlib import Path
import glob

# Paths
TML_DATA_DIR = Path("data/tml-data")
ODDS_DATA_DIR = Path("data/odds")
OUTPUT_DIR = Path("data/combined")
OUTPUT_DIR.mkdir(exist_ok=True)


def normalize_player_name(name):
    """Convert 'FirstName LastName' to 'LastName F.' format to match odds data."""
    if pd.isna(name):
        return name
    parts = name.strip().split()
    if len(parts) >= 2:
        last_name = parts[-1]  # Last part is last name
        first_initial = parts[0][0].upper() + "."  # First letter of first name
        return f"{last_name} {first_initial}"
    return name


def get_last_name(name):
    """Extract last name for fuzzy matching."""
    if pd.isna(name):
        return None
    name = str(name).strip()
    parts = name.split()
    if len(parts) >= 2 and "." in parts[1]:
        # Odds format "LastName F." - first part is last name
        return parts[0].upper()
    elif len(parts) >= 2:
        # TML format "FirstName LastName" - last part is last name
        return parts[-1].upper()
    return name.upper()


def normalize_round(round_str):
    """Normalize round names to common format."""
    if pd.isna(round_str):
        return None
    round_str = str(round_str).upper().strip()
    # Common mappings
    mappings = {
        "1ST ROUND": "R32",
        "2ND ROUND": "R16",
        "3RD ROUND": "R16",
        "QUARTERFINALS": "QF",
        "SEMIFINALS": "SF",
        "THE FINAL": "F",
        "RR": "RR",
        "R128": "R128",
        "R64": "R64",
        "R32": "R32",
        "R16": "R16",
        "QF": "QF",
        "SF": "SF",
        "F": "F",
    }
    return mappings.get(round_str, round_str)


def normalize_player_name_reverse(name):
    """Convert odds format 'LastName F.' back to 'LastName FirstName' pattern for matching."""
    if pd.isna(name):
        return name
    parts = name.strip().split()
    if len(parts) >= 2 and "." in parts[1]:
        # Looks like "LastName F." format - just return for comparison
        return name
    return name


def convert_tml_date(date_int):
    """Convert TML date (20240101) to datetime."""
    if pd.isna(date_int):
        return pd.NaT
    try:
        date_str = str(int(date_int))
        return pd.to_datetime(date_str, format="%Y%m%d")
    except:
        return pd.NaT


def load_tml_data(year):
    """Load and preprocess TML match data for a given year."""
    # Find the file (could be YYYY.csv or YYYY_challenger.csv)
    patterns = [
        TML_DATA_DIR / f"{year}.csv",
        TML_DATA_DIR / f"{year}_challenger.csv",
    ]

    dfs = []
    for pattern in patterns:
        if pattern.exists():
            df = pd.read_csv(pattern)
            df["source_file"] = pattern.name
            dfs.append(df)

    if not dfs:
        return None

    combined = pd.concat(dfs, ignore_index=True)

    # Convert date
    combined["date"] = combined["tourney_date"].apply(convert_tml_date)

    # Normalize player names to match odds format
    combined["winner_name_norm"] = combined["winner_name"].apply(normalize_player_name)
    combined["loser_name_norm"] = combined["loser_name"].apply(normalize_player_name)

    return combined


def load_odds_data(year):
    """Load and preprocess odds data for a given year."""
    # Odds files can be .xlsx or .xls
    patterns = [
        ODDS_DATA_DIR / f"{year}.xlsx",
        ODDS_DATA_DIR / f"{year}.xls",
    ]

    for pattern in patterns:
        if pattern.exists():
            df = pd.read_excel(pattern)
            df["date"] = pd.to_datetime(df["Date"])
            df["source_file"] = pattern.name
            return df

    return None


def find_best_match(row, candidates, key_cols):
    """Find the best matching row from candidates based on key columns."""
    for _, candidate in candidates.iterrows():
        match = True
        for col in key_cols:
            if pd.isna(row.get(col)) or pd.isna(candidate.get(col)):
                continue
            if str(row[col]) != str(candidate[col]):
                match = False
                break
        if match:
            return candidate.name
    return None


def combine_datasets(year):
    """Combine TML and odds data for a given year."""
    print(f"\n{'=' * 50}")
    print(f"Processing year: {year}")
    print("=" * 50)

    # Load data
    tml = load_tml_data(year)
    odds = load_odds_data(year)

    if tml is None:
        print(f"  No TML data found for {year}")
        return None

    if odds is None:
        print(f"  No odds data found for {year}")
        # Return just TML data with odds columns as NaN
        combined = tml.copy()
        # Add odds columns (with renamed prefix) as NaN for years without odds data
        odds_cols = [
            "odds_ATP",
            "odds_Location",
            "odds_Tournament",
            "odds_Date",
            "odds_Series",
            "odds_Court",
            "odds_Surface",
            "odds_Round",
            "odds_BestOf",
            "odds_Winner",
            "odds_Loser",
            "odds_WRank",
            "odds_LRank",
            "odds_WPts",
            "odds_LPts",
            "odds_W1",
            "odds_L1",
            "odds_W2",
            "odds_L2",
            "odds_W3",
            "odds_L3",
            "odds_W4",
            "odds_L4",
            "odds_W5",
            "odds_L5",
            "odds_Wsets",
            "odds_Lsets",
            "odds_Comment",
            "odds_B365W",
            "odds_B365L",
            "odds_PSW",
            "odds_PSL",
            "odds_MaxW",
            "odds_MaxL",
            "odds_AvgW",
            "odds_AvgL",
        ]
        for col in odds_cols:
            if col not in combined.columns:
                combined[col] = pd.NA
        print(f"  Returning TML data only ({len(combined)} matches)")
        return combined

    print(f"  TML matches: {len(tml)}")
    print(f"  Odds matches: {len(odds)}")

    # Add last name columns for matching
    odds["winner_last"] = odds["Winner"].apply(get_last_name)
    odds["loser_last"] = odds["Loser"].apply(get_last_name)
    tml["winner_last"] = tml["winner_name"].apply(get_last_name)
    tml["loser_last"] = tml["loser_name"].apply(get_last_name)

    # Add normalized round
    tml["round_norm"] = tml["round"].apply(normalize_round)

    # Strategy 1: Exact match on normalized name + date + round
    odds["key_exact"] = odds.apply(
        lambda r: (
            r["date"].date() if pd.notna(r["date"]) else None,
            r["Winner"],
            r["Loser"],
            r["Round"],
        ),
        axis=1,
    )

    odds_lookup_exact = {}
    for idx, row in odds.iterrows():
        key = row["key_exact"]
        if key not in odds_lookup_exact:
            odds_lookup_exact[key] = row

    # Strategy 2: Last name match + date + round (normalized)
    odds["round_norm"] = odds["Round"].apply(normalize_round)
    odds["key_last"] = odds.apply(
        lambda r: (
            r["date"].date() if pd.notna(r["date"]) else None,
            r["winner_last"],
            r["loser_last"],
            r["round_norm"],
        ),
        axis=1,
    )

    odds_lookup_last = {}
    for idx, row in odds.iterrows():
        key = row["key_last"]
        if key not in odds_lookup_last:
            odds_lookup_last[key] = row

    # Strategy 3: Last name match + date only (any round)
    odds_lookup_last_any_round = {}
    for idx, row in odds.iterrows():
        key = (
            row["date"].date() if pd.notna(row["date"]) else None,
            row["winner_last"],
            row["loser_last"],
        )
        if key not in odds_lookup_last_any_round:
            odds_lookup_last_any_round[key] = row

    # Match TML rows to odds
    matched_odds = []
    match_count = 0
    match_methods = {"exact": 0, "last_name": 0, "last_name_any_round": 0, "none": 0}

    for _, tml_row in tml.iterrows():
        matched = False
        tml_date = tml_row["date"].date() if pd.notna(tml_row["date"]) else None
        winner_norm = tml_row["winner_name_norm"]
        loser_norm = tml_row["loser_name_norm"]
        winner_last = tml_row["winner_last"]
        loser_last = tml_row["loser_last"]
        round_val = tml_row["round_norm"]

        # Try exact match first
        key_exact = (tml_date, winner_norm, loser_norm, round_val)
        if key_exact in odds_lookup_exact:
            matched_odds.append(odds_lookup_exact[key_exact].to_dict())
            match_count += 1
            match_methods["exact"] += 1
            matched = True

        # Try last name match
        if not matched:
            key_last = (tml_date, winner_last, loser_last, round_val)
            if key_last in odds_lookup_last:
                matched_odds.append(odds_lookup_last[key_last].to_dict())
                match_count += 1
                match_methods["last_name"] += 1
                matched = True

        # Try last name match with any round
        if not matched:
            key_last_any = (tml_date, winner_last, loser_last)
            if key_last_any in odds_lookup_last_any_round:
                matched_odds.append(odds_lookup_last_any_round[key_last_any].to_dict())
                match_count += 1
                match_methods["last_name_any_round"] += 1
                matched = True

        if not matched:
            # No match found - add empty odds
            matched_odds.append({col: pd.NA for col in odds.columns})
            match_methods["none"] += 1

    print(f"  Matches found: {match_count} / {len(tml)}")
    print(f"    - exact: {match_methods['exact']}")
    print(f"    - last_name: {match_methods['last_name']}")
    print(f"    - last_name_any_round: {match_methods['last_name_any_round']}")
    print(f"    - no match: {match_methods['none']}")

    print(f"  Matches found in odds: {match_count} / {len(tml)}")

    # Create odds DataFrame from matched data
    odds_matched_df = pd.DataFrame(matched_odds)

    # Rename odds columns to avoid confusion and avoid duplicates
    odds_cols_rename = {
        "ATP": "odds_ATP",
        "Location": "odds_Location",
        "Tournament": "odds_Tournament",
        "Date": "odds_Date",
        "Series": "odds_Series",
        "Court": "odds_Court",
        "Surface": "odds_Surface",
        "Round": "odds_Round",
        "Best of": "odds_BestOf",
        "Winner": "odds_Winner",
        "Loser": "odds_Loser",
        "WRank": "odds_WRank",
        "LRank": "odds_LRank",
        "WPts": "odds_WPts",
        "LPts": "odds_LPts",
        "W1": "odds_W1",
        "L1": "odds_L1",
        "W2": "odds_W2",
        "L2": "odds_L2",
        "W3": "odds_W3",
        "L3": "odds_L3",
        "W4": "odds_W4",
        "L4": "odds_L4",
        "W5": "odds_W5",
        "L5": "odds_L5",
        "Wsets": "odds_Wsets",
        "Lsets": "odds_Lsets",
        "Comment": "odds_Comment",
        "B365W": "odds_B365W",
        "B365L": "odds_B365L",
        "PSW": "odds_PSW",
        "PSL": "odds_PSL",
        "MaxW": "odds_MaxW",
        "MaxL": "odds_MaxL",
        "AvgW": "odds_AvgW",
        "AvgL": "odds_AvgL",
    }

    # Apply renaming
    odds_matched_df = odds_matched_df.rename(columns=odds_cols_rename)

    # Select only odds columns that don't exist in TML
    tml_cols = set(tml.columns)
    odds_cols_to_keep = [c for c in odds_matched_df.columns if c not in tml_cols]
    odds_filtered = odds_matched_df[odds_cols_to_keep]

    # Remove helper columns from tml before concat
    cols_to_drop_from_tml = [
        "date",
        "winner_name_norm",
        "loser_name_norm",
        "winner_last",
        "loser_last",
        "round_norm",
    ]
    tml_for_concat = tml.drop(
        columns=[c for c in cols_to_drop_from_tml if c in tml.columns], errors="ignore"
    )

    # Combine TML and odds
    combined = pd.concat(
        [tml_for_concat.reset_index(drop=True), odds_filtered.reset_index(drop=True)],
        axis=1,
    )

    # Remove intermediate columns used for matching (already removed from tml, but check in odds_filtered)
    cols_to_remove = [
        "key_exact",
        "key_last",
    ]
    # Also remove any columns that start with these patterns
    cols_to_remove.extend(
        [
            c
            for c in combined.columns
            if c.startswith("BFE")
            or c.startswith("EX")
            or c.startswith("LB")
            or c.startswith("SJ")
            or c.startswith("UB")
            or c.startswith("CB")
            or c.startswith("IW")
            or c.startswith("SB")
            or c.startswith("B&W")
            or c.startswith("GB")
        ]
    )

    combined = combined.drop(
        columns=[c for c in cols_to_remove if c in combined.columns], errors="ignore"
    )

    return combined


def main():
    """Main function to combine all years."""
    # Get all years that exist in TML data
    tml_files = list(TML_DATA_DIR.glob("*.csv"))
    tml_files = [f for f in tml_files if not f.name.startswith(".")]
    years = set()
    for f in tml_files:
        stem = f.stem
        # Handle files like "2024.csv" or "2024_challenger.csv"
        potential_year = stem.split("_")[0]
        if potential_year.isdigit() and len(potential_year) == 4:
            years.add(int(potential_year))
    years = sorted(years, reverse=True)

    print(f"Found TML data for years: {years[:5]}... (showing first 5)")

    all_combined = []

    for year in years:
        combined = combine_datasets(year)
        if combined is not None and len(combined) > 0:
            all_combined.append(combined)

    if all_combined:
        # Combine all years
        final_df = pd.concat(all_combined, ignore_index=True)

        # Save to CSV
        output_file = OUTPUT_DIR / "all_matches_combined.csv"
        final_df.to_csv(output_file, index=False)
        print(f"\n{'=' * 50}")
        print(f"SAVED: {output_file}")
        print(f"Total matches: {len(final_df)}")
        print(f"Columns: {len(final_df.columns)}")
        print(f"\nColumn names:")
        print(final_df.columns.tolist())

        # Also save by year for easier processing
        for year_df in all_combined:
            if "tourney_date" in year_df.columns:
                # Get the year from tourney_date
                tourney_dates = year_df["tourney_date"].dropna().astype(str).str[:4]
                year = int(tourney_dates.mode().iloc[0])
                year_file = OUTPUT_DIR / f"combined_{year}.csv"
                year_df.to_csv(year_file, index=False)
                print(f"  Saved: {year_file}")
    else:
        print("No data combined!")


if __name__ == "__main__":
    main()
