#!/usr/bin/env python3
"""
Tennis Underdog Analysis Script
Analyzes match data to identify patterns in underdog victories.
"""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from pathlib import Path


# =============================================================================
# Constants & Encodings
# =============================================================================

SURFACE_ENCODING = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
ROUND_ENCODING = {"R128": 0, "R64": 1, "R32": 2, "R16": 3, "QF": 4, "SF": 5, "F": 6}
TOURNEY_TIER_MAPPING = {250: 250, 500: 500, 1000: 1000, "A": 2000}


# =============================================================================
# Data Loading
# =============================================================================


def load_match_data(filepath: str) -> pd.DataFrame:
    """Load match data from CSV file."""
    return pd.read_csv(filepath)


# =============================================================================
# Feature Engineering
# =============================================================================


def compute_rank_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Compute absolute rank difference between winner and loser."""
    df = df.copy()
    df["rank_diff"] = np.abs(df["winner_rank"] - df["loser_rank"])
    return df


def compute_age_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Compute age difference (winner - loser) and absolute age difference."""
    df = df.copy()
    df["age_diff"] = df["winner_age"] - df["loser_age"]
    df["abs_age_diff"] = np.abs(df["age_diff"])
    return df


def compute_height_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Compute height difference (winner - loser) and absolute height difference."""
    df = df.copy()
    df["height_diff"] = df["winner_ht"] - df["loser_ht"]
    df["abs_height_diff"] = np.abs(df["height_diff"])
    return df


def compute_upsets(df: pd.DataFrame) -> pd.DataFrame:
    """Compute upset indicators."""
    df = df.copy()
    df["is_upsets"] = (df["winner_rank"] > df["loser_rank"]).astype(int)
    df["is_seeded_upsets"] = (
        (df["winner_seed"].isna()) & (df["loser_seed"].notna())
    ).astype(int)
    return df


def encode_surface(df: pd.DataFrame) -> pd.DataFrame:
    """Encode surface type as numeric factor."""
    df = df.copy()
    df["surface_factor"] = df["surface"].map(SURFACE_ENCODING)
    return df


def encode_round(df: pd.DataFrame) -> pd.DataFrame:
    """Encode round as numeric factor."""
    df = df.copy()
    df["round_factor"] = df["round"].map(ROUND_ENCODING)
    return df


def compute_tourney_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Compute tournament tier based on tourney_level."""
    df = df.copy()
    df["tourney_tier"] = df["tourney_level"].map(
        lambda x: TOURNEY_TIER_MAPPING.get(x, x)
    )
    df["tourney_tier"] = pd.to_numeric(df["tourney_tier"], errors="coerce")
    return df


def compute_best_of_3(df: pd.DataFrame) -> pd.DataFrame:
    """Compute best_of_3 indicator."""
    df = df.copy()
    df["best_of_3"] = (df["best_of"] == 3).astype(int)
    return df


def compute_indoor_outdoor(df: pd.DataFrame) -> pd.DataFrame:
    """Encode indoor/outdoor indicator."""
    df = df.copy()
    df["indoor_outdoor"] = df["indoor"].map({"O": 0, "I": 1})
    return df


def add_all_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps in sequence."""
    steps = [
        compute_rank_diff,
        compute_age_diff,
        compute_height_diff,
        compute_upsets,
        encode_surface,
        encode_round,
        compute_tourney_tier,
        compute_best_of_3,
        compute_indoor_outdoor,
    ]
    for step in steps:
        df = step(df)
    return df


# =============================================================================
# Standardization
# =============================================================================

NUMERIC_COLUMNS = [
    "rank_diff",
    "age_diff",
    "abs_age_diff",
    "height_diff",
    "abs_height_diff",
    "surface_factor",
    "round_factor",
    "tourney_tier",
    "best_of_3",
    "indoor_outdoor",
]


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize numeric columns using StandardScaler."""
    df_std = df.copy()
    scaler = StandardScaler()
    df_std[NUMERIC_COLUMNS] = scaler.fit_transform(df[NUMERIC_COLUMNS])
    return df_std


# =============================================================================
# Visualization
# =============================================================================


def create_scatter_plot(
    df: pd.DataFrame, x_col: str, y_col: str, title: str, output_path: str
) -> None:
    """Create and save a scatter plot."""
    plt.figure(figsize=(10, 6))
    plt.scatter(df[x_col], df[y_col], alpha=0.5, s=10)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_rank_diff_vs_variables(df: pd.DataFrame, output_dir: Path) -> None:
    """Create scatter plots of rank_diff vs various factors."""
    x_vars = [
        ("age_diff", "Rank Diff vs Age Diff"),
        ("height_diff", "Rank Diff vs Height Diff"),
        ("surface_factor", "Rank Diff vs Surface"),
        ("round_factor", "Rank Diff vs Round"),
        ("tourney_tier", "Rank Diff vs Tournament Tier"),
        ("best_of_3", "Rank Diff vs Best of 3"),
    ]
    for var, title in x_vars:
        output_path = output_dir / f"rank_diff_vs_{var}.png"
        create_scatter_plot(df, var, "rank_diff", title, str(output_path))


def plot_upsets_vs_variables(df: pd.DataFrame, output_dir: Path) -> None:
    """Create scatter plots of is_upsets vs all x variables."""
    x_vars = [
        ("rank_diff", "Upsets vs Rank Diff"),
        ("age_diff", "Upsets vs Age Diff"),
        ("height_diff", "Upsets vs Height Diff"),
        ("surface_factor", "Upsets vs Surface"),
        ("round_factor", "Upsets vs Round"),
        ("tourney_tier", "Upsets vs Tournament Tier"),
        ("best_of_3", "Upsets vs Best of 3"),
    ]
    for var, title in x_vars:
        output_path = output_dir / f"upsets_vs_{var}.png"
        create_scatter_plot(df, var, "is_upsets", title, str(output_path))


def compute_upset_rate_by_category(df: pd.DataFrame, category_col: str) -> tuple:
    """Compute upset rate and confidence interval by category."""
    grouped = df.groupby(category_col)["is_upsets"].agg(["sum", "count"])
    upset_rate = grouped["sum"] / grouped["count"]
    std_err = np.sqrt(upset_rate * (1 - upset_rate) / grouped["count"])
    ci_95 = 1.96 * std_err
    return upset_rate, ci_95


def plot_upset_rate_by_surface(df: pd.DataFrame, output_dir: Path) -> None:
    """Create bar chart of upset rate by surface with error bars."""
    upset_rate, ci_95 = compute_upset_rate_by_category(df, "surface")

    plt.figure(figsize=(10, 6))
    surfaces = upset_rate.index.tolist()
    rates = upset_rate.values
    errors = ci_95.values

    bars = plt.bar(surfaces, rates, yerr=errors, capsize=5, alpha=0.7)
    plt.ylabel("Upset Rate")
    plt.xlabel("Surface")
    plt.title("Upset Rate by Surface (with 95% CI)")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3, axis="y")

    for bar, rate in zip(bars, rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{rate:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(str(output_dir / "upset_rate_by_surface.png"), dpi=150)
    plt.close()


def plot_upset_rate_by_round(df: pd.DataFrame, output_dir: Path) -> None:
    """Create bar chart of upset rate by round."""
    upset_rate, ci_95 = compute_upset_rate_by_category(df, "round")

    # Sort by round order
    round_order = sorted(upset_rate.index, key=lambda x: ROUND_ENCODING.get(x, 0))
    rates = [upset_rate[r] for r in round_order]
    errors = [ci_95[r] for r in round_order]

    plt.figure(figsize=(12, 6))
    x_pos = np.arange(len(round_order))
    bars = plt.bar(x_pos, rates, yerr=errors, capsize=5, alpha=0.7)

    plt.xlabel("Round")
    plt.ylabel("Upset Rate")
    plt.title("Upset Rate by Round (with 95% CI)")
    plt.xticks(x_pos, round_order)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3, axis="y")

    for bar, rate in zip(bars, rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{rate:.2%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(str(output_dir / "upset_rate_by_round.png"), dpi=150)
    plt.close()


# =============================================================================
# Correlation Analysis
# =============================================================================


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation matrix for standardized variables."""
    return df[NUMERIC_COLUMNS + ["is_upsets"]].corr()


def print_correlation_matrix(corr_matrix: pd.DataFrame) -> None:
    """Print correlation matrix in a formatted way."""
    print("\n" + "=" * 70)
    print("CORRELATION MATRIX (Standardized Variables)")
    print("=" * 70)
    print(corr_matrix.round(3).to_string())
    print("=" * 70 + "\n")


# =============================================================================
# Summary Statistics
# =============================================================================


def print_summary_stats(df: pd.DataFrame) -> None:
    """Print summary statistics for key metrics."""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    total_matches = len(df)
    total_upsets = df["is_upsets"].sum()
    seeded_upsets = df["is_seeded_upsets"].sum()
    overall_upset_rate = total_upsets / total_matches

    print(f"Total Matches: {total_matches}")
    print(
        f"Total Upsets (lower ranked winner): {total_upsets} ({overall_upset_rate:.2%})"
    )
    print(
        f"Seeded vs Unseeded Upsets: {seeded_upsets} ({seeded_upsets / total_matches:.2%})"
    )
    print(f"\nUpset Rate by Surface:")
    surface_rates = df.groupby("surface")["is_upsets"].mean()
    for surface, rate in surface_rates.items():
        print(f"  {surface}: {rate:.2%}")
    print(f"\nUpset Rate by Round:")
    round_rates = df.groupby("round")["is_upsets"].mean()
    round_order = sorted(round_rates.index, key=lambda x: ROUND_ENCODING.get(x, 0))
    for rnd in round_order:
        print(f"  {rnd}: {round_rates[rnd]:.2%}")
    print("=" * 70 + "\n")


# =============================================================================
# Main Pipeline
# =============================================================================


def run_analysis(data_path: str, output_dir: str) -> dict:
    """
    Run the complete underdog analysis pipeline.

    Returns:
        dict with analysis results and statistics
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading data from {data_path}...")
    df = load_match_data(data_path)
    print(f"Loaded {len(df)} matches")

    # Feature engineering
    print("Computing derived metrics...")
    df = add_all_derived_metrics(df)

    # Drop rows with missing values for numeric analysis
    analysis_cols = NUMERIC_COLUMNS + [
        "is_upsets",
        "is_seeded_upsets",
        "surface",
        "round",
    ]
    df_clean = df[analysis_cols].dropna()
    print(f"Using {len(df_clean)} matches with complete numeric data")

    # Standardize
    print("Standardizing variables...")
    df_std = standardize_dataframe(df_clean)

    # Print summary statistics
    print_summary_stats(df_clean)

    # Create visualizations
    print("Creating visualizations...")
    plot_rank_diff_vs_variables(df_std, output_path)
    plot_upsets_vs_variables(df_std, output_path)
    plot_upset_rate_by_surface(df_clean, output_path)
    plot_upset_rate_by_round(df_clean, output_path)

    # Compute and print correlation matrix
    corr_matrix = compute_correlation_matrix(df_std)
    print_correlation_matrix(corr_matrix)

    # Save correlation matrix to CSV
    corr_matrix.to_csv(output_path / "correlation_matrix.csv")
    print(f"Correlation matrix saved to {output_path / 'correlation_matrix.csv'}")

    print(f"\nAll plots saved to {output_path}/")

    return {
        "total_matches": len(df_clean),
        "upset_rate": df_clean["is_upsets"].mean(),
        "correlation_matrix": corr_matrix,
    }


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    DATA_FILE = "data/tml-data/2024.csv"
    OUTPUT_DIR = "analysis"

    results = run_analysis(DATA_FILE, OUTPUT_DIR)
