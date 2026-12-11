:# Tennis match data and upset analysis

This project pairs historical tennis results with bookmaker odds and measures how often the lower-ranked player wins.

## Quick start

Open the [2024 upset rates by court surface](analysis/upset_rate_by_surface.png). No installation is needed.

On hard courts, the lower-ranked player won **39.46%** of the matches in the analysis. The error bars show approximate 95% confidence intervals. An upset here means the winner had a worse ranking than the loser, regardless of the betting odds.

## Reproduce the 2024 analysis

Use [uv](https://docs.astral.sh/uv/) and Python 3.13. Run this command from the repository root. It rewrites the generated charts and correlation table in `analysis/`.

```sh
uv run --with scikit-learn python analysis/underdog.py
```

The script reads [the 2024 match file](data/tml-data/2024.csv) directly. You do not need to build the combined dataset. Look for these two lines in the output:

```text
Using 1494 matches with complete numeric data
```

```text
Total Upsets (lower ranked winner): 598 (40.03%)
```

The rate describes 1,494 of the 3,076 input matches. The script excludes rows missing fields used in the analysis, including player height and age. See the [rates by round](analysis/upset_rate_by_round.png) or the [correlation table](analysis/correlation_matrix.csv) for more detail.

## Choose a data file

| If you need | Start here |
| --- | --- |
| Results, rankings, scores, and match statistics | [Season CSVs](data/tml-data/) cover 1968 through 2026. Challenger matches have separate `YYYY_challenger.csv` files. |
| Original bookmaker odds | [Yearly spreadsheets](data/odds/) cover 2001 through 2026. Files use `.xls` through 2012 and `.xlsx` afterward. |
| Match results with odds attached | [Combined season CSVs](data/combined/) are ready to use. For example, [the 2025 file](data/combined/combined_2025.csv) includes `winner_name`, `score`, and `odds_B365W`. |

[The merge script](combine_data.py) checks the date, player names, and round. If the round does not match, it tries both surnames and the date alone. It keeps unmatched results, so blank odds mean missing data, not zero.

## Rebuild the combined dataset

Use this if you need all seasons in one CSV or have updated the source files. The all-seasons file exceeds GitHub's file limit and is not in Git.

From the repository root, run the command below with uv and Python 3.13. **It overwrites the combined CSVs**, including the yearly files. `xlrd` reads the older Excel files. `openpyxl` reads the newer ones.

```sh
uv run --with xlrd --with openpyxl python combine_data.py
```

With the included inputs, the script reports:

```text
SAVED: data/combined/all_matches_combined.csv
Total matches: 361263
Columns: 90
```
