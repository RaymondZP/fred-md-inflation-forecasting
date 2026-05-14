"""
Download and clean the FRED-MD monthly macroeconomic dataset.

This script fetches the latest monthly vintage of FRED-MD from the
Federal Reserve Bank of St. Louis and applies the cleaning steps used
in the analysis. The output (eda_output/fred_md_cleaned.csv) is the
file consumed by modeling.ipynb at the data-loading cell.

Source:
    McCracken, M. W., & Ng, S. (2016).
    FRED-MD: A Monthly Database for Macroeconomic Research.
    https://research.stlouisfed.org/econ/mccracken/fred-databases/

The raw file format is:
    - Column 1 (sasdate): date in MM/DD/YYYY
    - Columns 2+: macroeconomic series (e.g., RPI, INDPRO, UNRATE)
    - First data row (after header): McCracken-Ng transformation codes
    - All subsequent rows: monthly observations
"""
import os
import sys
import urllib.request
import pandas as pd

URL      = "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv"
OUT_DIR  = "eda_output"
RAW_PATH = os.path.join(OUT_DIR, "fred_md_raw.csv")
OUT_PATH = os.path.join(OUT_DIR, "fred_md_cleaned.csv")


def download_and_clean():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"[1/3] Downloading FRED-MD monthly vintage")
    print(f"      from {URL}")
    urllib.request.urlretrieve(URL, RAW_PATH)
    print(f"      saved raw file → {RAW_PATH}")

    print(f"[2/3] Cleaning")
    raw = pd.read_csv(RAW_PATH)

    # Drop the McCracken-Ng tcodes row (first data row after the header).
    # The modeling notebook applies its own TCODES dict at runtime, so we
    # only need the level series here.
    data = raw.iloc[1:].copy()

    # Date column rename + parse
    data = data.rename(columns={"sasdate": "date"})
    data["date"] = pd.to_datetime(
        data["date"], format="%m/%d/%Y", errors="coerce"
    )
    data = data.dropna(subset=["date"]).set_index("date").sort_index()

    # Coerce all macro variables to numeric (some upstream rows occasionally
    # contain stray strings).
    for c in data.columns:
        data[c] = pd.to_numeric(data[c], errors="coerce")

    print(f"[3/3] Writing cleaned data")
    data.to_csv(OUT_PATH)
    print(f"      saved cleaned data → {OUT_PATH}")
    print(
        f"      shape: {data.shape[0]:,} rows × {data.shape[1]} columns | "
        f"range: {data.index.min().strftime('%Y-%m')} → "
        f"{data.index.max().strftime('%Y-%m')}"
    )


if __name__ == "__main__":
    try:
        download_and_clean()
    except urllib.error.URLError as e:
        sys.exit(f"Network error fetching FRED-MD: {e}")
    except Exception as e:
        sys.exit(f"Error: {e}")
