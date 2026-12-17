"""download the full dataset and rebuild the small committed extract"""

import argparse

from fraud_triage import data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="download again even if cached")
    ap.add_argument("--extract", action="store_true", help="also rewrite data/extract from the full file")
    args = ap.parse_args()

    if args.force or not data.RAW_PATH.exists():
        print(f"downloading {data.PARQUET_URL}")
        data.download()
    df = data.load_full(fetch=False)  # load_full runs the row and fraud count checks
    print(f"ok: {len(df)} rows, {int(df[data.TARGET].sum())} frauds -> {data.RAW_PATH}")

    if args.extract:
        ex = data.make_extract(df)
        data.EXTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ex.to_csv(data.EXTRACT_PATH, index=False, float_format="%.17g")  # full precision so rows match the source
        print(f"extract: {len(ex)} rows, {int(ex[data.TARGET].sum())} frauds -> {data.EXTRACT_PATH}")


if __name__ == "__main__":
    main()
