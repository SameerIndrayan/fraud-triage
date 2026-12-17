# Data

## Source

- Dataset: Credit Card Fraud Detection (Machine Learning Group, Universite Libre de Bruxelles, with Worldline)
- Authors: Andrea Dal Pozzolo, Olivier Caelen, Gianluca Bontempi
- Mirror used here: OpenML dataset 1597 "creditcard", https://www.openml.org/d/1597
- File downloaded: https://data.openml.org/datasets/0000/1597/dataset_1597.pq (parquet)
- Licence: the dataset authors publish it under the Database Contents License (DbCL) v1.0. OpenML lists the licence as "Public".
- Retrieved: 2026-12-17 (UTC) by `python scripts/fetch_data.py`
- Citation asked for by the authors: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.

## What is in it

284,807 card transactions made by European cardholders over two days in September 2013. 492 are fraud (0.173 percent). Columns:

- `Time`: seconds since the first transaction in the file (0 to 172,792)
- `V1` to `V28`: principal components of the original features. The original features are not published for confidentiality reasons, so these columns have no business meaning that can be named.
- `Amount`: transaction amount. The currency is not stated by the authors; this project writes it as dollars for readability.
- `Class`: 1 for fraud, 0 otherwise

The script checks the row count (284,807) and fraud count (492) every time the file is loaded and stops if either differs.

## Why not `fetch_openml`

`sklearn.datasets.fetch_openml(data_id=1597)` works without an account, but OpenML marks `Time` as the row id attribute and `fetch_openml` drops row id columns. The time-ordered split needs `Time`, so `data.py` downloads the parquet file that OpenML serves for the same dataset instead.

## Files in this repo

- `data/raw/creditcard.parquet`: the full file, about 70 MB. Not committed; `python scripts/fetch_data.py` downloads it.
- `data/extract/creditcard_extract.csv.gz`: a small committed extract so tests run offline. It holds all 492 fraud rows plus a random 2 percent of the legitimate rows (seed 7), 6,041 rows in total, sorted by `Time`. Every row is an unchanged real row from the source (a test checks this when the full file is present). Because legitimate rows were thinned, the fraud rate in the extract is about 8 percent instead of 0.17 percent, so numbers computed on the extract are only for tests and must not be quoted as results. Rebuild it with `python scripts/fetch_data.py --extract`.
