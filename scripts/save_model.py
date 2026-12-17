"""fit the seed 0 xgboost on the full train part and save it as reports/xgboost_full.json"""

import numpy as np

from fraud_triage import data, models, pipeline


def main() -> None:
    df = data.load_full()
    _, model, _, test = pipeline.score_parts(df)  # same fit as the benchmark and explain.py
    model.save_model(pipeline.XGB_FULL)
    back = models.load_xgboost(pipeline.XGB_FULL)
    same = np.array_equal(models.score(back, test), test["score"].to_numpy())  # reloaded model must give the same scores bit for bit
    print(f"saved {pipeline.XGB_FULL}, reload gives identical test scores: {same}")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
