"""Chance that a loan is charged off within 36 months, from what is known at application. Always trained on older loans whose 36 months were over."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder

from .load import AT_APPLICATION, DATA, load

WINDOW, YEARS = 36, 5
LAST = 2022  # loans paid out until the end of 2022 have three full years behind them; September 2026 is the end of the data
RESULTS = DATA.parent / "results"


def split(d: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test: loans of `year`. Train: the five newest years whose outcome was known when `year` began."""
    newest = year - 1 - WINDOW // 12
    return d[d.vintage.between(newest - YEARS + 1, newest)], d[d.vintage == year]


def scorecard(num: list[str], cat: list[str]):
    """Points table: every number cut into ten bands, one weight per band. A credit officer can read it."""
    prep = make_column_transformer((KBinsDiscretizer(10, encode="onehot", quantile_method="averaged_inverted_cdf"), num), (OneHotEncoder(handle_unknown="ignore", min_frequency=300), cat))
    return make_pipeline(prep, LogisticRegression(C=0.3, max_iter=2000))


def boosted(num: list[str], cat: list[str]):
    prep = make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat), remainder="passthrough")
    return make_pipeline(prep, HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=300, l2_regularization=5, random_state=1))


def clean(x: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    num = [c for c in cols if pd.api.types.is_numeric_dtype(x[c])]
    cat = [c for c in cols if c not in num]
    x = x[cols].copy()
    x[num] = x[num].astype(float).fillna(-1)
    x[cat] = x[cat].astype(object).fillna("missing").astype(str)
    return x, num, cat


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], make) -> np.ndarray:
    a, num, cat = clean(train, cols)
    b, _, _ = clean(test, cols)
    return make(num, cat).fit(a, train.bad).predict_proba(b)[:, 1]


def decline(test: pd.DataFrame, p: np.ndarray, share: float) -> float:
    """Refuse the riskiest loans until `share` of the dollars is gone. Returns the share of lost dollars that goes with them."""
    t = test.assign(p=p).sort_values("p", ascending=False)
    out = t.GrossApproval.cumsum() <= share * t.GrossApproval.sum()
    return float(t.loss36[out].sum() / t.loss36.sum())


def target(d: pd.DataFrame) -> pd.DataFrame:
    bad = d.co_age.le(WINDOW)
    return d.assign(bad=bad.astype(int), loss36=d.loss.where(bad, 0.0))


def main() -> None:
    d = target(load())
    rows = []
    for year in range(2013, LAST + 1):
        train, test = split(d, year)
        for name, cols, make in (("scorecard", AT_APPLICATION, scorecard), ("boosted trees", AT_APPLICATION, boosted), ("boosted trees + term (leak)", [*AT_APPLICATION, "TermInMonths"], boosted)):
            p = fit_predict(train, test, cols, make)
            rows.append({"year": year, "model": name, "loans": len(test), "bad": round(float(test.bad.mean()), 4), "expected": round(float(p.mean()), 4), "auc": round(roc_auc_score(test.bad, p), 4),
                         **{f"avoid{int(s * 100)}": round(decline(test, p, s), 4) for s in (0.05, 0.1, 0.2)}})
            print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "score.json").write_text(json.dumps(rows, indent=1))
    print(pd.DataFrame(rows).groupby("model")[["auc", "avoid5", "avoid10", "avoid20"]].mean().round(3))


if __name__ == "__main__":
    sys.exit(main())
