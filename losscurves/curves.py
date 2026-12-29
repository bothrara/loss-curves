"""Loss curves by the half year in which loans were paid out, and forecasts made as if standing at the end of an earlier year."""
import json

import numpy as np
import pandas as pd

from .load import DATA, load

RESULTS = DATA.parent / "results"
MAXQ = 28  # seven years of quarters
AHEAD = 8  # forecast: the next two years
END = pd.Period("2026Q3")


def triangle(d: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Dollars paid out per group, and dollars lost per group and age in quarters (not cumulative)."""
    q = d.start.dt.asfreq("Q")
    group = d.start.dt.year.astype(str) + np.where(d.start.dt.month <= 6, "H1", "H2")
    paid = d.GrossApproval.groupby(group).sum()
    bad = d.co_age.notna()
    lost_q = d.ChargeOffDate[bad].dt.to_period("Q")
    age = (lost_q.astype("int64") - q[bad].astype("int64")).clip(lower=0)
    t = d.loss[bad].groupby([group[bad], age]).sum().unstack(fill_value=0.0)
    return paid, t.reindex(index=paid.index, columns=range(int(age.max()) + 1), fill_value=0.0)


def known(group: str, asof: pd.Period) -> int:
    """Full quarters of age that every loan of the half year has reached at the end of `asof`."""
    last = pd.Period(group[:4] + ("Q2" if group[4:] == "H1" else "Q4"))
    return asof.ordinal - last.ordinal + 1


def view(paid: pd.Series, t: pd.DataFrame, asof: pd.Period) -> pd.DataFrame:
    """Loss rate per quarter of age as it could be seen at `asof`. What was still in the future is empty."""
    r = t.div(paid, axis=0).iloc[:, :MAXQ].copy()
    for g in r.index:
        r.loc[g, r.columns >= max(known(g, asof), 0)] = np.nan
    return r[r.iloc[:, 0].notna()]


def chain(r: pd.DataFrame, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Average loss rate by age over the newest `window` groups that reached that age."""
    base = np.array([r[a].dropna().iloc[-window:].mean() if r[a].notna().any() else np.nan for a in r])
    return base, np.cumsum(np.nan_to_num(base))


def forecast(r: pd.DataFrame, g: str, ahead: int, how: str, window: int = 6, trust: float = 0.01, prior: float = 1.0) -> float:
    """Loss rate of group g over the next `ahead` quarters."""
    seen = int(r.loc[g].notna().sum())
    base, cum = chain(r, window)
    nxt = float(np.nansum(base[seen:seen + ahead]))
    if how == "average":
        return nxt
    so_far, usual = float(r.loc[g].iloc[:seen].sum()), float(cum[seen - 1])
    if how == "chain ladder":  # as much worse in future as it was so far
        return nxt * (so_far / usual if usual else 1.0)
    # blend: a young group has shown little, so its own record counts only as far as losses should already have shown
    return nxt * (so_far + trust * prior) / (usual + trust)


def backtest(paid: pd.Series, t: pd.DataFrame, years: range, how: str, ahead: int = AHEAD, **kw) -> pd.DataFrame:
    truth = t.div(paid, axis=0)
    rows = []
    for y in years:
        asof = pd.Period(f"{y}Q4")
        r = view(paid, t, asof)
        for g in r.index:
            seen = int(r.loc[g].notna().sum())
            if not 4 <= seen <= MAXQ - ahead or asof.ordinal + ahead > END.ordinal:
                continue
            rows.append({"asof": y, "group": g, "seen": seen, "paid": paid[g], "forecast": forecast(r, g, ahead, how, **kw) * paid[g], "actual": float(truth.loc[g].iloc[seen:seen + ahead].sum()) * paid[g]})
    return pd.DataFrame(rows)


def errors(b: pd.DataFrame) -> dict:
    total = b.groupby("asof")[["forecast", "actual"]].sum()
    return {"group error": round(float((b.forecast - b.actual).abs().sum() / b.actual.sum()), 4), "portfolio error": round(float((total.forecast - total.actual).abs().sum() / total.actual.sum()), 4),
            "bias": round(float(b.forecast.sum() / b.actual.sum() - 1), 4), "forecasts": len(b)}


TUNE, TEST = range(2005, 2013), range(2013, 2025)


def main() -> None:
    paid, t = triangle(load())
    out, best = {}, {}
    for how, grid in (("average", [{"window": w} for w in (2, 4, 6, 10)]), ("chain ladder", [{"window": w} for w in (2, 4, 6, 10)]), ("blend", [{"window": w, "trust": k} for w in (2, 4, 6, 10) for k in (0.002, 0.005, 0.01, 0.02, 0.05)])):
        tried = [(errors(backtest(paid, t, TUNE, how, **kw)), kw) for kw in grid]
        e, kw = min(tried, key=lambda x: x[0]["group error"])
        b = backtest(paid, t, TEST, how, **kw)
        best[how] = b
        out[how] = {"settings": kw, "tuning years": e, "test years": errors(b), "by date": {int(y): errors(x) for y, x in b.groupby("asof")}}
        print(how, kw, "tune", e, "test", out[how]["test years"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "curves.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame({h: {y: v["portfolio error"] for y, v in o["by date"].items()} for h, o in out.items()}))
    print(best["blend"].groupby("asof")[["forecast", "actual"]].sum().div(1e6).round(0))


if __name__ == "__main__":
    main()
