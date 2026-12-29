"""Public SBA 7(a) loans, one row per loan that was paid out. python -m losscurves.load downloads and prepares them."""
import gzip
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "data"
URL = "https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_{}_asof_260930.csv"
FILES = ("FY2000_FY2009", "FY2010_FY2019", "FY2020_Present")
DATES = ("ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate")

# Known on the day of the decision.
AT_APPLICATION = ["GrossApproval", "guaranteed", "InitialInterestRate", "JobsSupported", "method", "FixedorVariableInterestInd", "sector", "franchise",
                  "ProjectState", "BusinessType", "BusinessAge", "RevolverStatus"]
# In the file, but written or changed after the decision. Never used for a score.
AFTERWARDS = ["TermInMonths", "SoldSecMrktInd", "BankName", "CollateralInd"]


def months(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later.dt.year - earlier.dt.year) * 12 + later.dt.month - earlier.dt.month


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for f in FILES:
        out = DATA / f"FOIA_7a_{f}.csv.gz"
        if out.exists():
            continue
        part = out.with_suffix(".part")
        req = urllib.request.Request(URL.format(f), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, gzip.open(part, "wb", 5) as w:
            shutil.copyfileobj(r, w, 1 << 20)
        part.rename(out)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw.LoanStatus.isin(["P I F", "CHGOFF", "EXEMPT"])].copy()  # cancelled and not paid out: never a loan
    for c in DATES:
        d[c] = pd.to_datetime(d[c], errors="coerce")
    bad = d.LoanStatus.eq("CHGOFF")
    d = d[d.FirstDisbursementDate.notna() & ~(bad & d.ChargeOffDate.isna())]
    d["start"] = d.FirstDisbursementDate.dt.to_period("M")
    d["vintage"] = d.FirstDisbursementDate.dt.year
    d["co_age"] = months(d.ChargeOffDate, d.FirstDisbursementDate).clip(lower=0).where(d.LoanStatus.eq("CHGOFF"))
    d["loss"] = d.GrossChargeOffAmount.where(d.LoanStatus.eq("CHGOFF"), 0.0)
    d["guaranteed"] = d.SBAGuaranteedApproval / d.GrossApproval
    d["sector"] = d.NaicsCode.fillna(0).astype(int).astype(str).str.zfill(6).str[:2]
    d["franchise"] = d.FranchiseCode.notna().map({True: "Y", False: "N"})
    d["method"] = d.ProcessingMethod
    return d[["start", "vintage", "co_age", "loss", "LoanStatus", "ChargeOffDate", *AT_APPLICATION, *AFTERWARDS]].reset_index(drop=True)


def load() -> pd.DataFrame:
    p = DATA / "loans.pkl"
    if not p.exists():
        raw = pd.concat([pd.read_csv(DATA / f"FOIA_7a_{f}.csv.gz", encoding="latin1", low_memory=False) for f in FILES], ignore_index=True)
        prepare(raw).to_pickle(p)
    return pd.read_pickle(p)


if __name__ == "__main__":
    download()
    d = load()
    print(len(d), "loans,", round(d.GrossApproval.sum() / 1e9), "billion dollars,", int(d.co_age.notna().sum()), "charged off")
