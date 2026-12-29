import numpy as np
import pandas as pd
import pytest

from losscurves.curves import backtest, forecast, known, triangle, view
from losscurves.load import AFTERWARDS, AT_APPLICATION, prepare
from losscurves.score import decline, split, target


def raw(**kw):
    row = {"LoanStatus": "P I F", "ApprovalDate": "2010-01-05", "FirstDisbursementDate": "2010-02-01", "PaidInFullDate": None, "ChargeOffDate": None, "GrossChargeOffAmount": 0.0, "GrossApproval": 1000.0,
           "SBAGuaranteedApproval": 500.0, "NaicsCode": 811111, "FranchiseCode": None, "ProcessingMethod": "7a General", **{c: 1 for c in ("InitialInterestRate", "JobsSupported")},
           **{c: "x" for c in ("FixedorVariableInterestInd", "ProjectState", "BusinessType", "BusinessAge", "RevolverStatus", "SoldSecMrktInd", "BankName", "CollateralInd")}, "TermInMonths": 84}
    return {**row, **kw}


def loans(rows):
    return prepare(pd.DataFrame([raw(**r) for r in rows]))


def test_cancelled_loans_are_not_loans():
    assert len(loans([{}, {"LoanStatus": "CANCLD"}, {"LoanStatus": "COMMIT"}])) == 1


def test_age_at_charge_off_and_loss():
    d = loans([{"LoanStatus": "CHGOFF", "ChargeOffDate": "2012-03-15", "GrossChargeOffAmount": 700.0}, {"GrossChargeOffAmount": 5.0}])
    assert d.co_age.tolist()[0] == 25 and np.isnan(d.co_age[1]) and d.loss.tolist() == [700.0, 0.0]


def test_no_column_from_afterwards_is_used():
    assert not set(AFTERWARDS) & set(AT_APPLICATION)
    assert not {"LoanStatus", "co_age", "loss", "ChargeOffDate"} & set(AT_APPLICATION)


def test_training_outcomes_were_known_on_the_day():
    d = pd.DataFrame({"vintage": range(2000, 2023)})
    train, test = split(d, 2015)
    assert train.vintage.tolist() == [2007, 2008, 2009, 2010, 2011]  # the last loan of 2011 is 36 months old in December 2014
    assert test.vintage.tolist() == [2015]


def test_target_counts_only_36_months():
    d = target(pd.DataFrame({"co_age": [36, 37, np.nan], "loss": [10.0, 20.0, 0.0]}))
    assert d.bad.tolist() == [1, 0, 0] and d.loss36.tolist() == [10.0, 0.0, 0.0]


def test_decline_takes_the_riskiest_first_and_stops_at_the_share():
    t = pd.DataFrame({"GrossApproval": [100.0, 100.0, 800.0], "loss36": [30.0, 10.0, 60.0]})
    assert decline(t, np.array([0.9, 0.5, 0.1]), 0.1) == pytest.approx(0.3)
    assert decline(t, np.array([0.9, 0.5, 0.1]), 0.2) == pytest.approx(0.4)


def small():
    rows = [{"FirstDisbursementDate": "2010-01-10"}, {"FirstDisbursementDate": "2010-06-10", "LoanStatus": "CHGOFF", "ChargeOffDate": "2011-02-01", "GrossChargeOffAmount": 200.0},
            {"FirstDisbursementDate": "2010-08-10", "LoanStatus": "CHGOFF", "ChargeOffDate": "2012-01-01", "GrossChargeOffAmount": 500.0}]
    return triangle(loans(rows))


def test_triangle_keeps_every_lost_dollar():
    paid, t = small()
    assert paid.to_dict() == {"2010H1": 2000.0, "2010H2": 1000.0}
    assert t.to_numpy().sum() == 700.0 and t.loc["2010H1", 3] == 200.0 and t.loc["2010H2", 6] == 500.0


def test_view_hides_the_future():
    paid, t = small()
    asof = pd.Period("2011Q4")
    r = view(paid, t, asof)
    assert known("2010H2", asof) == 5
    assert r.loc["2010H2"].notna().sum() == min(5, r.shape[1])
    assert r.loc["2010H2"].sum() == 0.0  # its loss came in 2012


def test_a_later_loss_does_not_change_an_earlier_forecast():
    rng = np.random.default_rng(3)
    groups = [f"{y}H{h}" for y in range(2000, 2010) for h in (1, 2)]
    t = pd.DataFrame(rng.random((20, 40)), index=groups)
    paid = pd.Series(100.0, index=groups)
    asof = pd.Period("2006Q4")
    changed = t.copy()
    for g in groups:
        changed.loc[g, changed.columns >= max(known(g, asof), 0)] = 99.0
    for how in ("average", "chain ladder", "blend"):
        assert forecast(view(paid, t, asof), "2005H1", 8, how) == forecast(view(paid, changed, asof), "2005H1", 8, how)


def test_equal_groups_are_forecast_exactly():
    groups = [f"{y}H{h}" for y in range(2000, 2012) for h in (1, 2)]
    t = pd.DataFrame(np.tile(np.linspace(1, 3, 40), (24, 1)), index=groups)
    paid = pd.Series(100.0, index=groups)
    for how in ("average", "chain ladder", "blend"):
        b = backtest(paid, t, range(2006, 2008), how, trust=0.0) if how == "blend" else backtest(paid, t, range(2006, 2008), how)
        assert len(b) and np.allclose(b.forecast, b.actual)
