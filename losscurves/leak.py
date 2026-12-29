"""Which columns of the public file were written after the outcome? A normal term is a whole number of years; look who has another one."""
import json

from .load import DATA, load


def main() -> None:
    d = load()
    d = d[d.vintage.between(2005, 2022)]
    odd = d.TermInMonths % 12 != 0
    out = {"odd term by status": odd.groupby(d.LoanStatus).mean().round(3).to_dict(), "charged off if odd": round(float(d.co_age.notna()[odd].mean()), 3), "charged off if not": round(float(d.co_age.notna()[~odd].mean()), 3),
           "collateral flag Y": d.CollateralInd.eq("Y").groupby(d.LoanStatus).mean().round(3).to_dict(), "loans": len(d)}
    (DATA.parent / "results/leak.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
