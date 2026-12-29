"""Writes the loans of 2005 to 2022 for the check in R."""
from .load import AT_APPLICATION, DATA, load
from .score import target

if __name__ == "__main__":
    d = target(load())
    d = d[d.vintage.between(2005, 2022)]
    d[["vintage", "bad", "loss36", *AT_APPLICATION]].to_csv(DATA / "for_r.csv", index=False)
    print(len(d), "loans")
