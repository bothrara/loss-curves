# loss-curves

How much of a loan book will be lost in the next two years, and which loans should a lender refuse? This project answers both on 1.4 million real loans, $466 billion, approved since October 1999:
the [public file](https://data.sba.gov/dataset/7a-504-foia) of small business loans guaranteed by the US government (SBA 7(a)), as of September 30, 2026.

## First, a trap in the data

The file has the term of each loan in months. A normal term is a whole number of years: 60, 84, 120.

| Loans paid out 2005 to 2022 | Term is not a whole number of years |
|---|---|
| Repaid | 15% |
| Still running | 19% |
| **Charged off** | **90%** |

A bank does not give odd terms to people who will fail later. The likely reason is that the term is changed when a loan goes bad. Whoever uses it is reading the answer:

| Trained on older loans, tested on ten later years | AUC | Lost dollars avoided by refusing the riskiest 10% |
|---|---|---|
| Boosted trees with the term | 0.95 | 96% (not real) |
| Boosted trees without it | 0.74 | 53% |
| **Scorecard without it** | **0.73** | **50%** |

Two more columns, the collateral mark and the sale of the loan, also belong to the time after the decision, and the bank name is the present owner. I use none of them.

## Which loans to refuse

The scorecard gives each loan a chance to be charged off in its first 36 months. For every year from 2013 to 2022 it is trained only on loans whose 36 months were over when that year began.

| Dollars refused | Lost dollars avoided (average of 10 years) | Worst year |
|---|---|---|
| 5% | 35% | 21% |
| 10% | 50% | 32% |
| 20% | 69% | 47% |

I would use the scorecard and not the trees: 0.01 of AUC is a small price for a points table that a credit officer can read.

**The order holds, the level does not.** For 2013 the scorecard expected 3.5% bad loans and 1.5% came, because it had learned from the financial crisis. Use it to rank, and set the level from recent loans.

**Second opinion in R.** `R/check.R` builds the scorecard again in another way (weight of evidence and `glm`). It gets an AUC of 0.72. It also measures how far the applicants have moved: the stability index is above 0.9 for 2013 to 2016
(0.25 is the usual alarm) and below 0.26 later. The reason is a gap in the data: the file has no interest rates for most loans before 2009.

## Loss curves

Loans are grouped by the half year in which they were paid out. The program stands at the end of a past year, hides everything that came later, and forecasts the dollars that each group will lose in the next two years.

| | Error of the whole book, 2005 to 2012 | 2013 to 2023 |
|---|---|---|
| **Average of the two newest curves** | 57% | **15%** |
| Chain ladder (a group stays as good or bad as it was so far) | 33% | 35% |
| Blend of both | 41% | 29% |

The settings of each method were chosen on 2005 to 2012 only.

I expected the clever methods to win. In normal years they do not: after the crisis they waited for losses that did not come. The chain ladder was better in the crisis itself, but it was still a third off. No method saw it coming. At the end of 2004 the simple method expected $239 million for the next two years, and $706 million came. I also tried to let the program pick the method with the best recent record. That gave 17 to 19%, so no gain.

So: use the two newest curves for the plan, and a stress case for the capital. These curves cannot see a recession.

## Run it

```bash
pip install -e ".[dev]" && pytest -q
python -m losscurves.load     # downloads 760 MB, keeps 170 MB
python -m losscurves.leak && python -m losscurves.score && python -m losscurves.curves     # about 3 minutes
python -m losscurves.export && Rscript R/check.R     # needs R with data.table
```

## Limits

* These are loans to small businesses, not to consumers. There is no credit score, income or late payment in the file, so a real lender has better information.
* A charge-off comes long after the first missed payment, about four years after the start in the median. The file says nothing about late payments in between.
* Only approved loans are in the file. What refused applicants would have done is unknown.
* "Avoided" counts losses only. Refusing loans also loses interest, and that is not measured here.
* In 2020 and 2021 the government made payments for many of these borrowers, so losses of those years are too low.

Built with Claude Code.
