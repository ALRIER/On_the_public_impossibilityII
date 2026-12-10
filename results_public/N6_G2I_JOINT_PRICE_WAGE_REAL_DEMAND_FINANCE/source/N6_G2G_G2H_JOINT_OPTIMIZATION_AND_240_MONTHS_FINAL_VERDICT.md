# N6 G2g/G2h final public-only joint financing search, holdout correction and long-run falsification
**Date:** 2026-12-09. **Scope:** strictly public, four-sector synthetic model; 108 purely synthetic sector/seed cost observations. **Original private 104-sector Test3 N6 scientific decision remains NO.** Nothing was copied from private A/P or country panel.

## 1. What was actually executed

All five country-inspired payment modules and **13 joint continuous/binary financial policy dimensions** were studied together: revolving firm loan limit, invoice-restricted bank credit facility, contractual principal repayment rate, interest, intermediary invoice fee, supplemental bank payment rail fee, prior-realized-retail-sales-linked credit ceiling, tax rate, immediate/delayed settlement, bank-rail eligibility, two-hop eligibility, household payment access and funded transfers. No standalone single-mechanism promotion rule was used.

G2g v1 source `runtime/tasks/n6_g2g_joint_constrained_search.py`, [completed public Actions 48411687834](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48411687834). **32,768** Sobol design vectors were checked for predeclared bounds and finiteness (note: this was a **cheap bounds consistency screen**, NOT 32,768 complete physical/financial ABM feasibility checks). **512** joint candidate designs ran against three training economic/network contexts. A real scikit-learn RandomForestRegressor was trained on the actual multiobjective ABM labels, then `pymoo` constraint-dominated **NSGA-II** ran 112 individuals for 55 generations = **6,160 predictive candidate evaluations**. All training labels and 24 shortlisted true-ABM candidate outcomes, including negative outcomes, were backed up as exact CSV/JSON SHA256-traced originals.

The original NSGA-II surrogate shortlist performed badly as a **feasibility classifier**: all 24 finalists achieved >=75% stress output, yet **0/24 met the fixed peak-loan cap 17**, because their true ABM loan exposure was at least 17.682. **Do not call those finalists economically feasible.** This revealed a surrogate constraint violation/selection failure, not a license to raise the original loan threshold. Surrogate training MAE was in-sample, not independently cross-validated predictive calibration. The financing policy example names are *hypothetical engineering interventions*, not literal replicas of national banking practice. The invoice facility is a **buyer loan earmarked for physical supplier invoices**, not a fully specified transferrable seller factoring instrument.

**Archived postrun [48411987740](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48411987740)** read original evidence and discovered **10/512** actually simulated training designs that DID pass the exact production/debt/fee and material/cash gates. This was the important audit of the optimizer's candidate selection.

## 2. Recovered true ABM policies on independent 36-month holdout

[Corrected verification Actions 48412198044](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48412198044) did not retrain on holdout or change economic gates. Instead, it repeated all **10 previously observed real-ABM feasible designs** against four new network/seed/economic holdout contexts. **10/10** passed the unchanged **minimum worst-case production >=75%, maximum peak loan <=17, finance fee ratio <=12%, exact account/physical constraints**, and all ten kept **>=90% output** on that 36-month holdout.

This is a useful *short-run* repaired financial flow, not a robust multiyear demonstration. Distinguish the original misleading **24/24 failed NSGA-II proposals** from the independent recovery of **10 truly feasible original training policies**. All branches preserve both outcomes.

## 3. The essential long-horizon falsification

[240-month public Actions 48412463264](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48412463264) prospectively locked those **same 10 policies and four holdout contexts** and ran **40 × 240 months = 9,600** original month-level monetary/physical account receipts; no optimizer retraining, economic tuning, altered credit cap, or eliminated adverse scenarios. Double-entry checks all passed.

| Time horizon | Of the 40 exact policy × heldout context cases sustaining >=90% last-year output |
|---|---:|
| Month 36 | **40/40** |
| Month 120 | **20/40** |
| Month 240 | **18/40** |

**0/10 policies remained >=90% productive in *every* one of the four stress holdout conditions by month 240**. No policy met the stronger all-context production/debt criterion. Some policies that supported production for a few years eventually depleted financing or inventory; outstanding loan exposure remained high. Hence G2g **DID NOT FIND A RELIABLY SELF-SUSTAINING NETWORK** under its original source-independent 240-month economics. Never relabel short-run credit stabilization as a permanent mechanism fix.

## 4. G2h: missing economic-accounting dimension identified, without manipulating technology A

[Public unit-cost Actions 48412740648](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48412740648) independently recomputed the **actual 4×4 synthetic G2f economic input matrix** for all 3 seeds × 3 input-load settings × 3 wage settings, **108** sector/seed cases. It tests the necessary gross-output unit-value identity:
```
unit nominal gross revenue >= price-weighted A-required intermediate units
                             + actual nominal wage bill
                             + bank fees + interest + other variable costs.
```
At fixed synthetic unit prices `P_i = 1`, the extreme combined input burden 0.65 and wage 0.51 produced **negative prefinance unit margins in 12/12 sector/seed cases**, with average margin **−0.0813263 nominal units per physical output**. All other examined IO×wage cells had nonnegative margins before bank fees. This is a direct reason to suspect the prolonged debt-funded collapse is not merely a disconnected payment graph: **borrowed money cannot permanently fund a negative operating margin.**

The uniform-price algebraic *necessary* lower bound to offset those nominal wages was at most about **1.2604** across the 12 tested observations, before interest, bank fees or investments, under an unchanged nominal wage. **This is NOT a recommended arbitrary price increase:** making output more expensive can reduce household real purchasing power, real final demand and employment; nominal wages, endowments, and prices must reconcile in the same model. The test is **4-sector synthetic only**, not the actual original 104-sector Test3 A matrix. Source-real per-sector prices, output value and wage dynamics remain unexamined.

## 5. Permanent evidence and reproducibility

1. **[Single G2g permanent public Git branch](https://github.com/ALRIER/On_the_public_impossibilityII/tree/n6-g2g-joint-public-48411687834/results_public/N6_G2G_PUBLIC_JOINT_OPTIMIZATION)** stores original v1 source/scripts, all 512 ABM training labels, 24 original actual NSGA finalists, RF/NSGA original JSON, fully reproducible original source SHA256, the 512-label negative forensic audit, 10 corrected holdout policies, all 40 long-horizon cases and 9,600 monthly records, with source and secondary file integrity checks. 36-month v2 and 240-month v3 source files and all negative outcomes are present separately; never erase the original 24 failed shortlist outcomes.
2. **[Separate G2h permanent public Git branch](https://github.com/ALRIER/On_the_public_impossibilityII/tree/n6-g2h-public-unit-margins-48412740648/results_public/N6_G2H_PUBLIC_UNIT_ECONOMICS)** retains the entire 108-sector synthetic nominal cost breakdown, source and file hashes. Original N6 private source remains in its original private backups untouched.
3. Python numeric stack, package bounds, random seeds, 13 design dimensions, original hard constraint thresholds, 36/120/240-month holdout traces, and every true model negative result are recorded directly in public repo code and the evidence branches.

## 6. What actually comes next (a changed economic model, not simply another credit sweep)

**G2i new separate publicly versioned experimental mode:** build a real **sector-specific price×quantity budget and nominal wage/household demand/real consumption mechanism**, with immutable original synthetic A (and later original private A), *actual* inventory and loan accounts, producer unit gross revenue vs input costs, and explicit bank default/capital/credit-risk accounting where introduced. Search pricing, working capital and settlement jointly only **after** that model passes unit-economic feasibility without inventing money, free goods, ad hoc price inflation, wage underpayment or magical transfers. Demand and real purchasing power must move with prices, and no original Test3 source model parameter is silently rewritten.

An entirely separate original source-only **read-only per-sector A × price and wage-unit audit** can eventually establish whether these synthetic profitability limits apply in the real Test3 economy. That is not authorization to rerun 8×2 private source ABMs. If original source output/household income cannot be reconciled consistently, it remains a substantive incompatibility requiring an explicit new macroeconomic model, not credit tuning.

**Final verdict:** Constrained RF+NSGA-II **EXECUTED AND ARCHIVED**, short-run synthetic engineering finance stabilization **YES**, robust all-regime 240-month self-sustaining economic viability **NO**, original 104-sector Test3 N6 scientific certification **NO**. Frozen historical H0/H1/Q1–Q4 and the single canonical manuscript are unchanged by these exploratory experiments.
