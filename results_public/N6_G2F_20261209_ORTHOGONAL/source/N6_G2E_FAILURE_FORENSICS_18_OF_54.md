# N6 G2e: recovered full-hybrid collapse forensics — 18/54 cases

**Recovery source, not a new simulation:** Original archived **216-case public experiment** `G2E_PUBLIC_GENERAL_216_CASES.csv`, permanent [N6 evidence Git branch](https://github.com/ALRIER/On_the_public_impossibilityII/blob/n6-evidence-permanent-public-48403811608/evidence/N6_2026_12_09_public_experiment_archive/runs/48402530984/G2E_PUBLIC_GENERAL_216_CASES.csv), from [Actions 48402530984](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48402530984). Grouped only the 54 `design == "full"` cases, which share three graph types, three seeds, two outage states and three **bundled** economic regimes. No original private source data.

| Combined adverse economic setting (IO burden; wage per unit; opening cash per firm) | Cases | Mean final-12-month production | Cases below 10% output | Cases at or above 90% |
|---|---:|---:|---:|---:|
| Favorable (`0.35; 0.30; 0.65`) | 18 | 100.00% | 0 | 18 |
| Intermediate (`0.48; 0.37; 0.35`) | 18 | 98.24% | 0 | 18 |
| Adverse (`0.65; 0.51; 0.20`) | 18 | 0.8111% | **18** | 0 |

**Independent graph breakdown:** the 18 adverse failures comprise **6 complete graph**, **6 star graph**, **6 isolated graph** runs; **9 with payment outage** and **9 without**. First output dropping below 90% occurred between **months 5 and 8**, median month **5**. This means that the hybrid's inability to survive is **not confined to missing direct payment routes** or to the explicitly added outage. All three original settings changed `A` input burden, wages and firm cash **simultaneously**; therefore there is **NO IDENTIFIED UNIQUE CAUSE** among input sufficiency, labor cost and liquidity. Do not infer a causal ranking from their joint variation.

Other descriptive differences among the three combined regimes remain in the original source CSV and must not be used to attribute causality without a new experiment. The unmodified and full-hybrid comparisons also reveal improvements in 48/54 of the matched synthetic cases, six ties, zero worsened, but 18 full-hybrid cases still fail economic survival. Cash and material residual checks all pass (a conserved depleted economy can remain poor).

## Specific next experiment: a disentangling 3×3×3 × network × intervention factorial

Hold the public synthetic G2d engine and five nominal modules constant. Independently cross **three input burdens** (0.35, 0.48, 0.65), **three wage costs** (0.30, 0.37, 0.51), and **three opening cash deposits** (0.20, 0.35, 0.65) rather than linking them into three bundled regimes. This gives **27** economic cells. On each cell apply a fixed matched network set, stable frozen seeds and candidate designs `none`, `minimal`, `full`, `without_bank_rail`, with and without an identical payment interruption. At minimum **27 × 3 graphs × 4 designs × 3 seeds × 2 outage states = 1,944** moderate public-only 48-month simulations (93,312 monthly transitions), potentially split into archived chunks.

For each month report initial firm cash, household cash, wage due versus paid, loan headroom/repayments, supplier production, required and received input vectors, first deficient indispensable supplier, route denial, cash denial, pending escrow, paid final demand, actual total output and signed double-entry residuals. Existing G2e results only report aggregate paid values, not complete first-cause receipts; **the engine must be instrumented before rerunning the wider experiment**.

Only with this one-factor/interaction evidence can we decide whether to target transaction timing, bounded liquidity, genuine household income closure, or physical Leontief input scaling. Keep previously negative runs, the original source baseline and Q1–Q4 bands untouched.

## Model choice after forensic experiment

Fit an interpretable interaction or Sobol sensitivity model first; simple **logistic/boosted tree classifier** for `viable >=90%` plus continuous survival ratio, with grouped holdouts by seed and topology. Test `IO × wages`, `IO × initial_cash`, `wages × initial_cash` explicitly before assigning SHAP importance. Only then consider the proposed 131,072 candidate cheap feasibility screen and Pareto active-learning search. ML cannot retroactively identify factors deliberately confounded in the archived G2e design.

**Decision:** highest-value next step is `G2f` independent factorial failure-attribution and monthly trace, **not** a million unvalidated economy simulations. The source-real N6=NO still stands.
