# N6 next experiment: feasibility-first, surrogate-assisted multiobjective hybrid search

**Status:** proposal registered for next public-only experiment; **NOT YET EXECUTED**. All permanent evidence is now in branch `n6-evidence-permanent-public-48403811608`. Original Test3 economic certification remains **NO**. The prior promising public G2d and G2e results are synthetic and exploratory.

## New prerequisite extracted from recovered original G2e CSV — G2f

[Post-archive G2e failure forensics](N6_G2E_FAILURE_FORENSICS_18_OF_54.md) demonstrated that **all 18** collapsed full-hybrid cases are in the same economic cell (`IO burden=0.65, wage=0.51, firm opening cash=0.20`), across complete/star/disconnected networks and both outage treatments. Favorable and intermediate bundled cells (18 apiece) achieved 100% and 98.24% mean last-12-month output; the adverse cell achieved 0.8111%. **These three economic factors were changed together, so their separate effects are not identified.** Do not invoke automated ML optimization to mask this design flaw.

The **next executable public G2f** must first orthogonally cross all **27** (3×3×3) economic cells over identical network graph, fixed seeds, four mechanism variants and payment outages (e.g. **1,944** synthetic 48-month trajectories), and instrument the first month that production binds to an unpaid wage, missing delivered input, unaffordable supplier invoice, or unfulfilled final demand. Capture every adverse control and mechanism-specific fee/bank/household cost. Only after that stage is causally interpretable do the 131,072 cheap Sobol candidate checks and supervised surrogate ranking begin.

## 1. Question and outcome

Can a **new, economically and physically feasible** combination of the five country-inspired modules and genuine network structural choices maintain household income, productive input delivery, and robust production under held-out economic stress, without departing from historically registered Q2 structural bands? A 54-pair G2e synthetic contrast found 48 output improvements and six ties but **18/54 full-hybrid adverse cases failed (<10% output)**. Those failures are not optional; they define the next learning target.

Do not search to replicate specific institutions of Indonesia, Hong Kong, Peru, Ecuador or Mongolia. Similarity in three macro moments supports a **hypothesis-generating shortlist**, not country-level causal identification. Preserve immutable H1/H3, H0/Q3/Q4, original six Q2 checks and previous scientific failures.

## 2. Correct class of method

Use **constrained, multi-fidelity, surrogate-assisted multiobjective optimization**, not a single unvalidated neural network.

- **Feasibility gate first:** deterministic algebraic/graph audit of mandatory physical A requirements, bank-rail eligibility and fee cost, Leontief consistency, buyer account borrowing constraints and actual household-firm-bank double entry. Report FAIL tags, not silently repair infeasible samples. Any needed government benefit requires available and traced tax revenues or declared funded fiscal liabilities.
- **Broad initial exploration:** a scrambled Sobol 2^17 = 131,072 candidate design vector sample, with fixed predeclared bounds and several topologies/economic states. Evaluate *cheap structural and accounting constraints only* for all candidates. On a real 104×104 source A/P this must run in a permissioned environment or on expressly released sanitized sufficient statistics, never publish the confidential graph itself.
- **Simulation promotion:** select a stratified ~2,048–4,096 **structurally feasible** candidates for the neutral public ABM (not automatically 100k 48-month runs). Include intentionally failing and boundary cases for model learning. Require genuine independent seeds and fixed comparable demand/price/wage dynamics, not only 4-sector toy parameters.
- **Surrogates:** fit a no-learning base model, elastic-net/GAM, ExtraTrees or RandomForest, and gradient-boosted tree regression (LightGBM/CatBoost/XGBoost) to predict production viability, household unfunded income, invoice coverage, route bypass fees, cash/physical constraints and stress robustness. Use separate classifiers for hard failure vs positive continuous outcome. Compare feature importance with controlled leave-one-out causal intervention checks; no claims that SHAP is causal.
- **Active learning:** choose a mixture of predicted Pareto-efficient designs, high model-disagreement candidates, near-boundary and uniform-random candidates; evaluate ~256–512 new ABM candidates per round for e.g. four rounds, freeze a total test budget before training. Do not chase synthetic output alone; seek minimal underpayment, material shortages, external rail concentration and credit dependence, while maximizing output, employment, consumption and shock resilience.
- **Pareto search:** a constraint-dominated NSGA-II on the trained surrogate can propose 10^5–10^6 cheap *surrogate* designs (feasibility proxy only). Every shortlisted Pareto design must be actually rerun in the ABM. The nondominated set is expected to reveal real trade-offs, not a single fabricated optimum.
- **Holdout:** entire unseen payment-network topologies/structures, economic anchors, shock regimes and random seed blocks must be quarantined from training, selection and all model tuning; report hypervolume/stability and prediction calibration on the independent holdout. Do NOT use H0/H1/Q3/Q4 country reference outcomes as a tuning signal.

## 3. Variables, predeclared bounds and invariants

| Group | Candidate controls | Safety/economic feasibility invariant |
|---|---|---|
| Payment reachability | direct, paid two-hop, source-justified bank settlement for otherwise impossible payments | No invoice without a buyer debit, true seller credit, recorded fee, real seller production |
| Cash and timing | opening deposit scale, bounded credit, repayment timing, instant vs next-period escrow, bank fee caps | Complete signed account reconciliation, no free balances or purchases |
| Households and firms | accessible payment fraction, valid wage schedule, household balances, after-tax funded benefit scale | Paid wage/income is not the same as declared income; no unfunded consumption |
| Physical economy | initial buffers, supplier production and booking order, source-consistent output scale | Immutable technological A for original scientific control, no unpaid/double physical shipment |
| Policy and vulnerability | fees, fallback rail exposure, reserve and network concentrations | Report Q2 six frozen bands separately and bank-rail-induced changes instead of claiming P is unchanged economically |

Do NOT tune controls by target violations or inflate budget/credit solely to force a pass. If source economic equations cannot fit stock-flow consistency, propose a separately labeled new macro closure and test it independently.

## 4. Stop/go criteria and computational discipline

1. **G2e forensic analysis DONE:** read archived 216-case original CSV; all 18 failed full-hybrid arms occupy one confounded high-input/high-wage/low-cash economic cell. **G2f next:** run a matched 27-cell independent full-factorial × graph × design × seed × outage experiment with first-binding-cause receipts before surrogate fitting.
2. **New public physical/money closure gate:** source-style synthetic wages plus explicit fiscal/household/firm/bank funding and seller IO goods accounts must remain finite, exactly conserved and economically viable under predeclared baseline conditions. Hard conservation tolerances <1e-8 in aggregate, seller/stock <1e-9, and paid source obligations reconciled rather than omitted.
3. **Cheap 131,072-candidate screen (PUBLIC)** only once the first two gates pass and network confidentiality is addressed.
4. **Staged ~2,048–4,096 public ABM labels plus four adaptive batches** (if costs allow) with a fixed 10–15% untouched grouped source-independent holdout. Do not conflate small-model labels with authentic Test3 economics.
5. **One rare original source anchor × one seed private smoke** ONLY after valid source-specific macro account and IO-scale mapping; then a separate eight-anchor original source certification after independently replicated success. Never automatically dispatch expensive private GitHub Actions from a public candidate-selection workflow.

## Software implementation references (verified)

- **Sensitivity and screening:** SALib Sobol sensitivity design and correct Saltelli/Sobol sampling; [SALib documentation](https://salib.readthedocs.io/en/stable/api/SALib.sample.html). A plain 131,072-point Sobol screening set is not in itself the extended Saltelli design needed for statistically valid Sobol *indices*. Do not confuse screening with variance decomposition.
- **Constraint-first multiobjective search:** [pymoo feasibility-first](https://www.pymoo.org/constraints/feas_first.html) and [pymoo NSGA-II](https://pymoo.org/algorithms/moo/nsga2.html). Feasibility must dominate candidate ranking, not be a loosely weighted objective that permits unpaid goods.
- **Expensive limited-run Pareto optimization:** [BoTorch constrained multi-objective optimization](https://botorch.org/docs/tutorials/constrained_multi_objective_bo) using qNEHVI/qParEGO, only when uncertainty-calibrated proxy models and a manageable number of parameters are available. For hundreds of thousands of candidates, use a vectorized *cheap* classifier/surrogate and a constrained evolutionary algorithm, not a full Gaussian process over all candidates or millions of full ABM calls.
- **No preferred deep neural network at this stage.** Neural nets may be evaluated later as a prediction baseline if source-compatible labeled data become sufficiently large, with grouped holdout, proper uncertainty estimates and deterministic full-ABM confirmation.

## 5. Exact archiving outputs

`N6_SEARCH_PREDECLARED_SPACE.json`, `N6_SCREEN_ALL_CANDIDATES.csv.zst`, `N6_SCREEN_CONSTRAINT_FAILURES.csv`, `N6_ABM_ALL_LABELED_RUNS.csv.zst`, `N6_SURROGATE_GROUP_CV.json`, `N6_ACTIVE_LEARNING_ROUND_LOG.jsonl`, `N6_PARETO_FROZEN_CANDIDATES.csv`, `N6_HOLDOUT_AND_ABLATION_VERDICT.json`, `N6_PROVENANCE_SHA256.json`, source SHA and runtime budgets. Save results to a durable **Git evidence branch or versioned archival release**, not solely ephemeral Actions artifacts. For large CSV use documented bounded chunks plus individual and overall SHA256; do not force large binary artifacts into Git or truncate receipts.

## Decision

**Recommend this search architecture, not direct millions-of-ABM search or a standalone neural net.** The search becomes scientifically meaningful only after authentic source-compatible household income and physical delivery closures exist. Until then, thousands of apparently successful synthetic combinations can perpetuate the same original-source G3 failure.
