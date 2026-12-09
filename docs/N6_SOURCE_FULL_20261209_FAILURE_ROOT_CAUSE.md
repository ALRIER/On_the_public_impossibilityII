# N6 source-full 2026-12-09 — decisive no-more-loop diagnosis

**Part of the larger program, not a standalone replacement:** See [single unified Test3 N1–N6 and reviewer Q1–Q4 roadmap](TEST3_UNIFIED_RESEARCH_PROGRAM_N1_N6_AND_REVIEWER_Q1_Q4.md), which integrates the earlier N5 and N6 master protocols, H0–H3 and reviewer completion obligations. G1's 54-case public factorial test and indirect payment-path proof-of-concept have now passed in [run 48389488002](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48389488002). Next specific implementation issue: [G2 real two-hop payment and economy-wide cash closure](https://github.com/ALRIER/On_the_public_impossibilityII/issues/1). No original source economic certification claimed.\n\n## Update: G3 source-linked integration attempted and failed, not merely pending

Following the public G2 72-case synthetic pass, original-source one-anchor G3 inherited-only test [private run 48394998661](https://github.com/ALRIER/Complex-Agent-Based-Economic-Models/actions/runs/48394998661) preserved 85/85 old source moment parity (max 0). Real income/sales/cash reconciliation and no-shock economics FAILED: active inherited production **0.8509%** of old inherited N4, mean original household income due ~7.2672 versus actually paid ~0.1617, and paid final sales only **2.56e-8** against planned spending **7.1822**. Original Model A, original anchors and old acceptance decisions remain unchanged. Ledger residual under 1e-9 is not economic feasibility.

A separate [full directed payment-reachability audit, private run 48394869915](https://github.com/ALRIER/Complex-Agent-Based-Economic-Models/actions/runs/48394869915) showed mean reconstructed original indispensable physical input support **98.7085% even with all path lengths**, not 100%. Inherited covers all paths. Earlier informal two-hop "100%" statement was mistaken (it referred to inherited). The reconstructed P network remains incompatible with a subset of indispensable physical A invoice relationships unless a separately justified and paid bank routing rail or valid technology substitution is introduced.

**Revised priority:** stop G3 reruns. Independently reconcile original income with real firms' wage bills and actual household cash balances; replace unfinanced macro expenditure claims with fully backed purchases in the experimental mode; ensure sellers can supply the frozen A-required physical baskets given actual source sector production. Publicly pretest bank-mediated eligible-money transfers separately from A and P, with explicit fees and receipts, not fictitious materials. Then and only then authorize another single-anchor private test. Scientific NO unchanged.

## Provenance and boundaries

Full original-source experiment in canonical private `ALRIER/Complex-Agent-Based-Economic-Models`: [Actions run 48385849465](https://github.com/ALRIER/Complex-Agent-Based-Economic-Models/actions/runs/48385849465). All raw original model records, frozen economic parameters, economic inputs and full archived logs remain in the **private** branch `n6-private-source-full-48385849465` (evidence directory `results/Test3/N6_transmission_and_identifiability/source_integrated_certification/local_runs/20261209T192647Z`). The script executed and archived both smoke and full; overall scientific decision **NO**, despite GitHub Actions concluding **success** because the workflow deliberately records negative results as evidence.

This public report contains **only aggregate numeric diagnostic metrics and high-level code audit**, no original input matrices, economic anchor rows, confidential source, raw case-level outputs or private ZIP.

## Direct evidence (full original source)

- Original model: 8 of 8 frozen economic anchors, 2 seeds each, 85 economic moments each; 32 zero/sham comparisons across original N4 vs new N6 each matched **exactly** (max |moment difference| = **0.0**).
- Active actual Test3 run: **32** matched comparisons (8 anchors × 2 seeds × inherited/reconstructed); **all 32 FAIL** no-shock 90%-of-old-production viability.
- Active production/baseline ratio: min **0.0075968914**; mean **0.0084207901**; max **0.0110040773**. Thus average active output **0.842%** of baseline, not 84.2%, and not 0.84% decline.
- Average output ratio inherited vs old: **0.0089524305**; reconstructed vs old: **0.0078891497**. New reconstruction is **not** rescuing production.
- Mean active supplier-input coverage: **0.0096350767**, approximately **0.9635%**. `N4_INPUT_SHORTFALL_MEAN`: **0.9903150650**. N6 paid settlement units mean **0.00029179393**; reconstructed arm exactly **zero** paid settlements across its 16 active cases. Material and cash conservation residual maxima across cases below **1e-12**.
- `N6_PAYMENT_CAPACITY_SHORTFALL_MEAN` is **0.0** in every one of 32 cases, while paid units collapse. **Therefore treating this metric alone as evidence of adequate finance is misleading**. It may refer only to already-routed/allocatable invoices and miss denied routes / upstream supply absence. The source reports `route_denied_units`, `funding_shortfall_units`, `physically_allocatable_units` at individual bridge-step level but original Test3 output only aggregates a narrower subset.
- N6 own stock input shortfall mean approximately zero **because production is hard-capped to physically held stocks**, not because supply is adequate. Near-zero unmet input units with near-zero output is not economic viability.
- Original full run logged `RuntimeWarning: overflow encountered in exp` and `invalid value encountered in divide` in original sector price/consumption routines. The test did not fail on those warnings, but future full runs need per-anchor finite/moment diagnostics.

## Code-level plausible causes, not independently confirmed causation

1. **Missing circular income**: The experimental `FundedSupplierBridge` charges firms cash for intermediate invoices, credits suppliers, and issues limited bank loans, but does **not** credit firms when households purchase final goods; its ledger is expressly *not* consolidated with original household income, wages, wealth, firm cash or bank funding. Money conservation is internally exact while firms may be starved of spendable liquidity.
2. **Mandatory material inputs disconnected from payment coverage**: all positive `A[i,j]` are indispensable under `min_i inventory[i,j]/A[i,j]`, but eligible supplier invoices require positive `P[i,j]`. If any needed physical input has no directly eligible route, that purchaser loses that essential item and must halt, even if other payments work. Critically, private results show **all 16 reconstructed cases settle zero units**. This warrants inspecting `A>0 & P==0` on authorized private compute and verifying row/column orientation and whether the reconstructed graph can cover required essential inputs. Do **not** silently overwrite `A` or invent missing physical deliveries.
3. **Endogenous supplier shutdown loop**: deliverable inputs from a seller are bounded by that seller's current production. When firms can't produce due to one missing input, other firms cannot buy from them, magnifying failure. Payments must be backed by production, not just an accounting placeholder.
4. **Unit mismatch to audit**: Test3 instantiates the bridge using `reference_output=np.ones(n)`, although Test3 sector production and values vary dynamically; the bridge's initial firm cash, credit limits, inventory buffers, invoice throughput, and desired demand must be calibrated to **matching monetary and physical units**. Fixed reference one is unproven as a valid scaling reference.

These four mechanisms can act together. **Do not declare a unique root cause from aggregate results alone.**

## Public synthetic control executed and passed

[Public Actions run 48387081819](https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48387081819), source `runtime/tasks/n6_cashflow_deadlock_diagnostic.py`. This is 4 synthetic sectors, 48 months, with constant reference demand and physical technology, *not* original source Test3 economic validation:

- With payment routes present for **every indispensable** input, month-48 mean production = **1.0** (100% of this synthetic baseline); settled input units = **1.92**.
- With ONLY diagonal payment routes, but all four materials mandatory per buyer, month-48 mean production = **0.0**, settled input units = **0.0**.
- Maximum internal cash-ledger residual = **0.0** in both arms.

**Interpretation:** This experimentally reproduces a routing/physical-basket contradiction as a *sufficient* mechanism for zero production under the actual public bridge implementation. It strengthens priority **#1: audit and repair the consistency between A's indispensable suppliers and P's eligible payment routes**, retaining real A and explicit, paid, physically shipped inputs. Because the all-routes synthetic case survives without final-sales cash infusion, the missing final-sales loop is **not proven necessary** for this synthetic collapse. Still, its absence from the original economic Test3 remains a scientific accounting defect that must be repaired separately. Also, the final route-denial counter is zero when the economy has already completely shut down, so analyze route denial **over time** and count structural impossible A/P matches ex ante, not just the terminal metric.

## Confirmed private canonical 104-sector A/P structural audit (no simulation)

[Private Actions audit run 48387241422](https://github.com/ALRIER/Complex-Agent-Based-Economic-Models/actions/runs/48387241422) completed successfully using the actual canonical Test3 physical matrix and all **32** frozen reconstructed panels. It printed only aggregate counts:

| Quantity | Inherited N1 payment graph | Reconstructed N2b (32 mean) |
|---|---:|---:|
| Physically indispensable nonzero A input edges | 10,465 | 10,465 |
| Positive eligible direct P edges | 10,465 | 8,919.6875 |
| Mandatory A edges with direct payment coverage | **100%** | **85.1967869%** |
| Mean share of physical A input mass without direct route | **0%** | **0.14076795%** |
| Buyers with at least one indispensable unpayable supplier | **0/104** | **103/104 in every structure** |
| Any frozen structure fully covers mandatory A edges | **YES** | **NO** |

**Decisive consequence:** A seemingly small **0.14% of physical input mass** lost by missing routes can destroy almost all output when every positive A coefficient is treated as technologically indispensable through a minimum-input bottleneck. This directly supports the reconstructed-network failure, and shows why interpreting preserved A column totals as proof of runnable material flow is insufficient.

**Equally important:** The inherited network has **100% essential route support** and nevertheless produced about 0.895% of original output in the full Test3 active integration. Therefore *missing edges do not explain the inherited-network collapse*. A **second, independent** defect or economically unrealistic mechanism remains, among liquidity recycling, units/prices, endogenous supplier allotment/production-feedback timing, and missing receipts. These must be separated with diagnostics. Do not claim one route addition solves the full N6.

The canonical model reports 10465 nonzero A input edges. Reconstructed graph density removes around 14.8% of these support edges, though their total physical A coefficients are small. Important: unrestricted graph completion would change the empirical payment-network structure, so we must distinguish legitimate paid indirect routes, supplier substitution with valid reallocation, and incompatible network designs; never silently insert free shipments or modify frozen A.

## Permanent exit plan — test structural falsifications, not arbitrary parameter tuning

### Gate A: expose real mechanism and material-support audit (cheap, no original rerun)
- At the source bridge boundary, instrument monthly gross payment requests, routes eligible, routes denied, physical seller allotments, invoices settled, cash/loans, household purchases, firm sales revenue, wages and bank balances.
- For inherited and reconstructed, calculate counts and importance-weighted physical mass of `A[i,j] > 0 and P[i,j] == 0`, broken down by sector buyers. Compare reconstructed graph with mandated physical basket and invoice eligibility, using consistent orientation.
- Test model-implied no-shock ability to maintain viable production before enabling additional shock studies.
- Distinguish *routing denial*, *supplier production absence*, *financing denial*, *price scale*, and *material exhaustion* as distinct noninterchangeable bottlenecks. Make receipt metrics explicit.

### Gate B: strict synthetic controls in the PUBLIC worker, with no old Test3 source/data
- Build deterministic small 4-sector example with `A>0`, full payment routes and sparse routes, fixed real units and prices.
- Test alternate settlement variants: (i) frozen current ring-fenced ledger; (ii) genuinely balanced household-final-sales + firm-wage/bank accounting implementation after it exists; (iii) lossless physically valid route expansion (if permitted by declared rules); (iv) zero-friction credit only as a **diagnostic upper bound**, not an economic model claim.
- Require paid input deliveries, nonnegative input inventories, exact material/cash identity, no overnight fictitious physical shipments, economically positive no-shock output and explicit supplier-specific structural effects. Compare fixed seeds.
- No assumption that simply raising cash/credit or weakening the technological constraints resolves the actual model.

### Gate C: ONE private source smoke after a genuinely revised mechanism
- Only after tests in B pass and the source-specific A/P support audit is understood.
- One anchor, one seed, inherited + reconstructed, no-shock matched comparison. Require exact old observe-only parity; active production ratio >=0.9 at predeclared no-shock parameters; all money/material identities fully coupled to original household/firm bank flows; no overflow or invalid source moments.
- If FAIL, stop: repair the identified mechanism, not historical acceptance bands. **No full 8×2 rerun.**

### Gate D: ONE full original 8×2 validation, then independent holdout
- Only if C passes. Preserve old H0/N3/Q1/Q4 failures as historical evidence.
- No arbitrary new parameters to force viability. Inspect inherited vs reconstructed *on fixed matched economics*, then test economically meaningful shocks; report output, employment, consumption, concentration, shock propagation and unintended network effects with uncertainty.
- Continue to independent macro and accounting validation before saying N6 is scientifically certified.

## Work performed in public repo

`runtime/tasks/n6_cashflow_deadlock_diagnostic.py` supplies a synthetic no-private-data four-sector structural falsification of sparse payment routes versus required material inputs. This isolates the hard `A/P` support contradiction; it does **not** establish or replace full cashflow integration.

**Decision:** The evidence is not just a bad parameter fit. It shows a structural incompleteness in the novel economic payment/goods coupling. Stop full private runs until physical routing, income recycling, economic unit scaling and transaction timing are addressed. Q1/Q2 remain scientific obligations; Q3/Q4 network tuning resumes after a viable, independently auditable coupling.
