# N6 G2d — five-country-inspired hybrid: evidence, factorial results, and promotion decision

**Public experimental source:** `runtime/tasks/n6_g2d_five_country_hybrid.py`.
**Completed Actions run:** https://github.com/ALRIER/On_the_public_impossibilityII/actions/runs/48401434819
**Artifacts:** `n6-g2d-96-five-country-hybrid-factorial`, holding 96-case CSV, 4,608 month-level account receipts, full JSON gate. All work in the public repository; no private-source or private GitHub Actions compute.

## How the 5 countries were selected, and what the comparison actually means

Original private frozen H1 data contains 146 reference countries and 3 country-level macro measurements (household consumption/GDP, GDP-growth volatility and unemployment), with a median/MAD robust Euclidean distance. The final H3A05 ordinary economy freeze independently identifies Indonesia as its nearest empirical country. Recalculating the 146-country descriptive nearest-neighbor ordering around the final reference's original three moments also places Hong Kong, Peru, Ecuador and Mongolia among the top five. This is a **statistical similarity shortlist, NOT evidence of shared monetary institutions or superior causal performance**, and must not be confused with the earlier A00–A07 comparisons to Fiji/Panama/Macao or the separately held out OECD/IMF 36-country panel.

The analysis and code use *only publicly documented mechanisms as hypotheses*: no private H1 country panel, source A/P, old anchor vectors, sector identifiers, original commercial data or confidential manuscripts were exported to this repository.

## Institutional evidence and adaptation (not a claim these exact interventions operate the same way nationally)

| Country and documented real-world infrastructure | New **hypothetical** ABM module | Bottleneck being tested | Authoritative evidence |
|---|---|---|---|
| Indonesia — QRIS bank/non-bank interconnection and retail payment accessibility | `wallet_access`: available fraction of actually held household money (0.55 vs 1.0 synthetic) | Households possess money but cannot readily purchase goods using available payment channels | [Bank Indonesia QRIS](https://www.bi.go.id/en/fungsi-utama/sistem-pembayaran/ritel/kanal-layanan/QRIS/default.aspx) |
| Hong Kong — Faster Payment System connecting banks and stored-value facilities with near-instant 24/7 payments | `instant_settlement`: immediate or next-month cash settlement into real seller balances with overnight escrow | Pending receipts impede working capital | [HKMA FPS](https://www.hkma.gov.hk/eng/key-functions/international-financial-centre/financial-market-infrastructure/faster-payment-system-fps) |
| Peru — central-bank interoperability rules for digital wallets including Yape/Plin | `two_hop`: permitted paid financial two-hop routing through a genuine intermediary, with fee and real debits/credits | Missing *direct* buyer-supplier payment route despite a reachable intermediary | [BCRP Interoperability Circular 0024-2022](https://www.gob.pe/institucion/banco-central-de-reserva-del-peru/normas-legales/3581993-0024-2022-bcrp) |
| Ecuador — Banco Central SPI interbank transfers and public-entity remuneration/payment channel | `funded_transfers`: explicitly tax-funded household benefits paid from **collected prior taxes** only | Unfunded income promises / missing public payer. This fiscal-funding model is OUR hypothetical adaptation, NOT demonstrated to be the country's actual benefit-financing rule | [BCE SPI](https://www.bce.fin.ec/sistema-de-pagos/sistema-central-de-pagos/sistema-de-pagos-interbancarios-spi/) |
| Mongolia — central bank RTGS for high-value and ACH+ for low-value payments, distinct settlement infrastructure | `bank_rail`: separately labeled, bank-cleared supplier invoice with actual buyer debit, seller credit and bank fee; a new policy rail independent of original P | Supplier relationships financially unreachable via any positive-P payment path | [Bank of Mongolia Payment System](https://www.mongolbank.mn/en/p/1301) |

## Completed controlled simulation

Prospective **full 2^5 factorial** over the five opt-in mechanism switches for each of three artificial payment topologies (complete, star, isolated), for **96** independent 48-month synthetic trajectories (**4,608 monthly receipts**). All share the **same unchanged 4×4 physical A**, and supplier deliveries can never exceed physically produced output. Household purchases are limited by current cash and actually available final goods; wages and transfers must be paid. Fee-bearing payment paths require real funds and keep a recipient; seller receipts can remain in escrow until the next month.

- **Full 5-module bundle:** month-37–48 average production **100%** of normalized 4-sector physical reference output in both star and isolated network.
- **No modules:** month-37–48 average production **0%** for both star and isolated network.
- **All 8 engineered gates pass**, including strict double-entry cash conservation, material conservation, seller-output feasibility, genuine paid route use, funded final-goods purchases, and real tax-financed transfers.
- Five leave-one-out controls: removing `wallet_access`, `instant_settlement`, `two_hop`, or `funded_transfers` separately kept output **100%** in both assessed network regimes. **These components are *not yet established as required* for production survival under the chosen synthetic demand/credit conditions.**
- Removing `bank_rail` returned **isolated** topology production to **0%**; star still survived at **100%** because the two-hop channel can finance all required relationships in that synthetic star. Thus **bank rail is decisive in the isolated network but redundant when all needed intermediary paths are accessible**.
- Zero output in the no-feature control is a deliberately severe support failure, so a 100% recovered output does NOT estimate the actual country's causal policy effect or real Test3 source economic output.
- The artifact contains all 96 positive, neutral and negative arms, their accounts, input flows and objective, not just the chosen bundle.

## Implementation decision / what we actually incorporate

**Incorporated as versioned experimental public candidate:** the modular five-feature `Hybrid` reference with original-free synthetic control code. **Do not incorporate into the canonical private source, publish macro scientific success, relabel old Q2 structural bands, or spend private runner credits.**

For later source-compatible engineering, prioritize: **(A)** bank rail *only for strictly unreachable mandatory invoice routes*, with all payment and fees accounted; **(B)** legitimate two-hop settlement when it exists; **(C)** household/fiscal funding closure and real goods sales consistent with authentic original Test3 wages and price×quantity. Treat wallet accessibility and instant clearing as secondary sensitivity dimensions, not unearned model fixes. Compare a `bank_rail=false` physically infeasible network with the minimal policy rail, and a `bank_rail=true` feasible graph; report changes to economic concentration and costs and KEEP original P unchanged.

## Evidence standards before source adoption

1. **Source-real income obligations:** no `source_income` paid unless backed by specific employer or fiscal/deposit payer; reconcile household cash, firm wage liability, original wealth changes, bank credit and every actual final sale. Synthetic nominal wages are not original 10-parameter income equations.
2. **Actual original A units:** private read-only test of source sector output vs physical gross shipments and final demand; public tests use only artificial A, never claim source feasibility.
3. **Financial routing:** use the bank rail only as clearly separate compensating/payment institution, never secretly add P edges or free material suppliers; report rail reach, fees and empirical Q2 consequences.
4. **Control of complexity:** follow an incremental, ablation-based introduction into a *new opt-in* mechanism. A component does not become a permanent part of the scientific model just because the full synthetic bundle works. Verify a source-compatible 1-anchor smoke only after account/units gate passes.
5. **Keep original research:** Q1 matched shocks, Q2 six frozen structural bands, Q3 country-neighbor/domain sensitivity, and Q4 six original developmental failures remain independent obligations. ML-based network optimization is downstream, after new economic labels are valid.

**G2d decision: PUBLIC ENGINEERING PASS; ORIGINAL TEST3/ N6 ECONOMIC CERTIFICATION STILL NO.**
