"""Necessary but NOT sufficient break-even condition for G2f/G2g synthetic
Leontief unit-output, cost and funded household wage loops.

There is no original 104-sector Test3 A, original household parameter or
country source observation. This is a read-only algebraic diagnostic to test
whether fixed nominal unit prices (=1) can finance unchanged technological
A-required supplier input invoices and original hypothetical wages.

For uniform nominal seller price P and buyer technological input column sum a,
gross nominal inputs = P*a per unit output. Necessary nonnegative value added:
P*(1-a) >= nominal wage per unit. Thus P >= wage/(1-a). Pricing must be
tested in a fully cash-funded household-demand system: raising P alone can
lower real consumption and DOES NOT establish economic success.
"""
from __future__ import annotations
import csv,itertools,json,os
from pathlib import Path
import numpy as np

OUT=Path(os.getenv("N6_G2H_OUTPUT","outputs/n6_g2h"))
OUT.mkdir(parents=True,exist_ok=True)
LOAD=(.35,.48,.65)
WAGES=(.30,.37,.51)
SEEDS=(113,719,2026)
rows=[]
for load,wage,seed in itertools.product(LOAD,WAGES,SEEDS):
    rng=np.random.default_rng(seed)
    A=np.full((4,4),.12)
    sector_coeff=rng.uniform(.75,1.25,4)
    A*=sector_coeff[:,None]
    A*=load/max(float(np.max(A.sum(axis=1))),1e-10)
    total_costs=A.sum(axis=0)
    for j in range(4):
        input_share=float(total_costs[j])
        margin=float(1.-wage-input_share)
        threshold=float(wage/max(1.-input_share,1e-12))
        rows.append({
            "synthetic_sectors_only":4,
            "seed":seed,"io_max_seller_burden":load,
            "nominal_wage_per_output":wage,
            "buyer_sector":j,
            "buyer_input_column_share":input_share,
            "unit_fixed_nominal_sale_price":1.,
            "money_input_invoice_cost":input_share,
            "money_wage_cost":wage,
            "unit_profit_before_any_loan_fee_or_interest":margin,
            "unit_margin_nonnegative":int(margin>=0),
            "minimum_uniform_nominal_price_for_nonnegative_unit_margin":threshold,
            "original_source_104_test3":False,
        })
assert len(rows)==108
groups=[]
for lo,wa in itertools.product(LOAD,WAGES):
    xs=[r for r in rows if r["io_max_seller_burden"]==lo and r["nominal_wage_per_output"]==wa]
    assert len(xs)==12
    groups.append({"io_load":lo,"wage":wa,"sector_seed_observations":len(xs),
        "negative_nominal_margin_sector_seeds":sum(1-r["unit_margin_nonnegative"] for r in xs),
        "fraction_negative_nominal_margin":sum(1-r["unit_margin_nonnegative"] for r in xs)/12,
        "mean_unit_margin":float(np.mean([r["unit_profit_before_any_loan_fee_or_interest"] for r in xs])),
        "max_necessary_uniform_nominal_break_even_price":max(r["minimum_uniform_nominal_price_for_nonnegative_unit_margin"] for r in xs)})
assert len(groups)==9
report={
    "schema":"N6_G2H_PUBLIC_SYNTHETIC_PRICE_WAGE_INPUT_BREAK_EVEN_V1",
    "rows_exact":108,"cells":9,
    "original_test3_104_sector_claims":False,
    "severe_io_wage_cell":next(x for x in groups if x["io_load"]==.65 and x["wage"]==.51),
    "all_io_wage_cells":groups,
    "required_financial_identity":"P_j >= sum_i P_i*A_ij + nominal_wage_j + loan_fees_j + operating_cost_j, per physical output unit",
    "uniform_price_special_case":"P >= nominal_wage/(1-sum_i A_ij); only necessary, not sufficient for household spending or firm solvency",
    "negative_margin_means":"A permanent unfunded operating deficit cannot be repaired by a finite loan stock without changed output price, technology, wage productivity or income/sector allocation.",
    "limitations":[
       "A matches synthetic G2f 4x4 construction only, not original 104-sector Test3 A",
       "Does not assume price increases are harmless: changes purchasing power and nominal wage/asset distribution",
       "Bank interest/fees and investment would further tighten break-even threshold",
       "Sector-specific prices, real wage, credit default and household demand require joint ABM counterfactual",
       "Do not alter the frozen original technological matrix A or historical Q1–Q4 acceptance thresholds",
    ],
}
with (OUT/"G2H_SYNTHETIC_UNIT_COST_ALL_108_SECTOR_SEEDS.csv").open("w",newline="") as h:
    w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/"G2H_UNIT_BREAK_EVEN_VERDICT.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
