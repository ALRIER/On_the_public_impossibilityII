"""N6 G1: synthetic factorial mechanisms; no original Test3 source/data.

Predeclared 4-sector physical network with all strictly positive A.
Crosses payment-route completeness, settlement policy, initial firm liquidity,
and bounded credit. Strict hard input caps and unchanged technology throughout.
Only a DIAGNOSTIC screen; does not imply 104-sector source compatibility.
"""
from __future__ import annotations

import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np
from n6_funded_bilateral_bridge import FundedSupplierBridge

HERE=Path(os.environ.get("N6_PUBLIC_OUTPUT_DIR","outputs/n6_factorial"))
EPS=1e-12


def run_one(route,mode,cash,credit):
    n=4
    A=np.full((n,n),0.12,dtype=float)
    P=np.ones((n,n),dtype=float) if route=="complete" else np.eye(n,dtype=float)
    bridge=FundedSupplierBridge(
        A,P,np.ones(n),
        initial_input_buffer_months=1.5,
        initial_cash_months=cash,
        cumulative_credit_months=credit,
        payment_headroom=0.6,
        route_policy=mode,
        reserve_input_months=0.5
    )
    histories=[]
    for period in range(48):
        feasible=bridge.input_feasible_production_cap()
        production=np.minimum(np.ones(n),feasible)
        rec=bridge.step(production,np.ones(n),np.ones(n),
                        strict_physical_feasibility=True)
        histories.append((float(np.mean(production)),rec))
    outputs=[x[0] for x in histories]
    receipts=[x[1] for x in histories]
    return {
        "route_support":route,
        "settlement_mode":mode,
        "initial_cash_months":cash,
        "credit_months":credit,
        "first_output":outputs[0],
        "month_12_output":outputs[11],
        "month_48_output":outputs[-1],
        "mean_months_25_48_output":float(np.mean(outputs[24:])),
        "first_month_under_90pct":next((i+1 for i,x in enumerate(outputs) if x<.9),0),
        "total_route_denied_units":sum(r["route_denied_units"] for r in receipts),
        "total_cash_funding_shortfall":sum(r["funding_shortfall_units"] for r in receipts),
        "total_settled_units":sum(r["settled_units"] for r in receipts),
        "mean_available_input_cover":float(np.mean([r["mean_buyer_coverage"] for r in receipts])),
        "max_cash_residual":max(r["cash_residual"] for r in receipts),
        "max_material_residual":max(r["material_residual"] for r in receipts),
        "total_new_credit":sum(r["new_credit"] for r in receipts),
    }


def main():
    rows=[]
    for route,mode,cash,credit in itertools.product(
        ("complete","diagonal_only"),
        ("direct","two_hop","zero_frictions"),
        (0.0,2.0,6.0),
        (0.0,2.0,6.0)
    ):
        rows.append(run_one(route,mode,cash,credit))
    assert len(rows)==54
    assert all(r["max_cash_residual"]<1e-9 and r["max_material_residual"]<1e-9
               for r in rows)
    canonical={ (r["route_support"],r["settlement_mode"],
                 r["initial_cash_months"],r["credit_months"]):r for r in rows }
    baseline=canonical[("complete","direct",6.0,2.0)]
    sparse=canonical[("diagonal_only","direct",6.0,2.0)]
    assert baseline["month_48_output"]>.99,baseline
    assert sparse["month_48_output"]<.01,sparse
    zeros=[r for r in rows if r["month_48_output"]<.01]
    active=[r for r in rows if r["month_48_output"]>.9]
    # Supplemental topology falsification: sparse but 2-hop-connected STAR.
    # This explicitly distinguishes two-hop financial reachability from
    # disconnected diagonal-only P; A remains strictly positive and identical.
    n=4
    Astar=np.full((n,n),0.12)
    Pstar=np.eye(n)
    Pstar[0,:]=1.
    Pstar[:,0]=1.
    star_cases={}
    for mode in ("direct","two_hop"):
        bridge=FundedSupplierBridge(Astar,Pstar,np.ones(n),
            initial_input_buffer_months=1.5,initial_cash_months=6.,
            cumulative_credit_months=2.,payment_headroom=.6,
            route_policy=mode,reserve_input_months=.5)
        outputs=[];route_denied=0.;settled=0.;max_res=0.
        for month in range(48):
            q=np.minimum(np.ones(n),bridge.input_feasible_production_cap())
            rec=bridge.step(q,np.ones(n),np.ones(n),strict_physical_feasibility=True)
            outputs.append(float(np.mean(q)))
            route_denied+=rec["route_denied_units"]
            settled+=rec["settled_units"]
            max_res=max(max_res,rec["cash_residual"],rec["material_residual"])
        star_cases[mode]={"month48_output":outputs[-1],
            "total_denied":route_denied,"total_paid_goods":settled,
            "max_cash_material_residual":max_res}
    assert star_cases["direct"]["month48_output"]<.01,star_cases
    assert star_cases["two_hop"]["month48_output"]>.99,star_cases
    report={
        "schema":"n6_g1_public_synthetic_factorial_v1",
        "provenance":"SYNTHETIC 4 SECTORS ONLY: no private model, A/P, parameters or original economic data",
        "factors":{"route_support":["complete","diagonal_only"],
                   "payment_modes":["direct","two_hop","zero_frictions"],
                   "initial_cash_months":[0,2,6],
                   "credit_months":[0,2,6],
                   "months":48},
        "n_cases":len(rows),
        "supplemental_star_topology_direct_vs_two_hop":star_cases,
        "important_two_hop_limit":"Current bridge authorizes 2-hop eligibility and charges fees but does NOT post an explicit intermediary account transfer per hop; this is a mechanism preflight, not final settlement certification.",
        "n_output_collapse_under_1pct":len(zeros),
        "n_sustained_over_90pct":len(active),
        "full_routes_reference_last_output":baseline["month_48_output"],
        "sparse_direct_reference_last_output":sparse["month_48_output"],
        "settlement_mode_summary":{},
        "route_support_summary":{},
        "interpretation":"Factorial test separates direct support, credit, and routing in synthetic economy. No source Test3 economic certification."
    }
    for dimension in ("settlement_mode","route_support"):
        for value in sorted({r[dimension] for r in rows}):
            subset=[r for r in rows if r[dimension]==value]
            report[dimension+"_summary"][value]={
                "n":len(subset),
                "mean_month48_output":float(np.mean([r["month_48_output"] for r in subset])),
                "n_under_1pct":sum(r["month_48_output"]<.01 for r in subset),
                "n_above_90pct":sum(r["month_48_output"]>.9 for r in subset)
            }
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/"G1_PUBLIC_FACTORIAL_DIAGNOSIS.csv").open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    (HERE/"G1_PUBLIC_FACTORIAL_DIAGNOSIS.json").write_text(
        json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
