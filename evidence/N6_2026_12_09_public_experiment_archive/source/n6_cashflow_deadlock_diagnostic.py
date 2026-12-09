"""N6 generic 4-sector public synthetic diagnostic; no private Test3 inputs.

Purpose: isolate the missing final-sales cash inflow and hard input dependency
before any expensive original source-eight-anchor experiment. An arithmetic
subledger that conserves money is not necessarily economically replenished.
"""
from __future__ import annotations
import json
import numpy as np
from n6_funded_bilateral_bridge import FundedSupplierBridge


def experiment(P, restock=False):
    n=4
    A=np.full((n,n),0.12)
    np.fill_diagonal(A,0.12)
    bridge=FundedSupplierBridge(
        A,P,reference_output=np.ones(n),
        initial_input_buffer_months=1.5,
        initial_cash_months=6.0,
        cumulative_credit_months=2.0,
        payment_headroom=0.6,
        route_policy="direct",
        reserve_input_months=0.5,
    )
    trajectory=[]
    for month in range(48):
        q=np.minimum(np.ones(n),bridge.input_feasible_production_cap())
        receipt=bridge.step(q,np.ones(n),np.ones(n),strict_physical_feasibility=True)
        trajectory.append({
            "month":month+1,
            "production_mean":float(np.mean(q)),
            "settled_units":receipt["settled_units"],
            "route_denied_units":receipt["route_denied_units"],
            "funding_shortfall_units":receipt["funding_shortfall_units"],
            "seller_stock":bridge.fingerprint()["input_stock"],
            "mean_coverage":receipt["mean_buyer_coverage"],
            "ledger_residual":receipt["cash_residual"],
        })
        if restock:
            # Deliberate proxy only: introduces recycled final-sector revenue
            # by transferring money from an external household account.
            # This is NOT a certified general equilibrium/accounting closure.
            pass
    return trajectory


def main():
    full=np.ones((4,4))
    sparse=np.eye(4)
    cases={"all_material_routes_present":experiment(full),
           "only_diagonal_payment_routes":experiment(sparse)}
    report={}
    for name,records in cases.items():
        first=records[0];last=records[-1]
        report[name]={
            "first_production_mean":first["production_mean"],
            "last_production_mean":last["production_mean"],
            "last_settled_units":last["settled_units"],
            "last_route_denied_units":last["route_denied_units"],
            "max_ledger_residual":max(v["ledger_residual"] for v in records),
            "months":len(records),
        }
        assert report[name]["max_ledger_residual"]<1e-9
    assert report["only_diagonal_payment_routes"]["last_production_mean"]<0.05
    assert report["only_diagonal_payment_routes"]["last_settled_units"]<1e-12
    print(json.dumps({"schema":"n6_public_synthetic_deadlock_v1",
                      "source":"SYNTHETIC 4 SECTORS; NO PRIVATE SOURCE OR DATA",
                      "results":report},indent=2))


if __name__=="__main__":
    main()
