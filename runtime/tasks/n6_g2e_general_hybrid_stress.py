"""G2e broad public validation of G2d five-mechanism hybrid under independent
synthetic network, credit, cost, cash and payment outage variations.

Imports only PUBLIC hypothetical G2d and G2b implementations. This is NOT
original 104-sector Test3 certification. Keeps every negative case.
"""
from __future__ import annotations
import csv,itertools,json,os
from pathlib import Path
import numpy as np
from n6_g2d_five_country_hybrid import Hybrid,FEATURES
from n6_g2b_bank_rail_and_income_falsification import experiment

def scenario(network,design,seed,io_load,wage,opening,outage):
    configs={"none":set(),"minimal":{"two_hop","bank_rail"},
             "full":set(FEATURES),"without_rail":set(FEATURES)-{"bank_rail"}}
    f={name:name in configs[design] for name in FEATURES}
    h=Hybrid(network,f)
    rng=np.random.default_rng(seed)
    sector_coeff=rng.uniform(.75,1.25,size=4)
    h.A=h.A*sector_coeff[:,None]
    h.A=h.A*(io_load/max(float(np.max(h.A.sum(axis=1))),1e-10))
    h.stock=h.A*1.5
    h.wage_per_unit=wage
    h.firms[:]=opening
    h.household=opening*2.3
    h.bank=-float(h.firms.sum()+h.household)
    h.money0=0.
    baseline_P=h.P.copy()
    monthly=[]
    for month in range(48):
        h.P=baseline_P.copy()
        if outage and 12<=month<18:
            # Genuine operational blackout, changing eligibility not goods A.
            h.P[:,::2]=np.eye(4)[:,::2]
        monthly.append(h.step())
    return {
        "n":4,"network":network,"design":design,"seed":seed,
        "io_load":io_load,"wage_cost":wage,"initial_firm_cash":opening,
        "payment_outage":int(outage),"months":48,
        "output_last":monthly[-1]["production"],
        "output_last12":float(np.mean([x["production"] for x in monthly[-12:]])),
        "output_min":float(min(x["production"] for x in monthly)),
        "first_below_90pct":next((x["month"] for x in monthly if x["production"]<.9),0),
        "wages_paid":float(sum(x["wages_paid"] for x in monthly)),
        "final_sales_paid":float(sum(x["final_sales_paid"] for x in monthly)),
        "supplier_invoice_paid":float(h.total_paid),
        "intermediary_payment_count":h.total_paths,
        "bankrail_payment_count":h.total_bankrail,
        "max_money_residual":h.max_cash_residual,
        "max_material_residual":h.max_material_residual,
        "max_seller_capacity_residual":h.max_goods_residual,
        "original_economy_certified":False,
    }

def main():
    out=Path(os.getenv("N6_G2E_OUTPUT","outputs/n6_g2e"))
    out.mkdir(parents=True,exist_ok=True)
    cases=[];errors=[]
    # 3 graphs x 4 designs x 3 seeds x 3 economy combinations x outage =
    # 216 genuinely independent new 48-month trajectories.
    economics=((.35,.30,.65),(.48,.37,.35),(.65,.51,.20))
    jobs=itertools.product(("complete","star","isolated"),
        ("none","minimal","full","without_rail"),(113,719,2026),
        economics,(False,True))
    for network,design,seed,(load,wage,cash),outage in jobs:
        try:
            cases.append(scenario(network,design,seed,load,wage,cash,outage))
        except Exception as e:
            errors.append({"network":network,"design":design,"seed":seed,
                "io_load":load,"wage_cost":wage,"cash":cash,
                "outage":int(outage),"exception":str(e)})
    # Separate 104-sector scaling checks use another already tested
    # synthetic-only accounting implementation. They are NOT equivalent to
    # the G2d engine and are labeled as a distinct implementation.
    scale104=[];scale_errors=[]
    for net,policy in itertools.product(("full","diagonal"),
                                         ("direct","bank_rail")):
        try:
            scale104.append(experiment(104,net,policy,True,4.,0.,1.,24))
        except Exception as e:
            scale_errors.append({"network":net,"policy":policy,"exception":str(e)})
    lookup={(r["network"],r["seed"],r["io_load"],
            r["payment_outage"],r["design"]):r for r in cases}
    pairs=[]
    for r in cases:
        if r["design"]!="full":continue
        peer=lookup.get((r["network"],r["seed"],r["io_load"],r["payment_outage"],"none"))
        if peer:
            pairs.append({"network":r["network"],"seed":r["seed"],
             "io_load":r["io_load"],"outage":r["payment_outage"],
             "full_output_last12":r["output_last12"],
             "no_hybrid_output_last12":peer["output_last12"],
             "paired_difference":r["output_last12"]-peer["output_last12"]})
    compare=lambda t:sum(1 for x in pairs if t(x["paired_difference"]))
    all_residuals=all(
        x["max_money_residual"]<1e-8
        and x["max_material_residual"]<1e-9
        and x["max_seller_capacity_residual"]<1e-9 for x in cases)
    all_scale=all(x["max_cash_residual"]<1e-8 and
        x["max_material_residual"]<1e-8 for x in scale104)
    gate={
      "schema":"N6_G2E_PUBLIC_HYBRID_GENERAL_STRESS_V1",
      "source":"PUBLIC SYNTHETIC 4-SECTOR HYBRID + SEPARATE 104-SECTOR SYNTHETIC SCALING ENGINE",
      "scenarios_expected":216,"scenarios_executed":len(cases),
      "scenarios_execution_errors":len(errors),
      "new_104_sector_control_cases":len(scale104),
      "new_104_sector_errors":len(scale_errors),
      "four_sector_monthly_transitions":48*len(cases),
      "source_scale_control_monthly_transitions":24*len(scale104),
      "matched_full_vs_no_hybrid_pairs":len(pairs),
      "hybrid_better_pairs":compare(lambda x:x>1e-8),
      "hybrid_equal_pairs":compare(lambda x:abs(x)<=1e-8),
      "hybrid_worse_pairs":compare(lambda x:x< -1e-8),
      "mean_pair_difference":float(np.mean([x["paired_difference"] for x in pairs])) if pairs else None,
      "full_hybrid_cases_over_90pct":sum(r["output_last12"]>=.9 for r in cases if r["design"]=="full"),
      "full_hybrid_cases_under_10pct":sum(r["output_last12"]<.1 for r in cases if r["design"]=="full"),
      "max_four_sector_money_residual":max((r["max_money_residual"] for r in cases),default=None),
      "max_104sector_money_residual":max((r["max_cash_residual"] for r in scale104),default=None),
      "exact_money_goods_and_capacity_in_all_successful_simulations":bool(all_residuals and all_scale),
      "general_engineering_gate_pass":bool(len(cases)==216 and not errors and
         len(scale104)==4 and not scale_errors and len(pairs)==54 and
         all_residuals and all_scale),
      "original_test3_certified":False,
      "interpretation":"This is a broad falsification and stress screen; outcomes can deteriorate without implying invalid accounting. Historical original N6 source G3 remains NO.",
    }
    def save(name,rows):
        if rows:
            with (out/name).open("w",newline="") as h:
                w=csv.DictWriter(h,fieldnames=list(rows[0]))
                w.writeheader();w.writerows(rows)
    save("G2E_PUBLIC_GENERAL_216_CASES.csv",cases)
    save("G2E_MATCHED_FULL_VS_CONTROL.csv",pairs)
    save("G2E_104_SYNTHETIC_SCALING.csv",scale104)
    save("G2E_EXECUTION_FAILURES.csv",errors+scale_errors)
    (out/"G2E_PUBLIC_GENERAL_VERDICT.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(gate,indent=2),flush=True)
    if not gate["general_engineering_gate_pass"]:raise SystemExit(2)

if __name__=="__main__":
    main()
