"""G2k exhaustive longitudinal verification of ALL 273 original early
engineering/economic viable public policies, not merely top-24 finalists.

Reads original permanently backed policy CSV, leaves thresholds unchanged.
4 inspected economic stress contexts × 240 months (secondary assessment).
A genuinely unseen future holdout is reserved only if any configuration
passes all unchanged economic gates. True loan vintage overdue is reported.
Only public four-sector synthetic A is used; private source Test3 is NEVER
imported or certified.
"""
from __future__ import annotations
import csv,gzip,json,os
from pathlib import Path
from n6_g2k_exante_procurement_vintage_factorial import (
 run_one,aggregate,gate,HOLDOUT_CONTEXTS,SWITCHES)
SOURCE=Path(os.getenv("N6_G2K_ORIGINAL",
 "evidence_checkout/results_public/N6_G2K_PUBLIC_EXANTE_PROCUREMENT/output"))
OUT=Path(os.getenv("N6_G2K_ALL_OUT","outputs/n6_g2k_all273"))
OUT.mkdir(parents=True,exist_ok=True)
def read():
    with gzip.open(SOURCE/"G2K_ALL_648_TRAIN_POLICIES.csv.gz","rt",newline="") as h:
        return list(csv.DictReader(h))
def policy(r):
    return {"pricing":"cost_plus","credit_limit":float(r["credit_limit"]),
      "reserve_ratio":float(r["reserve_ratio"]),
      "surplus_repay_fraction":float(r["surplus_repay_fraction"]),
      "prefinance_fraction":float(r["prefinance_fraction"]),
      "repay":True,"bank_rail":True,"instant":True,"fiscal":False,
      **{k:r[k]=="True" for k in SWITCHES}}
def save(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def main():
    first=read()
    selected=[r for r in first if int(r["train_economic_pass"])]
    assert len(first)==648 and len(selected)==273
    rows=[];errors=[]
    for i,r in enumerate(selected):
        try:
            ys=[run_one(policy(r),context,240) for context in HOLDOUT_CONTEXTS]
            a=aggregate(ys)
            rows.append({"id":r["id"],
              **{k:policy(r)[k] for k in policy(r)},
              **a,"passed_all_g2j_thresholds":int(gate(a)),
              "no_actual_overdue_vintage":int(a["max_overdue_principal"]<1e-8)})
        except Exception as e:
            errors.append({"id":r["id"],"type":type(e).__name__,"message":str(e)})
        if (i+1)%39==0:print(f"G2k all 273 240-month policies: {i+1}/{len(selected)}",flush=True)
    save("G2K_ALL_273_ACTUAL_240_MONTH_POLICIES.csv",rows)
    save("G2K_ALL_273_ERRORS.csv",errors)
    gates={
      "production_ge90":lambda r:r["worst_production"]>=.9,
      "household_real_goods_ge025":lambda r:r["worst_real_consumption"]>=.25,
      "nominal_margin_nonnegative":lambda r:r["minimum_unit_margin"]>=-1e-8,
      "debt_peak_le24":lambda r:r["max_debt"]<=24.,
      "price_le25":lambda r:r["max_price"]<=2.5,
      "actual_principal_paid":lambda r:r["minimum_paid_principal"]>0.,
      "loan_vintage_exact":lambda r:r["max_loan_vintage_residual"]<1e-8,
      "zero_actual_loan_vintage_overdue":lambda r:r["max_overdue_principal"]<1e-8,
      "cash_goods_seller_conservation":lambda r:r["max_cash_residual"]<1e-8
        and r["max_goods_residual"]<1e-9 and r["max_seller_residual"]<1e-9,
    }
    tally={k:sum(fn(r) for r in rows) for k,fn in gates.items()}
    valid=[r for r in rows if r["passed_all_g2j_thresholds"]]
    valid.sort(key=lambda r:(-r["worst_production"],-r["worst_real_consumption"],
                             r["max_overdue_principal"],r["max_debt"]))
    near=sorted(rows,key=lambda r:(-sum(fn(r) for fn in gates.values()),
                                   -r["worst_production"],
                                   -r["worst_real_consumption"]))[:12]
    save("G2K_ALL273_NEAR_MISS_NOT_ADOPTED.csv",near)
    decision={
       "schema":"N6_G2K_ALL_273_LONG_HORIZON_TRUE_DATED_LOANS_V1",
       "original_104_sector_test3_certified":False,
       "original_joint_policy_grid":648,
       "initial_economic_feasible":273,
       "actual_240month_case_count":len(rows)*4,
       "actual_240month_months":len(rows)*4*240,
       "execution_errors":errors,
       "full_old_unchanged_gate_pass":len(valid),
       "additional_overdue_free_among_passing":sum(
          r["no_actual_overdue_vintage"] for r in valid),
       "actual_all_policy_gate_pass_counts":tally,
       "best_secondary_holdout_candidate_not_source_validated":valid[0] if valid else None,
       "near_miss_not_adopted":near[0] if near else None,
       "ledger_integrity_verified":len(rows)==273 and not errors
            and tally["loan_vintage_exact"]==273
            and tally["cash_goods_seller_conservation"]==273,
       "limits":[
          "This all-273 is secondary evaluation on already inspected holdout contexts",
          "No borrower/default/capital writeoff at bank; overdue is aging record not real country claim",
          "True original private 104-sector A/P and economic equations unavailable",
          "Production optimality cannot be inferred from rule-based procurement prefunding",
       ]
    }
    (OUT/"G2K_ALL_273_VERDICT.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(json.dumps(decision,indent=2),flush=True)
    if errors or len(rows)!=273:raise SystemExit(2)
if __name__=="__main__":main()
