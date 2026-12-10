"""G2j FULL SECOND-PASS: every one of 222 initially feasible joint
cash-waterfall policies × all 4 unchanged public heldout economic contexts
× 240 months. Does not use holdout to retrain or change acceptance gates.

Because first 24 G2j original holdout outcomes are already known, this is an
exploratory comprehensive SECOND PASS, not independent promotion. Any new
candidate found must later pass new untouched seeds and network stresses.
No original 104-sector private Test3 code or data is used.
"""
from __future__ import annotations
import csv,gzip,json,os
from pathlib import Path
from n6_g2j_joint_cashflow_waterfall_factorial import (
 run_one,agg,economic_gate,HOLDOUT_CONTEXTS,SWITCHES)
ROOT=Path(os.environ.get("G2J_ORIGINAL_EVIDENCE",
  "evidence_checkout/results_public/N6_G2J_PUBLIC_JOINT_WATERFALL/output"))
OUT=Path(os.environ.get("G2J_SECOND_PASS","outputs/n6_g2j_all222"))
OUT.mkdir(parents=True,exist_ok=True)
def load():
    with gzip.open(ROOT/"G2J_ALL_2592_JOINT_TRAIN_POLICY_RECORDS.csv.gz","rt",newline="") as h:
        return list(csv.DictReader(h))
def policy(r):
    return {"pricing":r["pricing"],"credit_limit":float(r["credit_limit"]),
        "reserve_ratio":float(r["reserve_ratio"]),
        "surplus_repay_fraction":float(r["surplus_repay_fraction"]),
        "repay":True,"bank_rail":True,
        **{k:r[k]=="True" for k in SWITCHES}}
def write(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def main():
    prior=load()
    initially=[r for r in prior if int(r["pass_training"])]
    assert len(prior)==2592 and len(initially)==222
    tested=[];errors=[]
    for i,r in enumerate(initially):
        p=policy(r)
        try:
            results=[run_one(p,c,months=240) for c in HOLDOUT_CONTEXTS]
            a=agg(results)
            tested.append({"id":r["id"],**p,**a,
                "longrun_full_gate":int(economic_gate(a,strict_maturity=True))})
        except Exception as exc:
            errors.append({"id":r["id"],"type":type(exc).__name__,
                            "message":str(exc)})
        if (i+1)%37==0:
            print(f"G2j all 222 long-run policies: {i+1}/{len(initially)}",flush=True)
    write("G2J_ALL_222_INITIAL_PASS_240_MONTH_RESULTS.csv",tested)
    write("G2J_ALL_222_EXECUTION_FAILURES.csv",errors)
    gates={
      "production_at_least90":lambda r:r["worst_production"]>=.9,
      "real_household_goods_at_least025":lambda r:r["worst_real_consumption"]>=.25,
      "unit_margin_nonnegative":lambda r:r["minimum_unit_margin"]>=-1e-8,
      "debt_peak_under24":lambda r:r["max_debt"]<=24.,
      "nominal_price_under25":lambda r:r["max_price"]<=2.5,
      "principal_paid_in_every_context":lambda r:r["minimum_paid_principal"]>0.,
      "cash_and_physical_conservation":lambda r:r["max_cash_residual"]<1e-8
           and r["max_goods_residual"]<1e-9 and r["max_seller_residual"]<1e-9,
    }
    counting={name:sum(int(fn(r)) for r in tested) for name,fn in gates.items()}
    passed=[r for r in tested if r["longrun_full_gate"]]
    passed.sort(key=lambda r:(-r["worst_production"],
         -r["worst_real_consumption"],r["max_debt"],-r["minimum_unit_margin"]))
    near=sorted(tested,key=lambda r:(-sum(int(fn(r)) for fn in gates.values()),
         -r["worst_production"],-r["worst_real_consumption"],r["max_debt"]))[:12]
    write("G2J_NEAR_MISS_TOP12_NOT_ADOPTED.csv",near)
    verdict={
      "schema":"N6_G2J_PUBLIC_ALL_222_TRUE_LONGRUN_COMPLETENESS_V1",
      "original_test3_source_certified":False,
      "original_factorial_all_policies":2592,
      "training_feasible":222,
      "actual_240_month_cases":len(tested)*4,
      "actual_240_month_transitions":len(tested)*4*240,
      "execution_failures":errors,
      "passed_strict_all_contexts_240month":len(passed),
      "per_gate_240month_pass_counts":counting,
      "best_candidate_secondary_holdout_only":passed[0] if passed else None,
      "near_miss_only":near[0] if near else None,
      "all_contexts_ledger_exact":len(tested)==222 and not errors
            and counting["cash_and_physical_conservation"]==222,
      "scientific_limitations":[
         "No private 104-sector actual A/P or original Test3 economics",
         "Second-pass uses previously inspected holdout conditions and is not new blinded confirmation",
         "No lender default or regulatory capital requirement in the public engine",
         "Original historical N1-N6/Q1-Q4 acceptance criteria not modified",
      ]
    }
    (OUT/"G2J_ALL222_LONGRUN_VERDICT.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(json.dumps(verdict,indent=2),flush=True)
    if errors or len(tested)!=222:raise SystemExit(2)
if __name__=="__main__":main()
