"""G2g v2: correct selection error WITHOUT relaxing economic constraints.

Reads exact 512 prior actual ABM training labels from the permanent public
evidence branch. The first RF+NSGA-II run had 10 ACTUALLY viable policies but
its 24 surrogate-proposed finalists all exceeded the predeclared loan ceiling.
Do not discard those 10 genuine ABM observations. Check each with the same
strict economic gate on four NEW untouched seed/network/economic contexts.

This is source-independent synthetic engineering; original Test3 N6 is NO.
All negative controls and original search receipts remain immutable.
"""
from __future__ import annotations
import csv,gzip,json,os
from pathlib import Path
import numpy as np
from n6_g2g_joint_constrained_search import (
 NAMES,OBJECTIVES,evaluate,TRAIN_CONTEXTS,HOLDOUT_CONTEXTS,NAME,
)
OUT=Path(os.environ.get("N6_G2G_V2_OUTPUT","outputs/n6_g2g_v2"))
OUT.mkdir(parents=True,exist_ok=True)
ROOT=Path(os.environ.get("N6_G2G_ORIGINAL_OUTPUT",
  "evidence_checkout/results_public/N6_G2G_PUBLIC_JOINT_OPTIMIZATION/output"))
GATES={"minimum_worst_output":.75,"maximum_peak_loan":17.,"maximum_fee_ratio":.12}

def genuine_pass(r):
    return (r["worst_output"]>=GATES["minimum_worst_output"]
       and r["max_loan"]<=GATES["maximum_peak_loan"]
       and r["mean_fee_ratio"]<=GATES["maximum_fee_ratio"]
       and r["max_cash_residual"]<1e-8
       and r["max_material_residual"]<1e-9
       and r["max_seller_residual"]<1e-9)

def load(name):
    with gzip.open(ROOT/(name+".csv.gz"),"rt",newline="") as fh:
        return list(csv.DictReader(fh))

def write(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main():
    original=load("G2G_ABM_TRAINING_LABELS")
    first_finalists=load("G2G_SURROGATE_PARETO_CONFIRMED_TRAIN")
    assert len(original)==512 and len(first_finalists)==24
    sample=[]
    for i,r in enumerate(original):
        y={k:float(v) for k,v in r.items()
           if k in OBJECTIVES or k in
           ("max_cash_residual","max_material_residual","max_seller_residual")}
        if genuine_pass(y):
            sample.append((i,r,np.array([float(r[k]) for k in NAMES])))
    assert len(sample)==10, f"Observed genuine feasible count changed: {len(sample)}"
    rows=[];errors=[]
    for i,r,x in sample:
        try:
            verified_train=evaluate(x,TRAIN_CONTEXTS)
            assert all(abs(verified_train[k]-float(r[k]))<1e-8 for k in
                ("worst_output","max_loan","mean_fee_ratio",
                 "max_cash_residual","max_material_residual","max_seller_residual"))
            hold=evaluate(x,HOLDOUT_CONTEXTS)
            pass_hold=genuine_pass(hold)
            rows.append({
                "original_training_index":i,
                **{k:float(v) for k,v in zip(NAMES,x)},
                "original_training_worst_output":float(r["worst_output"]),
                "original_training_max_loan":float(r["max_loan"]),
                "original_training_mean_fee_ratio":float(r["mean_fee_ratio"]),
                **{("holdout_"+k):float(v) for k,v in hold.items()},
                "holdout_exact_economics_and_cash":int(pass_hold),
                "holdout_output90":int(hold["worst_output"]>=.9),
                "original_test3_source_certified":False,
            })
        except Exception as exc:
            errors.append({"original_training_index":i,
             "type":type(exc).__name__,"error":str(exc)})
    write("G2G_V2_10_GENUINELY_FEASIBLE_TRAINING_POLICIES_NEW_HOLDOUT.csv",rows)
    write("G2G_V2_EXECUTION_FAILURES.csv",errors)
    record={
        "schema":"N6_G2G_V2_TRUE_ABM_FEASIBLE_HOLDOUT_CORRECTION_V1",
        "scope":"PUBLIC synthetic 4-sector only; original Test3 source certification remains NO",
        "original_run_model":"RandomForestRegressor + constrained pymoo NSGA-II",
        "original_run_training_count":512,
        "original_run_original_selected_NS_GA_financing_failure":24,
        "original_true_ABM_economic_feasible_count":len(sample),
        "new_holdout_evaluated":len(rows),
        "genuine_new_holdout_feasible":sum(r["holdout_exact_economics_and_cash"] for r in rows),
        "genuine_new_holdout_output90":sum(r["holdout_output90"] for r in rows),
        "original_thresholds_unchanged":GATES,
        "original_selected_24_failures_preserved":True,
        "engineered_test_pass":len(rows)==10 and len(errors)==0,
        "best_holdout":max(rows,key=lambda x:x["holdout_worst_output"]) if rows else None,
        "all_policy_options_evaluated_together":list(NAMES),
        "limitations":[
          "Holdout is separated by seeds/economic conditions but uses synthetic 4-sector model",
          "The selected 10 policies used training outcomes; holdout is fresh, not a search signal",
          "Original source G3 full money/physical closure not verified",
          "No bank solvency, regulatory capital, default or real external institution estimated",
          "No deviation from historical H0/H1/Q1-Q4 gates"
        ],
    }
    (OUT/"G2G_V2_TRUE_ECONOMIC_HOLDOUT_VERDICT.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2),flush=True)
    if not record["engineered_test_pass"]:
        raise SystemExit(2)

if __name__=="__main__":main()
