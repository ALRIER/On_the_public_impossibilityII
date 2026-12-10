"""G2i complete validation sweep of ALL initially feasible public policies.

The original 1152-policy factorial was fully trained and independently
archived. Do not rerun merely the earlier top 24: validate ALL 153 exact
training-gate policies for 240 months in four original holdout contexts.

Since those four contexts have been inspected, treat the comprehensive sweep
as SECONDARY SELECTION evidence, not fresh independent validation. If ANY
survive the strict original unchanged gates, prospectively confirm at most
five already-ranked survivors under FOUR new blinded seed/economic contexts.
No original Test3 source or confidential economic A/P is accessed.
"""
from __future__ import annotations
import csv,gzip,json,os
from pathlib import Path
from n6_g2i_joint_price_household_finance_factorial import (
 scenario,aggregate,feasible,policy_id,TRAIN_CONTEXTS,HOLDOUT_CONTEXTS,
 POLICY_BITS,MAX_PORTFOLIO_DEBT)
ROOT=Path(os.getenv("N6_G2I_FIRST_EVIDENCE",
 "evidence_checkout/results_public/N6_G2I_JOINT_PRICE_WAGE_REAL_DEMAND_FINANCE/output"))
OUT=Path(os.getenv("N6_G2I_SECOND_PASS","outputs/n6_g2i_all153"))
OUT.mkdir(parents=True,exist_ok=True)
NEW_CONTEXTS=(
 ("isolated",7927,.65,.51,.35,True),
 ("star",8129,.65,.51,.65,False),
 ("complete",9239,.48,.51,.20,True),
 ("isolated",9343,.48,.37,.20,False),
)
def load(name):
    with gzip.open(ROOT/(name+".csv.gz"),"rt",newline="") as f:
        return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def params(r):
    return {"pricing":r["pricing"],"credit_limit":float(r["credit_limit"]),
     **{k:r[k]=="True" for k in POLICY_BITS}}

def perform(p,contexts,months=240):
    rr=[]
    for c in contexts:
        x=scenario(p,c,months=months)
        rr.append({k:v for k,v in x.items() if k!="trace"})
    return aggregate(rr),rr

def main():
    original=load("G2I_ALL_1152_JOINT_POLICIES")
    policies=[r for r in original if int(r["train_feasible"])]
    assert len(original)==1152 and len(policies)==153
    all_results=[];errors=[]
    for i,r in enumerate(policies):
        try:
            p=params(r)
            a,_=perform(p,HOLDOUT_CONTEXTS)
            all_results.append({"id":r["id"],**p,**a,
              "original_240_month_feasible":int(feasible(a,extended=True))})
        except Exception as e:
            errors.append({"id":r["id"],"type":type(e).__name__,"error":str(e)})
        if (i+1)%25==0:
            print(f"All-feasible longrun validation {i+1}/{len(policies)}",flush=True)
    write("G2I_ALL_153_TRAIN_FEASIBLE_240_MONTH_VERDICTS.csv",all_results)
    write("G2I_ALL_153_EXECUTION_ERRORS.csv",errors)
    survivors=[r for r in all_results if r["original_240_month_feasible"]]
    survivors.sort(key=lambda r:(-r["worst_production"],
      -r["worst_real_consumption"],-r["minimum_unit_margin"],
      r["max_debt"],r["max_price"]))
    confirmation=[];confirm_errors=[]
    for r in survivors[:5]:
        try:
            p=params(r)
            a,_=perform(p,NEW_CONTEXTS)
            confirmation.append({"id":r["id"],**p,**a,
             "fresh_four_contexts_240_month_pass":int(feasible(a,extended=True))})
        except Exception as exc:
            confirm_errors.append({"id":r["id"],"type":type(exc).__name__,"error":str(exc)})
    write("G2I_FRESH_FOUR_CONTEXT_CONFIRMATION.csv",confirmation)
    write("G2I_FRESH_CONFIRMATION_ERRORS.csv",confirm_errors)
    approved=[r for r in confirmation if r["fresh_four_contexts_240_month_pass"]]
    approved.sort(key=lambda r:(-r["worst_production"],
      -r["worst_real_consumption"],-r["minimum_unit_margin"],
      r["max_debt"]))
    report={
       "schema":"N6_G2I_ALL_153_240_MONTH_POLICY_AND_NEW_HOLDOUT_V1",
       "first_original_grid":1152,
       "original_training_feasible":153,
       "second_pass_240_month_cases":len(all_results)*len(HOLDOUT_CONTEXTS),
       "second_pass_240_month_transitions":len(all_results)*len(HOLDOUT_CONTEXTS)*240,
       "second_pass_execution_errors":errors,
       "all_153_longrun_economic_pass":len(survivors),
       "new_untouched_confirmation_policies":len(confirmation),
       "new_confirmation_conditions":len(NEW_CONTEXTS),
       "new_240_month_confirmation_transitions":len(confirmation)*len(NEW_CONTEXTS)*240,
       "new_confirmation_execution_errors":confirm_errors,
       "independent_confirmed_policies":len(approved),
       "preferred_policy":approved[0] if approved else None,
       "best_previously_inspected_context_policy_not_independent":survivors[0] if survivors else None,
       "source_original_test3_certified":False,
       "interpretation":"Full all-153 source-independent synthetic validation; keep original scientific N6 NO; fresh four-context confirmation only for preregistered previously-inspected survivors.",
       "gates_unmodified":{"production":.9,"real_consumption":.25,
          "nominal_margin":0.,"max_debt":24.,
          "max_price":2.5,"repayment_required":True}
    }
    (OUT/"G2I_ALL_153_VERDICT.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if errors or confirm_errors or len(all_results)!=153:raise SystemExit(2)

if __name__=="__main__":main()
