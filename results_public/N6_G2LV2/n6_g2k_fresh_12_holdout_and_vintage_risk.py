"""G2k new holdout for exactly 12 secondary old-gate-passing policies.

First G2k top24 failed; full second pass of all 273 recovered twelve
G2j-era feasible designs. Those original four stress contexts have already
been inspected. Therefore freeze all 12 policies and use four NEW seeded
contexts for a 240-month genuine independent confirmation test.

Two SEPARATE decisions: old G2j production/household/price/credit/exact
principal and money/physical gate, versus NEW 24-month dated-loan overdue
risk gate. Even if old G2j passes, any overdue claim blocks a claim that
bank debt is being sustainably cleared. Original 104-sector Test3 still NO.
"""
from __future__ import annotations
import csv,json,os
from pathlib import Path
from n6_g2k_all273_longrun_exhaustive import policy
from n6_g2k_exante_procurement_vintage_factorial import (
 run_one,aggregate,gate)
ROOT=Path(os.getenv("G2K_ORIGINAL_SECOND_PASS",
 "evidence_checkout/results_public/N6_G2K_PUBLIC_EXANTE_PROCUREMENT/all273_longrun"))
OUT=Path(os.getenv("G2K_FRESH_OUT","outputs/n6_g2k_fresh"))
OUT.mkdir(parents=True,exist_ok=True)
CONTEXTS=(
  ("isolated",14291,.65,.51,.20,True),
  ("star",14303,.65,.51,.65,True),
  ("complete",14327,.48,.51,.20,False),
  ("isolated",14341,.48,.37,.35,False),
)
with (ROOT/"G2K_ALL_273_ACTUAL_240_MONTH_POLICIES.csv").open(newline="") as h:
    original=list(csv.DictReader(h))
selected=[r for r in original if int(r["passed_all_g2j_thresholds"])==1]
assert len(original)==273 and len(selected)==12
def save(name,data):
    if not data:return
    with (OUT/name).open("w",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(data[0]))
        writer.writeheader();writer.writerows(data)
def main():
    tests=[];policy_results=[];errors=[]
    for r in selected:
        ys=[]
        for i,c in enumerate(CONTEXTS):
            try:
                z=run_one(policy(r),c,240)
                ys.append(z)
                tests.append({"id":r["id"],"context":i,"network":c[0],
                  "seed":c[1],"io":c[2],"wage":c[3],"opening_cash":c[4],
                  **{k:v for k,v in z.items() if k!="trace"}})
            except Exception as e:
                errors.append({"id":r["id"],"context":i,
                               "type":type(e).__name__,"message":str(e)})
        if len(ys)==4:
            x=aggregate(ys)
            policy_results.append({"id":r["id"],**{k:policy(r)[k] for k in policy(r)},
                **x,
                "old_G2j_unchanged_gate":int(gate(x)),
                "no_overdue_dated_principal":int(x["max_overdue_principal"]<=1e-8),
                "old_gate_AND_overdue_free":int(gate(x)
                    and x["max_overdue_principal"]<=1e-8)})
    save("G2K_FRESH_ALL_48_POLICY_CONTEXT_CASES.csv",tests)
    save("G2K_FRESH_ALL_12_POLICY_OUTCOMES.csv",policy_results)
    save("G2K_FRESH_ERRORS.csv",errors)
    old=[r for r in policy_results if r["old_G2j_unchanged_gate"]]
    full=[r for r in policy_results if r["old_gate_AND_overdue_free"]]
    old.sort(key=lambda r:(-r["worst_production"],
        -r["worst_real_consumption"],r["max_overdue_principal"]))
    verdict={
      "schema":"N6_G2K_FRESH_12_POLICY_INDEPENDENT_240_MONTH_TEST_V1",
      "original_104_sector_scientific_certification":False,
      "frozen_second_pass_candidates":12,
      "new_contexts":4,
      "new_true_240_month_cases":len(tests),
      "new_240month_simulated_steps":len(tests)*240,
      "engine_errors":errors,
      "independent_pass_unchanged_old_G2j_gate":len(old),
      "independent_pass_additional_no_overdue_principal_gate":len(full),
      "best_old_gate_candidate_only_not_bank_certified":old[0] if old else None,
      "fully_paid_by_original_vintage_policy":full[0] if full else None,
      "engineering_gate":len(tests)==48 and len(policy_results)==12 and not errors
          and all(t["max_loan_vintage_residual"]<1e-8
             and t["max_cash_residual"]<1e-8
             and t["max_goods_residual"]<1e-9 for t in tests),
      "interpretation":"New stress seeds were never used to select the 12 policies. A policy may support production while leaving overdue 24-month loan vintages.",
      "bank_risk_limitations":"No capital regulation, bad debt write-down, creditor liquidity, or interbank contagion exists in this public source-independent economy.",
    }
    (OUT/"G2K_FRESH_INDEPENDENT_VERDICT.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(json.dumps(verdict,indent=2),flush=True)
    if not verdict["engineering_gate"]:raise SystemExit(2)
if __name__=="__main__":main()
