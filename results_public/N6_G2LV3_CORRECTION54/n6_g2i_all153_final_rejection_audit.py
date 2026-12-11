"""Exact gate decomposition for all 153 G2i 240-month negative outcomes.

Reads permanent original public evidence, not synthetic source simulation
again, and does not reinterpret fail cases or adjust any prior cutoff.
"""
import csv,json,os,collections,statistics
from pathlib import Path
ROOT=Path(os.getenv("N6_G2I_SOURCE",
   "evidence_checkout/results_public/N6_G2I_JOINT_PRICE_WAGE_REAL_DEMAND_FINANCE/all153_longrun"))
OUT=ROOT/"forensics"
OUT.mkdir(parents=True,exist_ok=True)
with (ROOT/"G2I_ALL_153_TRAIN_FEASIBLE_240_MONTH_VERDICTS.csv").open(newline="") as h:
    rows=list(csv.DictReader(h))
assert len(rows)==153
get=lambda r,k:float(r[k])
checks={
 "production>=90pct":lambda r:get(r,"worst_production")>=.9,
 "real_consumption>=0.25":lambda r:get(r,"worst_real_consumption")>=.25,
 "nonnegative_nominal_unit_margin":lambda r:get(r,"minimum_unit_margin")>=-1e-8,
 "peak_debt<=24":lambda r:get(r,"max_debt")<=24.,
 "max_unit_price<=2.5":lambda r:get(r,"max_price")<=2.5,
 "paid_real_principal":lambda r:get(r,"total_principal_paid")>0,
 "money_and_goods_exact":lambda r:get(r,"max_cash_residual")<1e-8 and
  get(r,"max_goods_residual")<1e-9 and get(r,"max_seller_residual")<1e-9,
}
passes={k:sum(f(r) for r in rows) for k,f in checks.items()}
fails={k:len(rows)-v for k,v in passes.items()}
by_repay={str(v):{"n":len(a),"output_pass":sum(checks["production>=90pct"](r) for r in a),
    "real_consumption_pass":sum(checks["real_consumption>=0.25"](r) for r in a),
    "repaid_principal":sum(checks["paid_real_principal"](r) for r in a),
    "all_gates":sum(all(f(r) for f in checks.values()) for r in a)}
    for v in sorted(set(r["repay"] for r in rows))
    for a in [[r for r in rows if r["repay"]==v]]}
ranked=sorted(rows,key=lambda r:(
    -sum(int(f(r)) for f in checks.values()),
    -get(r,"worst_production"),
    -get(r,"worst_real_consumption"),
    get(r,"max_debt")))
top=[]
for r in ranked[:12]:
    top.append({
      **{k:r[k] for k in ("id","pricing","credit_limit","invoice_credit",
           "repay","wage_index","instant","bank_rail","wallet","fiscal")},
      "worst_production":r["worst_production"],
      "worst_real_consumption":r["worst_real_consumption"],
      "minimum_unit_margin":r["minimum_unit_margin"],
      "max_debt":r["max_debt"],
      "total_principal_paid":r["total_principal_paid"],
      "gates_met":sum(int(f(r)) for f in checks.values()),
      "unmet_gates":",".join(k for k,f in checks.items() if not f(r)),
    })
with (OUT/"G2I_ALL153_BEST_NEAR_MISSES_NOT_PROMOTED.csv").open("w",newline="") as h:
    w=csv.DictWriter(h,fieldnames=list(top[0]))
    w.writeheader();w.writerows(top)
report={
 "schema":"N6_G2I_153_ALL_LONGRUN_REJECTION_REASONS_V1",
 "original_private_test3_certified":False,
 "all_153_original_longrun_policies_tested":True,
 "evaluated_153":len(rows),
 "joint_policies_fully_viable":sum(all(f(r) for f in checks.values()) for r in rows),
 "individual_gates_pass_counts":passes,
 "individual_gates_failed_counts":fails,
 "repayment_switch_outcomes":by_repay,
 "best_near_miss_not_adopted":top[0],
 "interpretation":"All 153 were genuinely simulated for 240 months in each of 4 synthetic heldout contexts. Near misses are diagnostics, not model-valid winners. No original Test3 104-sector certification.",
}
(OUT/"G2I_ALL153_FAILURE_GATE_AUDIT.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
