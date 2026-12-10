"""G2i public forensic study of immutable 1152-policy experiment receipts.

Tests why 24 training-ranked finalists fail prespecified 240-month gate.
Do not modify thresholds, create unsupported source-original claims, or
select on this forensic test as if it were independent holdout training.
"""
from pathlib import Path
from collections import Counter
import csv,gzip,json,os,statistics
ROOT=Path(os.getenv("N6_G2I_EVIDENCE","evidence_checkout/results_public/N6_G2I_JOINT_PRICE_WAGE_REAL_DEMAND_FINANCE/output"))
OUT=Path(os.getenv("N6_G2I_FORENSICS","evidence_checkout/results_public/N6_G2I_JOINT_PRICE_WAGE_REAL_DEMAND_FINANCE/forensics"))
OUT.mkdir(parents=True,exist_ok=True)
def load(n):
    with gzip.open(ROOT/(n+".csv.gz"),"rt",newline="") as f:return list(csv.DictReader(f))
training=load("G2I_ALL_1152_JOINT_POLICIES")
hold=load("G2I_HOLDOUT_240_MONTHS_EVERY_POLICY_CONTEXT")
ranking=load("G2I_HOLDOUT_JOINT_POLICY_RANKING")
assert len(training)==1152 and len(hold)==96 and len(ranking)==24
def f(x,k):return float(x[k])
gates={
 "output":lambda r:f(r,"worst_production")>=.9,
 "real_consumption":lambda r:f(r,"worst_real_consumption")>=.25,
 "unit_margin":lambda r:f(r,"minimum_unit_margin")>=-1e-8,
 "debt":lambda r:f(r,"max_debt")<=24.,
 "price":lambda r:f(r,"max_price")<=2.5,
 "principal_paid":lambda r:f(r,"total_principal_paid")>0,
 "ledger":lambda r:f(r,"max_cash_residual")<1e-8 and f(r,"max_goods_residual")<1e-9 and f(r,"max_seller_residual")<1e-9,
}
missing={name:sum(not test(row) for row in ranking) for name,test in gates.items()}
groups={}
for name in ("pricing","credit_limit","invoice_credit","repay","wage_index","instant","bank_rail","wallet","fiscal"):
    dist={}
    for value in sorted(set(str(r[name]) for r in training)):
        subset=[r for r in training if str(r[name])==value]
        dist[value]={"count":len(subset),"training_viable":sum(int(r["train_feasible"]) for r in subset)}
    groups[name]=dist
def pair(r):
    return {k:r[k] for k in ("id","rank","worst_production","worst_real_consumption",
             "minimum_unit_margin","max_debt","max_final_debt","max_price",
             "total_supplier_cash_denied","total_principal_paid","holdout_full_feasible")}
rows=sorted(ranking,key=lambda x:(-f(x,"worst_production"),-f(x,"worst_real_consumption"),f(x,"max_debt")))
with (OUT/"G2I_BEST_HOLDOUT_BY_OUTPUT_WITH_FAILURE_REASONS.csv").open("w",newline="") as h:
    p=[dict(pair(r),**{("pass_"+k):int(test(r)) for k,test in gates.items()}) for r in rows]
    w=csv.DictWriter(h,fieldnames=list(p[0]));w.writeheader();w.writerows(p)
report={
 "schema":"N6_G2I_PUBLIC_ALL_1152_JOINT_POLICIES_POSTRUN_FAILURE_FORENSICS_V1",
 "original_test3_scientifically_certified":False,
 "policies_in_original_grid":len(training),
 "training_feasible":sum(int(x["train_feasible"]) for x in training),
 "original_holdout_policies":len(ranking),
 "original_holdout_conditions":len(hold),
 "original_long_run_winners":sum(int(x["holdout_full_feasible"]) for x in ranking),
 "failed_holdout_policy_counts_by_independent_gate":missing,
 "training_feasibility_by_policy_feature":groups,
 "best_holdout_output_only_not_promoted":pair(rows[0]),
 "most_real_consumption_holdout_not_promoted":pair(max(ranking,key=lambda r:f(r,"worst_real_consumption"))),
 "least_debt_holdout_not_promoted":pair(min(ranking,key=lambda r:f(r,"max_debt"))),
 "scientific_limitations":[
   "Only original four-sector synthetic public study; no private 104-sector source model",
   "Holdout was used for falsification only, not to set new acceptance criteria",
   "There is no approved winning G2i policy under all original constraints",
   "After looking at this original holdout, a new independently reserved validation block is required for any new finalist",
 ],
}
(OUT/"G2I_FAILURE_CAUSE_VERDICT.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
