"""Post-run reader of preserved PUBLIC G2f monthly and 1944 case artifacts.

Does NOT execute ABM or read private original Test3 data. Uses exact
gzip-compressed artifacts in a specifically pinned permanent evidence branch.
Records pre-period Leontief input bottleneck, unpaid wage *claim before
financing*, supplier route loss, invoice cash denial and credit headroom.
The diagnostics are associations within a controlled synthetic design:
avoid declaring a single uniquely identified model-internal cause from
aggregates when multiple cash/material mechanisms feed back jointly.
"""
from __future__ import annotations
import csv,gzip,json,os
from pathlib import Path
import numpy as np

root=Path(os.environ.get("N6_G2F_EVIDENCE_ROOT",
  "evidence_checkout/results_public/N6_G2F_20261209_ORTHOGONAL/output"))
out=Path(os.environ.get("N6_G2F_FORENSICS_OUT",
  "evidence_checkout/results_public/N6_G2F_20261209_ORTHOGONAL/forensics"))
out.mkdir(parents=True,exist_ok=True)

def read_file(name):
    path=root/(name+".gz")
    with gzip.open(path,"rt",newline="") as fh:
        return list(csv.DictReader(fh))

cases=read_file("G2F_ORTHOGONAL_ALL_1944_CASES.csv")
pairs=read_file("G2F_MATCHED_486_HYBRID_EFFECTS.csv")
worse=[r for r in pairs if float(r["difference"]) < -1e-8]
assert len(pairs)==486 and len(worse)==12
periods=read_file("G2F_MONTHLY_BINDING_CAUSES_93312_ROWS.csv")
full=[r for r in cases if r["design"]=="full"]
failed=[r for r in full if int(r["collapsed10"])==1]
assert len(cases)==1944 and len(periods)==93312 and len(full)==486 and len(failed)==54
by_case={}
for t in periods:
    by_case.setdefault(t["case"],[]).append(t)
assert all(len(v)==48 for v in by_case.values()) and len(by_case)==1944

# First month production drops under 90%, which can precede definitive
# collapse; we use observations sampled at that first failure.
failure_receipts=[]
for r in failed:
    series=by_case[r["case"]]
    crossed=next(t for t in series if float(t["production"])<.9)
    start=series[0]
    failure_receipts.append({
        "case":r["case"],"network":r["network"],
        "io_load":float(r["io_load"]),"wage_cost":float(r["wage_cost"]),
        "initial_firm_cash":float(r["initial_firm_cash"]),
        "payment_outage":int(r["payment_outage"]),
        "first_loss_month":int(crossed["month"]),
        "first_loss_production":float(crossed["production"]),
        "first_loss_material_cap":float(crossed["min_buyer_material_cap"]),
        "first_loss_before_wage_claim":float(crossed["before_month_unfunded_wage_claim"]),
        "first_loss_route_denied":float(crossed["route_denied_units"]),
        "first_loss_supplier_cash_denied":float(crossed["cash_denied_supplier_units"]),
        "first_loss_credit_headroom":float(crossed["unused_credit_headroom"]),
        "first_loss_credit_outstanding":float(crossed["credit_outstanding"]),
        "first_loss_actual_payroll":float(crossed["wages_paid"]),
        "first_loss_actual_final_sales":float(crossed["final_sales_paid"]),
        "initial_material_cap":float(start["min_buyer_material_cap"]),
        "output_last12":float(r["output_last12"]),
    })
def describe(values):
    v=np.array(values,float)
    return {"min":float(v.min()),"mean":float(v.mean()),
      "median":float(np.median(v)),"max":float(v.max())}
f=failed
interactions={}
for i in (.35,.48,.65):
    for w in (.30,.37,.51):
        cell=[r for r in full if float(r["io_load"])==i and float(r["wage_cost"])==w]
        assert len(cell)==54
        interactions[f"IO_{i:.2f}_WAGE_{w:.2f}"]={
            "cases":len(cell),
            "collapsed10":sum(int(x["collapsed10"]) for x in cell),
            "viable90":sum(int(x["viable90"]) for x in cell),
            "mean_last12_output":float(np.mean([float(x["output_last12"]) for x in cell]))
        }
cash_interactions={}
for w in (.30,.37,.51):
    for c in (.20,.35,.65):
        cell=[r for r in full if float(r["wage_cost"])==w and float(r["initial_firm_cash"])==c]
        assert len(cell)==54
        cash_interactions[f"WAGE_{w:.2f}_CASH_{c:.2f}"]={
            "cases":len(cell),
            "collapsed10":sum(int(x["collapsed10"]) for x in cell),
            "viable90":sum(int(x["viable90"]) for x in cell),
            "mean_last12_output":float(np.mean([float(x["output_last12"]) for x in cell]))
        }
evidence={
    "schema":"N6_G2F_PUBLIC_FULL_HYBRID_FIRST_BINDING_CAUSE_FORENSICS_V1",
    "scope":"1944 public-only synthetic trajectories, 93312 monthly receipts; no private source",
    "full_hybrid_cases":len(full),"full_hybrid_collapses":len(failed),
    "matched_pairs_worse_count":len(worse),
    "worse_pairs_by_io_load":{str(v):sum(float(r["io_load"])==v for r in worse) for v in (.35,.48,.65)},
    "worse_pairs_by_wage":{str(v):sum(float(r["wage_cost"])==v for r in worse) for v in (.30,.37,.51)},
    "worse_pairs_by_cash":{str(v):sum(float(r["initial_firm_cash"])==v for r in worse) for v in (.20,.35,.65)},
    "most_negative_paired_difference":float(min(float(r["difference"]) for r in worse)),
    "failed_case_io_values":sorted(set(float(r["io_load"]) for r in failed)),
    "failed_case_wage_values":sorted(set(float(r["wage_cost"]) for r in failed)),
    "failed_case_cash_values":sorted(set(float(r["initial_firm_cash"]) for r in failed)),
    "first_loss_month":describe([r["first_loss_month"] for r in failure_receipts]),
    "first_loss_material_cap":describe([r["first_loss_material_cap"] for r in failure_receipts]),
    "first_loss_pre_financing_wage_shortfall":describe([r["first_loss_before_wage_claim"] for r in failure_receipts]),
    "first_loss_route_denied":describe([r["first_loss_route_denied"] for r in failure_receipts]),
    "first_loss_supplier_cash_denied":describe([r["first_loss_supplier_cash_denied"] for r in failure_receipts]),
    "first_loss_credit_headroom":describe([r["first_loss_credit_headroom"] for r in failure_receipts]),
    "first_loss_credit_outstanding":describe([r["first_loss_credit_outstanding"] for r in failure_receipts]),
    "source_level_io_wage_interaction":interactions,
    "wage_cash_interaction":cash_interactions,
    "source_test3_certified":False,
    "limits":"An outcome collapse can involve joint monetary and material feedback, and first diagnostic binding alone is not causal identification. Supplier refusal and unpaid source income equations differ from authentic source Test3."
}
with (out/"G2F_FIRST_54_COLLAPSE_MONTHS.csv").open("w",newline="") as fh:
    wr=csv.DictWriter(fh,fieldnames=list(failure_receipts[0]))
    wr.writeheader();wr.writerows(failure_receipts)
with (out/"G2F_MATCHED_HYBRID_WORSE_12.csv").open("w",newline="") as fh:
    wr=csv.DictWriter(fh,fieldnames=list(worse[0]))
    wr.writeheader();wr.writerows(worse)
(out/"G2F_FIRST_CAUSE_FORENSICS.json").write_text(json.dumps(evidence,indent=2)+"\n")
print(json.dumps(evidence,indent=2))
