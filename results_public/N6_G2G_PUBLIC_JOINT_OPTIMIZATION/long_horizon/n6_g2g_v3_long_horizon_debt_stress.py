"""G2g v3 predeclared longitudinal falsification of ten genuinely feasible
PUBLIC-SYNTHETIC policies found in actual G2g ABM labels.

No training, threshold changes or ranking using this stage. Simulate all ten
selected pre-long-horizon policies × all four immutable heldout conditions
for 240 months. Report 36, 120, 240 month output, debt and supplier refusals.

An engine can meet 36-month output gates using capped credit but remain
unsustainable if loan principal doesn't repay. Do not claim sustainability
without this negative-control check. Private Test3 source never loaded.
"""
from __future__ import annotations
import csv,json,os
from pathlib import Path
import numpy as np
from n6_g2g_joint_constrained_search import NAMES,HOLDOUT_CONTEXTS,FinancedHybrid,decode
ROOT=Path(os.environ.get("N6_G2G_V2_SOURCE",
  "evidence_checkout/results_public/N6_G2G_PUBLIC_JOINT_OPTIMIZATION/true_feasible_holdout"))
OUT=Path(os.environ.get("N6_G2G_V3_OUTPUT","outputs/n6_g2g_v3"))
OUT.mkdir(parents=True,exist_ok=True)
MONTHS=240
with (ROOT/"G2G_V2_10_GENUINELY_FEASIBLE_TRAINING_POLICIES_NEW_HOLDOUT.csv").open(newline="") as h:
    original=list(csv.DictReader(h))
assert len(original)==10

def replicate(x,ctx):
    graph,seed,load,wage,initial_cash,outage=ctx
    model=FinancedHybrid(graph,decode(x))
    rng=np.random.default_rng(seed)
    sector_coeff=rng.uniform(.75,1.25,4)
    model.A*=sector_coeff[:,None]
    model.A*=load/max(float(np.max(model.A.sum(axis=1))),1e-12)
    model.stock=model.A*1.5
    model.wage_per_unit=wage
    model.firms[:]=initial_cash
    model.household=initial_cash*2.3
    model.bank=-float(model.firms.sum()+model.household)
    model.money0=0.
    frozen=model.P.copy()
    time=[]
    for month in range(MONTHS):
        model.P=frozen.copy()
        if outage and 12<=month<18:
            model.P[:,::2]=np.eye(4)[:,::2]
        row=model.step()
        time.append({
          "month":month+1,"production":row["production"],
          "loan_outstanding":row["loan_outstanding"],
          "loan_invoice":row["invoice_credit_outstanding"],
          "denied_cash":row["denied_due_cash"],
          "denied_route":row["denied_due_route"],
          "wages_paid":row["wages_paid"],
          "final_sales_paid":row["final_sales_paid"],
          "cash_residual":row["cash_residual"],
          "material_residual":row["material_residual"],
          "seller_residual":row["seller_capacity_residual"],
        })
    summary={}
    for horizon in (36,120,240):
        t=time[:horizon]
        summary[f"month{horizon}_last12_output"]=float(np.mean([p["production"] for p in t[-12:]]))
        summary[f"month{horizon}_loan_outstanding"]=float(t[-1]["loan_outstanding"])
        summary[f"month{horizon}_cash_denial_cumulative"]=float(sum(p["denied_cash"] for p in t))
    summary.update({
      "first_month_below90":next((p["month"] for p in time if p["production"]<.9),0),
      "months_below90":sum(p["production"]<.9 for p in time),
      "max_loan_outstanding":float(max(p["loan_outstanding"] for p in time)),
      "total_paid_repayments":float(model.total_repayments),
      "total_interest_paid":float(model.total_interest_paid),
      "month240_paid_final_sales":float(sum(p["final_sales_paid"] for p in time)),
      "max_cash_residual":float(max(p["cash_residual"] for p in time)),
      "max_material_residual":float(max(p["material_residual"] for p in time)),
      "max_seller_residual":float(max(p["seller_residual"] for p in time)),
    })
    return summary,time

def write(name,rows):
    if not rows:return
    with (OUT/name).open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main():
    results=[];monthly=[];errors=[]
    for index,row in enumerate(original):
        x=np.array([float(row[n]) for n in NAMES])
        for j,ctx in enumerate(HOLDOUT_CONTEXTS):
            try:
                summary,t=replicate(x,ctx)
                item={"training_index":int(row["original_training_index"]),
                    "heldout_context":j,
                    "network":ctx[0],"seed":ctx[1],"io_load":ctx[2],
                    "wage_cost":ctx[3],"initial_cash":ctx[4],
                    "payment_outage":int(ctx[5]),**summary}
                results.append(item)
                for r in t:monthly.append({"training_index":item["training_index"],
                     "context":j,**r})
            except Exception as exc:
                errors.append({"training_index":row["original_training_index"],
                   "context":j,"type":type(exc).__name__,"error":str(exc)})
    by_policy={}
    for row in original:
        index=int(row["original_training_index"])
        rs=[v for v in results if v["training_index"]==index]
        by_policy[str(index)]={
            "contexts":len(rs),
            "all_month36_at_least90":all(t["month36_last12_output"]>=.9 for t in rs),
            "all_month120_at_least90":all(t["month120_last12_output"]>=.9 for t in rs),
            "all_month240_at_least90":all(t["month240_last12_output"]>=.9 for t in rs),
            "worst_month240_output":min([t["month240_last12_output"] for t in rs],default=None),
            "max_debt_across_240m":max([t["max_loan_outstanding"] for t in rs],default=None),
            "max_final_debt":max([t["month240_loan_outstanding"] for t in rs],default=None),
            "max_cumulative_cash_denial":max([t["month240_cash_denial_cumulative"] for t in rs],default=None),
        }
    report={
      "schema":"N6_G2G_V3_PUBLIC_LONG_HORIZON_SUSTAINABILITY_FALSIFICATION_V1",
      "synthetic_source":True,"original_test3_source_N6_certified":False,
      "policies_prior_selected":len(original),
      "heldout_economic_contexts":len(HOLDOUT_CONTEXTS),
      "240_month_cases":len(results),
      "240_month_receipts":len(monthly),
      "errors":errors,
      "strict_ledger_engineering_pass":len(results)==40 and len(monthly)==9600
          and not errors and all(r["max_cash_residual"]<1e-8
             and r["max_material_residual"]<1e-9
             and r["max_seller_residual"]<1e-9 for r in results),
      "cases_production_at_least90_at_month36":sum(r["month36_last12_output"]>=.9 for r in results),
      "cases_production_at_least90_at_month120":sum(r["month120_last12_output"]>=.9 for r in results),
      "cases_production_at_least90_at_month240":sum(r["month240_last12_output"]>=.9 for r in results),
      "policies_all_contexts_viable240":sum(s["all_month240_at_least90"] for s in by_policy.values()),
      "policies_all_contexts_viable240_and_debt_under17":sum(
         s["all_month240_at_least90"] and s["max_debt_across_240m"]<=17
         for s in by_policy.values()),
      "policy_survival":by_policy,
      "reason":"Long run necessary since 36-month repayment-limited credit policies can defer economic collapse without eliminating it.",
      "no_acceptance_threshold_changes":True,
    }
    write("G2G_V3_LONG_HORIZON_ALL_40_CASES.csv",results)
    write("G2G_V3_MONTHLY_ALL_9600_RECEIPTS.csv",monthly)
    write("G2G_V3_ERRORS.csv",errors)
    (OUT/"G2G_V3_LONG_HORIZON_VERDICT.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if not report["strict_ledger_engineering_pass"]:raise SystemExit(2)

if __name__=="__main__":main()
