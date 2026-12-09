"""Read pinned G2g synthetic RF+NSGA-II original negative outcomes.

No private source. Explain which constraints prevent promotion and whether
credit changes merely defer a financial loss. Never turn zero passes into YES.
"""
import csv,gzip,json,os,pathlib,numpy as np
root=pathlib.Path(os.environ.get("G2G_EVIDENCE_ROOT",
   "evidence_checkout/results_public/N6_G2G_PUBLIC_JOINT_OPTIMIZATION/output"))
out=pathlib.Path(os.environ.get("G2G_FORENSICS_OUT",
   "evidence_checkout/results_public/N6_G2G_PUBLIC_JOINT_OPTIMIZATION/forensics"))
out.mkdir(parents=True,exist_ok=True)
def rows(name):
    with gzip.open(root/(name+".csv.gz"),"rt",newline="") as fh:
        return list(csv.DictReader(fh))
labels=rows("G2G_ABM_TRAINING_LABELS")
short=rows("G2G_SURROGATE_PARETO_CONFIRMED_TRAIN")
assert len(labels)==512 and len(short)==24
def details(rs):
    return {
      "n":len(rs),
      "max_actual_worst_output":max(float(v["worst_output"]) for v in rs),
      "max_actual_mean_output":max(float(v["mean_output"]) for v in rs),
      "min_max_loan":min(float(v["max_loan"]) for v in rs),
      "min_mean_fee_ratio":min(float(v["mean_fee_ratio"]) for v in rs),
      "n_achieve_worst_output_75":sum(float(v["worst_output"])>=.75 for v in rs),
      "n_credit_under_17":sum(float(v["max_loan"])<=17. for v in rs),
      "n_fee_ratio_under_12pct":sum(float(v["mean_fee_ratio"])<=.12 for v in rs),
      "n_all_three":sum(float(v["worst_output"])>=.75 and float(v["max_loan"])<=17.
                        and float(v["mean_fee_ratio"])<=.12 for v in rs),
      "median_worst_output":float(np.median([float(v["worst_output"]) for v in rs])),
      "median_max_loan":float(np.median([float(v["max_loan"]) for v in rs])),
      "median_fee_ratio":float(np.median([float(v["mean_fee_ratio"]) for v in rs])),
    }
failure=sorted(short,key=lambda x:float(x["worst_output"]),reverse=True)
outcomes=[]
for row in failure[:10]:
    outcomes.append({k:row[k] for k in
        ["candidate","worst_output","mean_output","max_loan","mean_fee_ratio",
         "policy_credit_limit","policy_invoice_facility","policy_repay_fraction",
         "policy_interest_monthly","policy_credit_collateral",
         "policy_instant_settlement","policy_bank_rail","policy_two_hop"]})
with (out/"G2G_TOP_10_TRUE_ABM_CANDIDATES.csv").open("w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(outcomes[0]));w.writeheader();w.writerows(outcomes)
# Intrinsic unit-price stress diagnostic only; physical A not copied.
# Since inputs + wages can exceed gross revenue even at full output, paying
# suppliers on loans does not imply a viable profit/cash stream.
report={
  "schema":"N6_G2G_PUBLIC_FAIL_CLOSED_SURROGATE_SEARCH_POSTRUN_V1",
  "all_source_original_104_sector_claims":False,
  "labels":details(labels),
  "24_ABM_confirmed_finalists":details(short),
  "loan_ceiling_for_promotion":17.,
  "production_floor_for_promotion":.75,
  "fee_ceiling_for_promotion":.12,
  "readiness":"NO VIABLE G2G FINANCIAL POLICY CONFIRMED",
  "important_unit_cost_warning":"At unit output price P=1, a sector with input requirement 0.65 and wage obligation 0.51 has per-unit production costs 1.16 before bank fees; if this burden holds for an actual sector, more loan principal alone cannot make steady-state gross value added positive.",
  "rigor":"The 0.65 IO parameter in this public program scales maximum synthetic seller burden, not every buyer's exact column input cost. Per-sector true input+wage break-even must therefore be measured rather than assume all sectors lose 0.16. The actual original Test3 A remains private and untested here.",
  "next_gate":"Measure each sector's actual physical A column sum, per-unit wage cost, and realized prices; only introduce defensible price/productivity/real-wage/retail demand dynamics in a separately identified source-compatible experiment."
}
(out/"G2G_NEGATIVE_SEARCH_FORENSICS.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
