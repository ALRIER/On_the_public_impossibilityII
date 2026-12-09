"""N6 opted-in payment capacity repair: headroom above actual input invoices.

Prospective engineering falsification only. Previously published N5 runs retain
their bit-for-bit legacy_intensity default. This is not original Test3 8-anchor
economic compatibility or empirical calibration.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from runtime.tasks.n5_clearing_engine import run,equilibrium
from runtime.tasks.n5_review_proofs import baseline6,simple10,metrics

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"public_bundle/n5_v1"
SEEDS=(990901,990907,990913)
COLUMNS=("Y001","Y002","Y003","Y004","Y006","Y007","Y009")
def check(v,msg):
    if not bool(v):raise AssertionError(msg)
def write(p,rows):
    if not rows:return
    with p.open("w",newline="",encoding="utf-8") as h:
      w=csv.DictWriter(h,fieldnames=list(rows[0]))
      w.writeheader();w.writerows(rows)
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out-dir",type=Path,default=Path("outputs/n6_payment_capacity_repair"))
    out=a.parse_args().out_dir;out.mkdir(parents=True,exist_ok=True)
    mpath=BASE/"m001.json";tpath=BASE/"t001.json";rpath=BASE/"r001.json"
    m=json.loads(mpath.read_text());t=json.loads(tpath.read_text())
    A=np.asarray(m["M001"],float);oldA=A.copy()
    x,_=equilibrium(A);bands=np.asarray([a["T"] for a in t["M201"]],float)
    check(A.shape==(104,104) and bands.shape==(6,3),"Original A or Q2 target shape changed")
    arms={"inherited":baseline6(A,m["I001"])}
    for i in (0,31):
        P,D,_,_=simple10(A,m["V002"][i])
        mm=np.asarray(metrics(P))
        check(np.all(mm>=bands[:,1]) and np.all(mm<=bands[:,2]),
              "Original Q2 gate failure")
        check(np.allclose(D.sum(axis=0),A.sum(axis=0),atol=1e-10),
              "Frozen buyer technology mass violation")
        arms[f"reconstructed_{i:02d}"]=P
    records=[];monthly=[]
    max_res=0.0;legacy_default_exact=None
    # Predeclared factorial, never chosen after observing output:
    # 3 network arms * 2 stock levels * 2 credit settings * 3 fresh seeds
    # * 2 payment throughput policies = 72 no-shock trajectories.
    for arm,P in arms.items():
      for stock in (0.5,1.5):
        for regime,credit,cap in (("tight",.15,.6),("loose",1.2,2.)):
          for seed in SEEDS:
            for policy in ("legacy_intensity","matched_input_requirements"):
              args=dict(seed=seed,periods=18,shock_start=999,
                    shock_length=0,shock_severity=0.,
                    shock_source=49,inventory_months=stock,
                    credit_fraction=credit,payment_capacity_scale=cap,
                    order_policy="forward_input_coverage",
                    shock_channel="delivery",full_ledger=True,
                    trace_mechanism=True,payment_capacity_policy=policy)
              v=run(A,P,**args)
              path=v["path"];ledger=v["ledger"]
              max_res=max(max_res,max(max(float(p[z]) for z in
                          ("R001","R002","R003")) for p in path))
              ratios=np.asarray([float(q["Y001"])/sum(x) for q in path])
              trace=[r["N6_TRACE"] for r in ledger]
              row={"arm":arm,"inventory_months":stock,"finance":regime,
                   "seed":seed,"policy":policy,
                   "late_output_fraction":float(np.mean(ratios[-6:])),
                   "early_output_fraction":float(np.mean(ratios[:3])),
                   "final_near_zero_sectors":int(np.sum(np.asarray(ledger[-1]["Q"])<1e-10)),
                   "orders":float(sum(v["ordered"] for v in trace)),
                   "settled":float(sum(v["settled_deliveries"] for v in trace)),
                   "seller_goods_shortfall":float(sum(v["seller_goods_shortfall"] for v in trace)),
                   "cash_shortfall":float(sum(v["cash_shortfall"] for v in trace)),
                   "credit_requested":float(sum(v["credit_requested"] for v in trace)),
                   "credit_granted":float(sum(v["credit_granted"] for v in trace)),
                   "payment_capacity_shortfall":float(sum(v["payment_edge_capacity_shortfall"] for v in trace)),
                   "route_denied":float(sum(v["route_denied"] for v in trace)),
                   "input_limited_production_gap":float(sum(v["input_limited_production_gap"] for v in trace))}
              records.append(row)
              monthly.extend([{"arm":arm,"inventory_months":stock,"finance":regime,
                              "seed":seed,"policy":policy,"month":int(u["M"]),
                              "output_fraction":float(ratios[k]),
                              "input_limit":float(trace[k]["input_limited_production_gap"]),
                              "settlement":float(trace[k]["settled_deliveries"])}
                              for k,u in enumerate(path)])
              if legacy_default_exact is None:
                  default=run(A,P,**{k:a for k,a in args.items() if k!="payment_capacity_policy"})
                  legacy_default_exact=(default==v)
                  check(legacy_default_exact,"Legacy policy default is not exact")
    # Falsification: payment topology must not affect physical outcomes
    # when the explicitly original zero-friction financial regime is used.
    placebo={}
    for policy in ("legacy_intensity","matched_input_requirements"):
        base=dict(seed=SEEDS[0],periods=18,shock_start=999,
           shock_length=0,shock_severity=0.,shock_source=49,
           inventory_months=1.5,credit_fraction=.15,
           payment_capacity_scale=.6,order_policy="forward_input_coverage",
           shock_channel="delivery",payment_capacity_policy=policy,
           mode="zero_frictions")
        left=run(A,arms["inherited"],**base)["path"]
        right=run(A,arms["reconstructed_00"],**base)["path"]
        check(left==right,"No-friction topology placebo violated")
        placebo[policy]=True
    check(np.array_equal(A,oldA) and max_res<1e-9,"Physical/financial conservation failed")
    check(len(records)==72 and len(monthly)==1296,"Incomplete prospective factorial")
    write(out/"all_72_policy_comparisons.csv",records)
    write(out/"all_1296_monthly_output_paths.csv",monthly)
    comparisons=[]
    for arm in arms:
        for stock in (0.5,1.5):
            for fin in ("tight","loose"):
                for seed in SEEDS:
                    old=next(z for z in records if z["arm"]==arm and z["inventory_months"]==stock
                         and z["finance"]==fin and z["seed"]==seed and z["policy"]=="legacy_intensity")
                    new=next(z for z in records if z["arm"]==arm and z["inventory_months"]==stock
                         and z["finance"]==fin and z["seed"]==seed and z["policy"]=="matched_input_requirements")
                    comparisons.append({"arm":arm,"inventory_months":stock,"finance":fin,"seed":seed,
                       "output_ratio_repair_minus_old":new["late_output_fraction"]-old["late_output_fraction"],
                       "old_late_output_fraction":old["late_output_fraction"],
                       "repaired_late_output_fraction":new["late_output_fraction"],
                       "old_capacity_shortfall":old["payment_capacity_shortfall"],
                       "new_capacity_shortfall":new["payment_capacity_shortfall"],
                       "old_supplier_shortfall":old["seller_goods_shortfall"],
                       "new_supplier_shortfall":new["seller_goods_shortfall"],
                       "old_route_denied":old["route_denied"],
                       "new_route_denied":new["route_denied"]})
    write(out/"all_36_matched_policy_repair_contrasts.csv",comparisons)
    def agg(key):
        rr=[v for v in records if v["policy"]==key]
        return {"cases":len(rr),"late_output_mean":float(np.mean([v["late_output_fraction"] for v in rr])),
          "late_output_min":float(min(v["late_output_fraction"] for v in rr)),
          "late_output_max":float(max(v["late_output_fraction"] for v in rr)),
          "illustrative_over_90_percent_cases":int(sum(v["late_output_fraction"]>=.9 for v in rr)),
          "total_shortfall_payment_capacity":float(sum(v["payment_capacity_shortfall"] for v in rr)),
          "total_shortfall_seller_goods":float(sum(v["seller_goods_shortfall"] for v in rr)),
          "total_route_denied":float(sum(v["route_denied"] for v in rr))}
    differences=np.asarray([r["output_ratio_repair_minus_old"] for r in comparisons])
    status={
      "schema":"n6_prospective_payment_capacity_repair_engineering_v1",
      "source_matrix_sha256":hashlib.sha256(mpath.read_bytes()).hexdigest(),
      "source_q2_target_sha256":hashlib.sha256(tpath.read_bytes()).hexdigest(),
      "source_reference_sha256":hashlib.sha256(rpath.read_bytes()).hexdigest(),
      "original_A_unchanged":True,"original_six_Q2_bands_unchanged":True,
      "full_ledger_no_shock_trajectories":len(records),
      "monthly_records":len(monthly),"matched_payment_policy_contrasts":len(comparisons),
      "legacy_default_bit_for_bit_equal":legacy_default_exact,
      "zero_financial_friction_topology_placebo_pass":placebo,
      "max_material_money_conservation_residual":max_res,
      "by_payment_capacity_policy":{v:agg(v) for v in ("legacy_intensity","matched_input_requirements")},
      "matched_repair_output_fraction_positive":int(np.sum(differences>1e-10)),
      "matched_repair_output_fraction_near_zero":int(np.sum(np.abs(differences)<=1e-10)),
      "matched_repair_output_fraction_negative":int(np.sum(differences<-1e-10)),
      "matched_repair_output_fraction_mean":float(np.mean(differences)),
      "matched_repair_output_fraction_max":float(np.max(differences)),
      "eight_source_faithful_old_economic_anchors_tested":0,
      "source_faithful_Test3_coupling_certified":False,
      "original_historical_Q4_failed_counts_changed":False,
      "full_scientific_N6_3_authorized":False,
      "interpretation":"Prospective engineering capacity alternative with fixed A, Q2 and original N5 defaults. Not source-faithful Test3 economic certification."
    }
    (out/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2))
if __name__=="__main__":main()
