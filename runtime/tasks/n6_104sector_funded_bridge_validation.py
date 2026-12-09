"""N6 104-sector original-A funded subledger baseline/scalability regression.

This is an independent numerical check of the identical public/private
payment-bridge code on the original frozen technological matrix, NOT a
reproduction of certified old Test3 household/firm economic dynamics.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from runtime.tasks.n5_review_proofs import baseline6,simple10,metrics
from runtime.tasks.n5_clearing_engine import equilibrium
from runtime.tasks.n6_funded_bilateral_bridge import FundedSupplierBridge

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"public_bundle/n5_v1"
def check(cond,msg):
    if not bool(cond):raise AssertionError(msg)
def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--out-dir",type=Path,default=Path("outputs/n6_104sector_funded_bridge"))
    out=pa.parse_args().out_dir
    out.mkdir(parents=True,exist_ok=True)
    mp=DATA/"m001.json";tp=DATA/"t001.json";rp=DATA/"r001.json"
    m=json.loads(mp.read_text());t=json.loads(tp.read_text())
    A=np.asarray(m["M001"],float); original=A.copy()
    x,_=equilibrium(A)
    bands=np.asarray([v["T"] for v in t["M201"]],float)
    check(A.shape==(104,104) and bands.shape==(6,3),"Frozen A or six bands changed")
    arms={"inherited":baseline6(A,m["I001"])}
    for i in (0,31):
        P,D,_,_=simple10(A,m["V002"][i])
        mm=np.asarray(metrics(P))
        check(np.all(mm>=bands[:,1]) and np.all(mm<=bands[:,2]),
              "Frozen Q2 admissibility missing")
        check(np.allclose(D.sum(axis=0),A.sum(axis=0),atol=1e-10),
              "Direct input requirements changed")
        arms[f"reconstructed_{i:02d}"]=P
    rows=[];details=[];physical_rows=[];physical_details=[];maxerr=0.
    # Prospective sensitivity grid; unchanged A and original Q2 six bands:
    # 3 networks x 3 payment modes x 2 initial stocks x 2 credit limits
    # = 36 complete 24-period financed subledger trajectories.
    for arm,P in arms.items():
      for route in ("direct","two_hop","zero_frictions"):
        for buf in (0.5,1.5):
          for credit in (0.5,2.0):
            state=FundedSupplierBridge(
               A,P,x,
               initial_input_buffer_months=buf,
               initial_cash_months=6.,
               cumulative_credit_months=credit,
               payment_headroom=.6,
               route_policy=route,
               reserve_input_months=.5)
            ledgers=[]
            for month in range(24):
              # Fixed equilibrium real production removes shock/agent model
              # confounding: this tests ONLY financed source-level flows.
              info=state.step(x,np.ones_like(x),x)
              maxerr=max(maxerr,info["material_residual"],
                         info["cash_residual"],info["seller_supply_residual"])
              ledgers.append(info)
              details.append({"arm":arm,"route":route,
                   "initial_input_months":buf,"credit_months":credit,
                   "month":month,**info})
            row={
               "arm":arm,"route":route,"initial_input_months":buf,
               "credit_months":credit,
               "mean_late_buyer_coverage":float(np.mean(
                    [r["mean_buyer_coverage"] for r in ledgers[-6:]])),
               "minimum_late_buyer_coverage":float(min(
                    r["minimum_buyer_coverage"] for r in ledgers[-6:])),
               "mean_late_settled_units":float(np.mean(
                    [r["settled_units"] for r in ledgers[-6:]])),
               "total_unmet_input_units":float(sum(
                    r["unmet_current_input_units"] for r in ledgers)),
               "total_financed_credit":float(sum(r["new_credit"] for r in ledgers)),
               "total_route_denied":float(sum(r["route_denied_units"] for r in ledgers)),
               "total_capacity_shortfall":float(sum(
                    r["capacity_shortfall_units"] for r in ledgers)),
               "total_funding_shortfall":float(sum(
                    r["funding_shortfall_units"] for r in ledgers)),
               "complete_source_8_anchor_parity_certified":False}
            rows.append(row)
            # Separate prospective model: the source N6 ACTIVE path must
            # physically cap production by paid, lagged input inventory.
            # Keep the original FIXED-output receipt experiment unchanged
            # as a visible comparator rather than rewriting its evidence.
            physical=FundedSupplierBridge(
               A,P,x,initial_input_buffer_months=buf,
               initial_cash_months=6.,
               cumulative_credit_months=credit,
               payment_headroom=.6,route_policy=route,
               reserve_input_months=.5)
            production_ratios=[]
            for month in range(24):
              cap=physical.input_feasible_production_cap()
              production=np.minimum(x,cap)
              check(np.all(production>=0.) and np.all(production<=cap+1e-10),
                    "N6 production physical input constraint not imposed")
              rec=physical.step(
                 production,np.ones_like(x),x,
                 strict_physical_feasibility=True)
              check(rec["unmet_current_input_units"]<1e-9,
                    "Production consumed missing essential input")
              maxerr=max(maxerr,rec["material_residual"],
                         rec["cash_residual"],rec["seller_supply_residual"])
              relative_output=float(np.sum(production)/np.sum(x))
              production_ratios.append(relative_output)
              physical_details.append({
                 "arm":arm,"route":route,"initial_input_months":buf,
                 "credit_months":credit,"month":month,
                 "real_output_fraction":relative_output,
                 "production_cap_min":float(np.min(cap)),
                 **rec})
            physical_rows.append({
              "arm":arm,"route":route,
              "initial_input_months":buf,"credit_months":credit,
              "late_mean_real_output_fraction":float(np.mean(production_ratios[-6:])),
              "initial_real_output_fraction":float(production_ratios[0]),
              "minimum_real_output_fraction":float(min(production_ratios)),
              "final_buyer_input_coverage":float(
                  physical.buyer_coverage().mean()),
              "zero_physical_shortfalls":True})
    check(np.array_equal(A,original),"Frozen technological A mutated")
    check(maxerr<1e-9 and len(rows)==36 and len(details)==864
          and len(physical_rows)==36 and len(physical_details)==864,
          "Missing full source-scale physical and financial regimes")
    for buf in (0.5,1.5):
      for credit in (0.5,2.0):
        s=[r for r in rows if r["route"]=="zero_frictions"
           and r["initial_input_months"]==buf
           and r["credit_months"]==credit]
        check(len(s)==3,"Missing complete zero financial friction comparison")
        for metric in ("mean_late_buyer_coverage","minimum_late_buyer_coverage",
                       "mean_late_settled_units"):
           v=[q[metric] for q in s]
           check(max(v)-min(v)<1e-10,"Topology leaks into zero-friction input bridge")
    write(out/"all_36_funded_network_route_conditions.csv",rows)
    write(out/"all_864_funded_monthly_ledger_receipts.csv",details)
    write(out/"all_36_strict_physical_output_conditions.csv",physical_rows)
    write(out/"all_864_strict_physical_monthly_receipts.csv",physical_details)
    for buf in (0.5,1.5):
      for credit in (0.5,2.0):
        pl=[v for v in physical_rows if v["route"]=="zero_frictions"
            and v["initial_input_months"]==buf
            and v["credit_months"]==credit]
        check(len(pl)==3,"Missing strict no-financial-friction placebo arms")
        v=[q["late_mean_real_output_fraction"] for q in pl]
        check(max(v)-min(v)<1e-10,
              "Strict physically input-capped output depends on absent financial network")
    summary={}
    for route in ("direct","two_hop","zero_frictions"):
        q=[r for r in rows if r["route"]==route]
        summary[route]={
          "n":len(q),
          "late_mean_buyer_coverage":float(np.mean([v["mean_late_buyer_coverage"] for v in q])),
          "late_min_buyer_coverage":float(min(v["minimum_late_buyer_coverage"] for v in q)),
          "late_mean_settled_units":float(np.mean([v["mean_late_settled_units"] for v in q])),
          "total_route_denied":float(sum(v["total_route_denied"] for v in q)),
          "total_funding_shortfall":float(sum(v["total_funding_shortfall"] for v in q))}
    status={
       "schema":"n6_104sector_identical_funded_bridge_validation_v1",
       "original_104sector_A_sha256":hashlib.sha256(mp.read_bytes()).hexdigest(),
       "original_six_Q2_targets_sha256":hashlib.sha256(tp.read_bytes()).hexdigest(),
       "original_historical_Q3_panel_sha256":hashlib.sha256(rp.read_bytes()).hexdigest(),
       "original_technology_unchanged":True,
       "original_Q2_bands_unchanged":True,
       "no_shock_financed_cases":len(rows),
       "monthly_cash_material_receipts":len(details),
       "max_closed_ledger_residual":maxerr,
       "zero_financial_friction_topology_invariance":True,
       "strict_physical_input_capped_cases":len(physical_rows),
       "strict_physical_input_capped_monthly_receipts":len(physical_details),
       "strict_physical_missing_input_units":float(sum(
           v["unmet_current_input_units"] for v in physical_details)),
       "strict_physical_real_output_by_route":{
           name:{
             "cases":int(sum(v["route"]==name for v in physical_rows)),
             "late_mean_output_fraction":float(np.mean([
                v["late_mean_real_output_fraction"]
                for v in physical_rows if v["route"]==name])),
             "late_min_output_fraction":float(min([
                v["late_mean_real_output_fraction"]
                for v in physical_rows if v["route"]==name]))
           } for name in ("direct","two_hop","zero_frictions")},
       "by_route":summary,
       "actual_original_Test3_8_anchor_economic_model_runs":0,
       "source_model_new_coupling_certified":False,
       "original_N3_Q4_historical_failures_modified":False,
       "interpretation":"Two separate numerical grids: original fixed-output financial feasibility receipts and new strict physical input-capped production. Neither is source-real household/firm Test3 economic parity."
    }
    (out/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2))
if __name__=="__main__":main()
