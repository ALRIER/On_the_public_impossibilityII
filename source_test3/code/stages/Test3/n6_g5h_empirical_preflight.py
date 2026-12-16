"""Calibration-only empirical recertification preflight: no holdout access.
Frozen G5g policies, eight historical parameter anchors, actual payment receipts.
Canonical proxy moments are retained as diagnostics, not certified measurements.
"""
from __future__ import annotations
import argparse,csv,json,sys,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"code/stages/Test3")]
from stages.Test3 import calibration as cal
from stages.Test3.test3_data import io_matrix,assert_no_validation_leakage
from stages.Test3.test3_model import PARAMETER_ORDER
from stages.Test3.test3_model_g5f_debt import simulate as original
from stages.Test3.test3_model_g5h_measurement import simulate
from stages.Test3.n6_g5f_debt_search import DEBT_AXES,decode,controls,read_seeds
from stages.Test3.run_test3 import load_config,write_csv
from n4_coupled_payment import read_csv,ANCHORS_FILE,STRUCTURES_FILE,original_network,prepare_networks,scenario,settings_for
from network_structural_closure import moments_from_payment_matrix

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--shard",type=int,required=True);ap.add_argument("--seed-policies",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=ROOT.parent/"g5g_evidence/results_public/N6_G5G_DEBT_SEARCH_INDEX"
    ranks=list(csv.DictReader((root/"candidate_ranking.csv").open()))
    survivors=[r for r in ranks if r["strict_both"]=="1"]
    assert len(survivors)==173 and len({r["config_id"] for r in survivors})==173
    selected=survivors[a.shard]; ident=int(selected["config_id"])
    rows=list(csv.DictReader((root/f'{selected["rank"]}.csv').open()))
    assert len(rows)==20 and all(int(r["config_id"])==ident and r["strict_pass"]=="1" for r in rows)
    policy={k:next(v for v in opts if float(v)==float(rows[0][k])) for k,opts in DEBT_AXES.items()}
    assert all(all(float(r[k])==float(v) for k,v in policy.items()) for r in rows)
    parent=int(rows[0]["parent_id"]);base,v=decode(parent,read_seeds(a.seed_policies))
    A=np.asarray(io_matrix(),float);assert A.shape==(104,104)
    cfg=load_config("remediation_cycle_14","B")
    periods=int(cfg["simulation"]["periods"]);warmup=int(cfg["simulation"]["warmup_periods"])
    anchors=read_csv(ANCHORS_FILE);structures=read_csv(STRUCTURES_FILE)
    assert len(anchors)==8 and len(structures)==32
    P=prepare_networks(A,structures[2],original_network(A))["reconstructed"]
    seed=int(cfg["reproducibility"]["master_seed"])
    targets=cal.calibratable_targets()
    coverage=cal.calibration_coverage()
    assert all(r["accounted"]=="true" for r in coverage)
    assert_no_validation_leakage()
    results=[];diagnostics=[];network_rows=[]
    for i,anchor in enumerate(anchors):
        p={k:float(anchor[k]) for k in PARAMETER_ORDER}
        st=settings_for(cfg["simulation"],P,scenario("none",A,warmup))
        spec=controls(base,v,False,periods);spec["g4_controls"].update(policy)
        st["n4_coupling"]["n6_funded_settlement"]=spec
        reference=original(p,periods,warmup,seed,st)
        trace=[]
        spec["g4_controls"].update(audit_warmup=warmup,audit_periods=periods)
        spec["g4_trace"]=trace
        actual=simulate(p,periods,warmup,seed,st)
        m=actual.moments
        assert len(trace)==periods and set(m)==set(reference.moments)
        parity=max(abs(float(m[k])-float(reference.moments[k])) for k in m)
        assert parity<=1e-11 and all(math.isfinite(float(x)) for x in m.values())
        tail=trace[warmup:]
        bills=np.asarray(trace[-1]["audit_settled_payment_values"])
        assert bills.shape==A.shape and bills.sum()>0
        actual_net=moments_from_payment_matrix(bills)
        for k,val in actual_net.items():
            network_rows.append(dict(config_id=ident,anchor=i,target_id=k,inherited_proxy=m.get(k),settled_value_moment=val,structural_P_moment=moments_from_payment_matrix(P)[k]))
        real=np.asarray([t["audit_real_value_added_unit_prices"] for t in tail])
        annual=real[:len(real)//12*12].reshape(-1,12).sum(axis=1)
        actual_sd=float(np.std(100*np.diff(np.log(annual)),ddof=1)) if len(annual)>2 and np.all(annual>0) else None
        nominal_va=sum(t["audit_nominal_value_added"] for t in tail)
        sales=sum(t["actual_funded_sales"] for t in tail)
        loss=0.
        for k,t in sorted(targets.items()):
            lo,hi=float(t["tolerance_lower"]),float(t["tolerance_upper"])
            scale=max((hi-lo)/2,1e-6);value=float(m[k]);loss+=((value-float(t["target_value"]))/scale)**2
            diagnostics.append(dict(config_id=ident,anchor=i,target_id=k,proxy_model_value=value,empirical_calibration_value=t["target_value"],lower=lo,upper=hi,proxy_pass=int(lo<=value<=hi),measurement_warning="GDP proxy not settled real GDP" if k=="PAT007_REAL_GDP_GROWTH_SD" else "canonical moment; semantic review pending"))
        loss+=25*m["AUX_CES_SHARE_MSE"]+sum(((m[f"AUX_WEALTH_Q{q}"]-m[f"AUX_WEALTH_TARGET_Q{q}"])/.15)**2 for q in range(10,100,10))
        results.append(dict(config_id=ident,anchor=i,parent_id=parent,canonical_proxy_objective=float(loss),proxy_gdp_sd=m["PAT007_REAL_GDP_GROWTH_SD"],unit_price_value_added_growth_sd=actual_sd,proxy_consumption_share=m["PAT007_CONSUMPTION_SHARE_WDI_MEAN"],settled_household_sales_to_nominal_value_added=sales/nominal_va if nominal_va>0 else None,overdue=m["N6_G4_MAX_OVERDUE"],margin=m["N6_G4_MIN_MARGIN"],capital_ratio=m["N6_G4_MIN_CAPITAL_RATIO"],measurement_parity=parity,credit_origin_repayment=m["N6_G4_CREDIT_REPAID"],opening_origin_repayment=m["N6_G4_OPENING_REPAID"],finite_state=bool(actual.diagnostics["finite_state"])))
        (a.out/f"anchor_{i}.json").write_text(json.dumps(dict(parameters=p,policy=policy,canonical_moments=m,actual_payment_moments=actual_net,diagnostic=results[-1]),indent=2,allow_nan=False))
        print(ident,i,loss,actual_sd,flush=True)
    write_csv(a.out/"summary.csv",results);write_csv(a.out/"calibration_diagnostics.csv",diagnostics);write_csv(a.out/"payment_measurement.csv",network_rows);write_csv(a.out/"coverage.csv",coverage)
    verdict=dict(config_id=ident,completed=len(results),expected=8,engineering=len(results)==8 and all(r["finite_state"] for r in results),holdout_opened=False,full_optimizer_executed=False,scientific_certification=False,scope="calibration-only measurement audit; proxy objective is diagnostic, not final model selection")
    (a.out/"verdict.json").write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict))
    assert verdict["engineering"]
if __name__=="__main__":main()
