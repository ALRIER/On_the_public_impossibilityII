"""Original Test3 adjudication on frozen integrated candidate 363.
No fitting on independent targets; calibration-only anchor selection followed by
a single locked validation. This is not the full differential evolution fit.
"""
import argparse,sys,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"code/stages/Test3")]
from stages.Test3 import calibration as cal
from stages.Test3.n6_g5i_integrated_363 import simulate,POLICY,BASE,PRODUCTIVE
from stages.Test3.run_test3 import load_config,write_csv
from stages.Test3.test3_model import PARAMETER_ORDER
from stages.Test3.test3_data import assert_no_validation_leakage,target_rows
from stages.Test3.n4_coupled_payment import read_csv,ANCHORS_FILE
from stages.Test3.validation import evaluate_validation,evaluate_fidelity
from stages.Test3.adjudication import adjudicate

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cfg=load_config("remediation_cycle_14","B"); st=cfg["simulation"]
    periods=int(st["periods"]);warmup=int(st["warmup_periods"]);seed=int(cfg["reproducibility"]["master_seed"])
    bounds=[tuple(cfg["calibration"]["parameter_bounds"][k]) for k in PARAMETER_ORDER]
    assert_no_validation_leakage();cal.simulate=simulate
    anchors=read_csv(ANCHORS_FILE);assert len(anchors)==8
    scores=[]
    for i,row in enumerate(anchors):
        p={k:float(row[k]) for k in PARAMETER_ORDER}
        if not all(lo<=p[k]<=hi for k,(lo,hi) in zip(PARAMETER_ORDER,bounds)):continue
        loss=cal.objective([p[k] for k in PARAMETER_ORDER],bounds,periods,warmup,seed,st)
        assert math.isfinite(loss);scores.append((loss,i,p))
    loss,i,p=min(scores,key=lambda x:(x[0],x[1]))
    write_csv(a.out/"anchor_scores.csv",[dict(anchor=j,objective=v) for v,j,_ in scores])
    # Freeze before independent validation. No iteration on holdout results.
    (a.out/"freeze.json").write_text(json.dumps(dict(candidate=363,anchor=i,parameters=p,policy=POLICY,base=BASE,productive=PRODUCTIVE,objective=loss,full_optimizer_executed=False),indent=2))
    primary=simulate(p,periods,warmup,seed,st)
    targets=cal.calibratable_targets();coverage=cal.calibration_coverage()
    rows=[]
    for k,t in sorted(targets.items()):
        v=primary.moments[k];lo,hi=float(t["tolerance_lower"]),float(t["tolerance_upper"])
        rows.append(dict(target_id=k,model_value=v,empirical_value=t["target_value"],lower=lo,upper=hi,status="PASS" if lo<=v<=hi else "FAIL"))
    rank,condition,ident=cal.finite_difference_identification(p,bounds,periods,warmup,seed,st,float(cfg["calibration"]["identification_step"]))
    n=int(cfg["validation"]["model_interval_replicates"])
    # Fresh replication seed family, not used in anchor selection.
    reps=[simulate(p,periods,warmup,52012027+104729*j,st) for j in range(n)]
    moments=[r.moments for r in reps];qlo=float(cfg["validation"]["model_interval_lower_quantile"]);qhi=float(cfg["validation"]["model_interval_upper_quantile"])
    val=evaluate_validation(primary.moments,moments,qlo,qhi);fid=evaluate_fidelity(primary.moments,moments,qlo,qhi)
    finite=all(bool(r.diagnostics["finite_state"]) and all(math.isfinite(float(x)) for x in r.moments.values()) for r in reps)
    status,checks=adjudicate(cfg,rows,coverage,tuple(targets),val,fid,rank,len(PARAMETER_ORDER),finite)
    economic=[]
    for j,m in enumerate(moments):
        residual=max(m[k] for k in ("N6_CASH_DOUBLE_ENTRY_MAX_RESIDUAL","N6_MATERIAL_DOUBLE_ENTRY_MAX_RESIDUAL","N6_G2_ECONOMY_CASH_MAX_RESIDUAL","N6_G5B_MAX_VINTAGE_RESIDUAL","N6_G5B_MAX_FINISHED_GOODS_RESIDUAL"))
        ok=m["N6_G4_MAX_OVERDUE"]<1e-8 and m["N6_G4_MIN_MARGIN"]>=-1e-8 and m["N6_G4_MIN_CAPITAL_RATIO"]>=.1 and m["N6_G2_UNPAID_SOURCE_INCOME_MEAN"]<1e-9 and m["N6_G2_UNFULFILLED_HOUSEHOLD_SPENDING_MEAN"]<1e-9 and residual<1e-8 and m["N6_G5C_WORST_MONTH_OUTPUT"]>1e-9
        economic.append(dict(rep=j,pass_gate=int(ok),overdue=m["N6_G4_MAX_OVERDUE"],residual=residual))
    for name,data in [("calibration",rows),("coverage",coverage),("identification",ident),("validation",val),("fidelity",fid),("adjudication",checks),("economic",economic),("moments",moments)]:write_csv(a.out/(name+".csv"),data)
    result=dict(candidate=363,anchor=i,canonical_adjudication=status,identification_rank=rank,identification_condition=condition if math.isfinite(condition) else None,validation_pass=sum(r["status"]=="PASS" for r in val),validation_total=len(val),fidelity_pass=sum(r["status"]=="PASS" for r in fid),fidelity_total=len(fid),economic_pass=sum(r["pass_gate"] for r in economic),replicates=n,full_optimizer_executed=False,scientific_certification=False,canonical_promotion=False,scope="anchor-frozen diagnostic validation; original empirical thresholds; no full optimization; value-added and payments measurement equivalence still requires audit")
    (a.out/"verdict.json").write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=="__main__":main()
