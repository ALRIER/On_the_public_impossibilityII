from __future__ import annotations
import argparse,csv,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import yaml

CODE_ROOT=Path(__file__).resolve().parents[2]
PROJECT_ROOT=CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path: sys.path.insert(0,str(CODE_ROOT))

from stages.Test3.calibration import calibrate
from stages.Test3.test3_model import simulate,PARAMETER_ORDER,initialization_registry
from stages.Test3.validation import evaluate_validation,evaluate_fidelity
from stages.Test3.adjudication import adjudicate
from stages.Test3.test3_data import assert_no_validation_leakage

CONFIG=PROJECT_ROOT/"code/stages/Test3/config/test3.yaml"
OUTPUT=PROJECT_ROOT/"results/Test3"
DEFAULT_CYCLE="remediation_cycle_13"

def _deep_merge(base, overlay):
    out=dict(base)
    for k,v in (overlay or {}).items():
        if k=="cycle_id":
            continue
        if isinstance(v,dict) and isinstance(out.get(k),dict):
            out[k]=_deep_merge(out[k],v)
        else:
            out[k]=v
    return out

def load_config(cycle: str | None = None, candidate: str | None = None):
    with CONFIG.open("r",encoding="utf-8") as h:
        c=yaml.safe_load(h)
    if cycle=="base":
        cycle=None
    if cycle:
        overlay_path=PROJECT_ROOT/f"code/stages/Test3/{cycle}/config_override.yaml"
        if not overlay_path.exists():
            raise ValueError(f"Unknown Test3 remediation cycle: {cycle}")
        with overlay_path.open("r",encoding="utf-8") as h:
            overlay=yaml.safe_load(h)
        if overlay.get("cycle_id")!=cycle:
            raise ValueError("Remediation cycle id does not match its directory.")
        c=_deep_merge(c,overlay)
        c["active_cycle"]=cycle
    else:
        c["active_cycle"]="base"
    if candidate:
        key=str(candidate).upper()
        candidates=c.get("candidate_overrides",{})
        if not candidates:
            raise ValueError(f"{cycle or 'base'} does not define candidate_overrides.")
        if key not in candidates:
            raise ValueError(f"Unknown {cycle} candidate: {candidate}")
        c=_deep_merge(c,candidates[key])
        c["active_candidate"]=key
        c["active_candidate_label"]=candidates[key].get("label",key)
    else:
        c["active_candidate"]=""
        c["active_candidate_label"]=""
    if c["stage"]!="V3" or c["test_id"]!="Test3" or not c["empirical_interpretation"]:
        raise ValueError("Invalid Test3 configuration.")
    return c

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text("",encoding="utf-8"); return
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); w.writerows(rows)

def commit():
    try: return subprocess.run(["git","rev-parse","HEAD"],cwd=PROJECT_ROOT,capture_output=True,text=True,check=True).stdout.strip()
    except Exception: return "unavailable"

def output_root(mode: str, cycle: str = "base", candidate: str | None = None) -> Path:
    leaf="readiness_smoke" if mode=="smoke" else "candidate_run"
    if cycle=="base":
        return OUTPUT/leaf
    if cycle!="base" and candidate:
        return OUTPUT/cycle/"candidates"/str(candidate).upper()/leaf
    return OUTPUT/cycle/leaf

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("smoke","full"),default="smoke")
    ap.add_argument("--cycle",default=DEFAULT_CYCLE)
    ap.add_argument("--candidate")
    args=ap.parse_args()
    c=load_config(args.cycle,args.candidate); smoke=args.mode=="smoke"
    assert_no_validation_leakage()
    cal=calibrate(c,smoke=smoke)
    periods=36 if smoke else int(c["simulation"]["periods"])
    warmup=6 if smoke else int(c["simulation"]["warmup_periods"])
    init_rows=initialization_registry(cal.parameters,c["simulation"])
    master_seed=int(c["reproducibility"]["master_seed"])
    nrep=int(
        c["validation"]["smoke_model_interval_replicates"] if smoke
        else c["validation"]["model_interval_replicates"]
    )
    replicate_results=[
        simulate(
            cal.parameters,periods,warmup,
            master_seed+104729*i,
            c["simulation"],
        )
        for i in range(nrep)
    ]
    sim=replicate_results[0]
    replicate_moments=[r.moments for r in replicate_results]
    qlo=float(c["validation"]["model_interval_lower_quantile"])
    qhi=float(c["validation"]["model_interval_upper_quantile"])
    validation=evaluate_validation(sim.moments,replicate_moments,qlo,qhi)
    fidelity=evaluate_fidelity(sim.moments,replicate_moments,qlo,qhi)
    finite_state=all(bool(r.diagnostics["finite_state"]) for r in replicate_results)
    status,checks=adjudicate(
        c,cal.moment_rows,cal.coverage_rows,cal.fit_target_ids,
        validation,fidelity,cal.jacobian_rank,len(PARAMETER_ORDER),finite_state,
    )
    param_rows=[{"parameter":k,"estimate":v,"source":"JOINT_SIMULATION_CALIBRATION","mode":args.mode} for k,v in cal.parameters.items()]
    meta=[{"timestamp_utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"repository_commit":commit(),"mode":args.mode,"cycle":c["active_cycle"],"candidate":c.get("active_candidate",""),"candidate_label":c.get("active_candidate_label",""),"objective":cal.objective,"jacobian_rank":cal.jacobian_rank,"joint_parameter_count":len(PARAMETER_ORDER),"jacobian_condition":cal.jacobian_condition,"optimizer_success":cal.optimizer_success,"optimizer_message":cal.optimizer_message,"optimizer_nfev":cal.optimizer_nfev,"model_interval_replicates":nrep,"status":status}]
    root=output_root(args.mode,c["active_cycle"],args.candidate)
    write_csv(root/"test3_joint_parameters.csv",param_rows)
    write_csv(root/"test3_initialization_registry.csv",init_rows)
    write_csv(root/"test3_calibration_diagnostics.csv",cal.moment_rows)
    write_csv(root/"test3_identification_diagnostics.csv",cal.identification_rows)
    write_csv(root/"test3_calibration_coverage.csv",cal.coverage_rows)
    write_csv(root/"test3_validation_diagnostics.csv",validation)
    write_csv(root/"test3_fidelity_diagnostics.csv",fidelity)
    write_csv(root/"test3_adjudication.csv",checks)
    write_csv(root/"test3_run_registry.csv",meta)
    print(json.dumps(meta[0],indent=2))
    if smoke: return 0
    return 0 if status=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
