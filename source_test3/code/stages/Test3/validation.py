from __future__ import annotations
import math
import numpy as np
from stages.Test3.test3_data import target_rows, shock_holdout_targets

def _finite_values(replicates: list[dict[str,float]], tid: str) -> np.ndarray:
    vals=[]
    for m in replicates:
        v=m.get(tid)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return np.asarray(vals,dtype=float)

def _model_summary(
    primary: dict[str,float],
    replicates: list[dict[str,float]] | None,
    tid: str,
    qlo: float,
    qhi: float,
) -> tuple[float,float,float,int]:
    reps=replicates or [primary]
    vals=_finite_values(reps,tid)
    if len(vals)==0:
        return math.nan,math.nan,math.nan,0
    return (
        float(np.mean(vals)),
        float(np.quantile(vals,qlo)),
        float(np.quantile(vals,qhi)),
        int(len(vals)),
    )

def evaluate_validation(
    model_moments: dict[str,float],
    model_replicates: list[dict[str,float]] | None = None,
    qlo: float = 0.025,
    qhi: float = 0.975,
) -> list[dict]:
    rows=[]
    shock_holdout=shock_holdout_targets()
    for r in target_rows("INDEPENDENT_VALIDATION"):
        tid=r["target_id"]
        mean,model_lo,model_hi,nrep=_model_summary(model_moments,model_replicates,tid,qlo,qhi)
        if nrep==0:
            rows.append({
                "target_id":tid,
                "independence_level":r["independence_level"],
                "model_value":"",
                "empirical_value":r["target_value"],
                "status":"NOT_IMPLEMENTED",
            })
            continue
        if tid in shock_holdout:
            empirical,lo,hi=shock_holdout[tid]
            independence="TEMPORAL_HOLDOUT_POST_CUTOFF"
        else:
            empirical=float(r["target_value"])
            lo,hi=float(r["tolerance_lower"]),float(r["tolerance_upper"])
            independence=r["independence_level"]
        rule=r.get("acceptance_rule","")
        if rule=="model_95pct_interval_overlaps_empirical_95pct_interval":
            ok=math.isfinite(model_lo) and math.isfinite(model_hi) and model_hi>=lo and model_lo<=hi
        else:
            ok=math.isfinite(mean) and lo<=mean<=hi
        rows.append({
            "target_id":tid,
            "independence_level":independence,
            "acceptance_rule":rule,
            "model_value":mean,
            "model_interval_lower":model_lo,
            "model_interval_upper":model_hi,
            "model_replicates":nrep,
            "empirical_value":empirical,
            "tolerance_lower":lo,
            "tolerance_upper":hi,
            "status":"PASS" if ok else "FAIL",
        })
    return rows

def evaluate_fidelity(
    model_moments: dict[str,float],
    model_replicates: list[dict[str,float]] | None = None,
    qlo: float = 0.025,
    qhi: float = 0.975,
) -> list[dict]:
    rows=[]
    for r in target_rows("IMPLEMENTATION_FIDELITY"):
        tid=r["target_id"]
        mean,model_lo,model_hi,nrep=_model_summary(model_moments,model_replicates,tid,qlo,qhi)
        if nrep==0:
            rows.append({
                "target_id":tid,
                "model_value":"",
                "empirical_value":r["target_value"],
                "status":"NOT_IMPLEMENTED",
            })
            continue
        lo,hi=float(r["tolerance_lower"]),float(r["tolerance_upper"])
        rule=r.get("acceptance_rule","")
        if rule=="model_95pct_interval_overlaps_empirical_95pct_interval":
            ok=model_hi>=lo and model_lo<=hi
        else:
            ok=math.isfinite(mean) and lo<=mean<=hi
        rows.append({
            "target_id":tid,
            "acceptance_rule":rule,
            "model_value":mean,
            "model_interval_lower":model_lo,
            "model_interval_upper":model_hi,
            "model_replicates":nrep,
            "empirical_value":r["target_value"],
            "tolerance_lower":lo,
            "tolerance_upper":hi,
            "status":"PASS" if ok else "FAIL",
        })
    return rows
