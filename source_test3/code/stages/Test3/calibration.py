from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import differential_evolution
from stages.Test3.test3_data import target_rows, read_csv
from stages.Test3.test3_model import PARAMETER_ORDER, simulate

@dataclass
class CalibrationResult:
    parameters: dict[str,float]
    objective: float
    moment_rows: list[dict]
    jacobian_rank: int
    jacobian_condition: float
    optimizer_success: bool
    optimizer_message: str
    optimizer_nfev: int
    identification_rows: list[dict]
    coverage_rows: list[dict]
    fit_target_ids: tuple[str,...]

def _target_map():
    return {r["target_id"]:r for r in target_rows("CALIBRATION")}

def calibratable_targets():
    ids={
      "PAT007_REAL_GDP_GROWTH_SD",
      "P2_HH_LOW_INCOME_ENTRY_MEAN",
      "P2_FIRM_SALES_EXPECTATION_GAP_MEAN",
      "P2_FIRM_PRICE_EXPECTATION_GAP_MEAN",
      "P2_FIRM_INVENTORY_CHANGE_LAG1",
    }
    tm=_target_map()
    return {k:tm[k] for k in ids}

def calibration_coverage() -> list[dict]:
    """Account for every frozen calibration target without silently treating it as joint-fit."""
    joint=set(calibratable_targets())
    registry=read_csv("test3_parameter_registry.csv")
    evidence_text=";".join(str(r.get("calibration_evidence","")) for r in registry if r.get("estimation_status","").startswith("DIRECT"))
    rows=[]
    for r in target_rows("CALIBRATION"):
        tid=r["target_id"]
        if tid in joint:
            use="JOINT_OBJECTIVE"
        elif tid=="PAT007_CONSUMPTION_SHARE_WDI_MEAN":
            use="DIRECT_MACRO_ACCOUNTING_CLOSURE"
        elif tid=="P2_LABOR_UNEMPLOYED_PER_VACANCY_RECENT_MEAN":
            use="DIRECT_LABOR_TIGHTNESS_CLOSURE"
        elif tid=="P2_LABOR_U_TO_E_HAZARD_RECENT_MEAN":
            use="DIRECT_MATCHING_PROFILE_IDENTIFICATION"
        elif tid.startswith("PAT008_IOAT_"):
            use="STRUCTURAL_IO_NETWORK_INPUT"
        elif tid in evidence_text:
            use="DIRECT_PARAMETER_OR_TEMPLATE"
        else:
            use="UNACCOUNTED"
        rows.append({
            "target_id":tid,
            "evidence_role":"CALIBRATION",
            "calibration_use":use,
            "accounted":"true" if use!="UNACCOUNTED" else "false",
        })
    return rows

def vector_to_parameters(x):
    return {k:float(v) for k,v in zip(PARAMETER_ORDER,x)}

def objective(x,bounds,periods,warmup,seed,settings):
    p=vector_to_parameters(x)
    sim=simulate(p,periods,warmup,seed,settings)
    targets=calibratable_targets()
    loss=0.0
    for tid,r in targets.items():
        target=float(r["target_value"])
        scale=max((float(r["tolerance_upper"])-float(r["tolerance_lower"]))/2.0,1e-6)
        value=sim.moments[tid]
        loss+=((value-target)/scale)**2
    # Explicitly permitted profile evidence: CES expenditure shares and liquid-wealth quantiles.
    loss+=25.0*sim.moments["AUX_CES_SHARE_MSE"]
    for q in range(10,100,10):
        mv=sim.moments[f"AUX_WEALTH_Q{q}"]
        tv=sim.moments[f"AUX_WEALTH_TARGET_Q{q}"]
        loss+=((mv-tv)/0.15)**2
    return float(loss)

def finite_difference_identification(p,bounds,periods,warmup,seed,settings,step=1e-4):
    """Local identification of the normalized minimum-distance system.

    Rows are scaled by their frozen empirical tolerance (or the explicit auxiliary
    scale used by the objective) and columns by each parameter's admissible range.
    This makes the SVD invariant to arbitrary reporting units and tests the same
    local system that the optimizer is actually trying to identify.
    """
    base=simulate(p,periods,warmup,seed,settings).moments
    targets=calibratable_targets()
    ids=list(targets)+["AUX_CES_SHARE_MSE"]+[f"AUX_WEALTH_Q{q}" for q in range(10,100,10)]
    row_scales=[]
    for tid in ids:
        if tid in targets:
            r=targets[tid]
            row_scales.append(max((float(r["tolerance_upper"])-float(r["tolerance_lower"]))/2.0,1e-6))
        elif tid=="AUX_CES_SHARE_MSE":
            # CES contribution is an already-squared profile error.  Use a stable
            # local scale rather than letting its small reporting unit dominate SVD.
            row_scales.append(max(abs(float(base[tid])),1e-4))
        else:
            row_scales.append(0.15)
    row_scales=np.asarray(row_scales,dtype=float)

    J=np.zeros((len(ids),len(PARAMETER_ORDER)))
    ranges=np.asarray([max(float(hi)-float(lo),1e-12) for lo,hi in bounds],dtype=float)
    for j,name in enumerate(PARAMETER_ORDER):
        lo,hi=bounds[j]
        delta=max((hi-lo)*step,1e-6)
        pp=dict(p); pp[name]=min(hi,p[name]+delta)
        if pp[name]==p[name]: pp[name]=max(lo,p[name]-delta)
        denom=pp[name]-p[name]
        mm=simulate(pp,periods,warmup,seed,settings).moments
        if denom!=0:
            J[:,j]=[(mm[k]-base[k])/denom for k in ids]

    Jn=(J/row_scales[:,None])*ranges[None,:]
    U,s,Vt=np.linalg.svd(Jn,full_matrices=False)
    tol=max(Jn.shape)*np.finfo(float).eps*(s[0] if len(s) else 1.0)
    rank=int(np.sum(s>tol))
    cond=float(np.inf if len(s)==0 or s[-1]<=tol else s[0]/s[-1])
    column_norms=np.linalg.norm(Jn,axis=0)
    null_load=np.zeros(len(PARAMETER_ORDER))
    if rank < len(PARAMETER_ORDER):
        null_load=np.sum(Vt[rank:,:]**2,axis=0)
    rows=[
        {
            "parameter":name,
            "jacobian_column_norm":float(norm),
            "locally_sensitive":bool(norm>1e-10),
            "null_space_loading":float(null_load[i]),
            "identification_scaling":"tolerance_scaled_rows_and_parameter_range_scaled_columns",
        }
        for i,(name,norm) in enumerate(zip(PARAMETER_ORDER,column_norms))
    ]
    return rank,cond,rows

def calibrate(config,smoke=False):
    bounds=[tuple(map(float,config["calibration"]["parameter_bounds"][k])) for k in PARAMETER_ORDER]
    periods=36 if smoke else int(config["simulation"]["periods"])
    warmup=6 if smoke else int(config["simulation"]["warmup_periods"])
    seed=int(config["reproducibility"]["master_seed"])
    result=differential_evolution(
        lambda x:objective(x,bounds,periods,warmup,seed,config["simulation"]),
        bounds=bounds,
        seed=seed,
        maxiter=1 if smoke else int(config["calibration"]["maxiter"]),
        popsize=3 if smoke else int(config["calibration"]["popsize"]),
        polish=False if smoke else bool(config["calibration"]["polish"]),
        tol=float(config["calibration"]["tolerance"]),
        workers=1,
        updating="immediate",
    )
    p=vector_to_parameters(result.x)
    sim=simulate(p,periods,warmup,seed,config["simulation"])
    targets=calibratable_targets()
    rows=[]
    for tid,r in targets.items():
        value=sim.moments[tid]
        lo,hi=float(r["tolerance_lower"]),float(r["tolerance_upper"])
        rows.append({"target_id":tid,"role":"CALIBRATION","empirical_value":r["target_value"],"model_value":value,"tolerance_lower":lo,"tolerance_upper":hi,"status":"PASS" if lo<=value<=hi else "FAIL"})
    rank,cond,id_rows=finite_difference_identification(
        p,bounds,periods,warmup,seed,config["simulation"],
        float(config["calibration"]["identification_step"])
    )
    coverage=calibration_coverage()
    if any(r["accounted"]!="true" for r in coverage):
        missing=[r["target_id"] for r in coverage if r["accounted"]!="true"]
        raise ValueError("Unaccounted calibration targets: "+",".join(missing))
    fit_ids=tuple(sorted(targets))
    return CalibrationResult(
        p,float(result.fun),rows,rank,cond,
        bool(result.success),str(result.message),int(result.nfev),id_rows,
        coverage,fit_ids
    )
