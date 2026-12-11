from __future__ import annotations
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np

SHOCK_CALIBRATION_CUTOFF = "2021-12-31"
BICS_CALIBRATION_CUTOFF = "2025-12-31"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED = PROJECT_ROOT / "apendixes" / "data" / "processed"

def read_csv(name: str) -> list[dict[str,str]]:
    with (PROCESSED/name).open("r",encoding="utf-8",newline="") as h:
        return list(csv.DictReader(h))

def target_rows(role: str) -> list[dict[str,str]]:
    rows=read_csv("test3_global_target_registry.csv")
    out=[r for r in rows if r["evidence_role"]==role]
    if role=="CALIBRATION" and any(r["parameter_fit_allowed"]!="true" for r in out):
        raise ValueError("Calibration registry contains a fitting-disabled row.")
    if role!="CALIBRATION" and any(r["parameter_fit_allowed"]=="true" for r in out):
        raise ValueError("Non-calibration evidence is enabled for fitting.")
    return out

def assert_no_validation_leakage() -> tuple[str,...]:
    """Runtime guard across objective targets, direct parameter evidence and fit-enabled profiles."""
    all_targets=read_csv("test3_global_target_registry.csv")
    forbidden={r["target_id"] for r in all_targets if r["evidence_role"]!="CALIBRATION"}
    leaks=[]

    for r in read_csv("test3_parameter_registry.csv"):
        if r.get("validation_evidence_used","").lower()=="true":
            leaks.append(f"parameter_registry:{r.get('parameter_name','unknown')}:validation_evidence_used")
        evidence=str(r.get("calibration_evidence",""))
        tokens={x.strip() for x in evidence.replace(" plus ",";").split(";") if x.strip()}
        hit=forbidden.intersection(tokens)
        if hit:
            leaks.append(f"parameter_registry:{r.get('parameter_name','unknown')}:{','.join(sorted(hit))}")

    for name in [
        "test3_household_profiles.csv","test3_firm_profiles.csv",
        "test3_labor_profiles.csv","test3_temporal_profile.csv",
    ]:
        for i,r in enumerate(read_csv(name),start=2):
            if r.get("direct_parameter_fit_allowed")=="true" and r.get("evidence_role") in {
                "RESERVED_VALIDATION_EVIDENCE","TARGET_CONSTRUCTION_ONLY"
            }:
                leaks.append(f"{name}:row{i}:reserved_profile_enabled_for_fit")

    if leaks:
        raise ValueError("Validation leakage detected at runtime: "+" | ".join(leaks))
    return tuple()

def _dated_rows(channel: str, cutoff: str | None = None, after: bool = False) -> list[dict[str,str]]:
    rows=[r for r in read_csv("test3_shock_series.csv") if r["channel"]==channel and r.get("date")]
    rows=sorted(rows,key=lambda r:r["date"])
    if cutoff is None:
        return rows
    return [r for r in rows if (r["date"]>cutoff if after else r["date"]<=cutoff)]

def _fit_ar1_from_growth(channel: str, cutoff: str = SHOCK_CALIBRATION_CUTOFF) -> tuple[float,float,float,dict[str,float]]:
    rows=_dated_rows(channel,cutoff)
    dates=[]; growth=[]
    for r in rows:
        try: g=float(r.get("transformed_growth",""))
        except (TypeError,ValueError): g=np.nan
        dates.append(r["date"]); growth.append(g)
    g=np.asarray(growth,dtype=float)
    xs=[]; ys=[]; ydates=[]
    for i in range(1,len(rows)):
        if np.isfinite(g[i-1]) and np.isfinite(g[i]):
            xs.append(g[i-1]); ys.append(g[i]); ydates.append(dates[i])
    if len(xs)<12:
        raise ValueError(f"Insufficient calibration growth history for {channel}")
    design=np.column_stack([np.ones(len(xs)),np.asarray(xs)])
    intercept,phi=np.linalg.lstsq(design,np.asarray(ys),rcond=None)[0]
    resid=np.asarray(ys)-(intercept+phi*np.asarray(xs))
    return float(intercept),float(phi),float(np.std(resid,ddof=1)),dict(zip(ydates,map(float,resid)))

def calibration_shock_parameters() -> dict[str,float]:
    mapping={
        "demand":"final_demand",
        "input_cost":"external_price_cost",
        "production_supply":"real_supply_production",
        "services_supply":"real_supply_services",
        "labor_availability":"labor_availability",
        "productivity":"productivity",
    }
    out={}
    for channel,prefix in mapping.items():
        _,phi,sd,_=_fit_ar1_from_growth(channel)
        out[f"{prefix}_ar1_phi"]=phi
        out[f"{prefix}_innovation_sd"]=sd
    bics=np.asarray([float(r["level"]) for r in _dated_rows("supply_chain_shortage",BICS_CALIBRATION_CUTOFF)],dtype=float)
    if len(bics)<4:
        raise ValueError("Insufficient BICS calibration history")
    out["supply_shortage_mean"]=float(np.mean(bics))
    out["supply_shortage_lag1"]=float(np.corrcoef(bics[:-1],bics[1:])[0,1]) if len(bics)>2 else 0.0
    disp=np.asarray([float(r["level"]) for r in _dated_rows("cross_sector_growth_dispersion",SHOCK_CALIBRATION_CUTOFF)],dtype=float)
    if len(disp)<12:
        raise ValueError("Insufficient dispersion calibration history")
    out["sector_supply_dispersion_mean"]=float(np.mean(disp))
    return out

@lru_cache(maxsize=1)
def calibration_closure_parameters() -> dict[str,float]:
    """Direct aggregate closures identified only from calibration-role evidence."""
    rows={r["target_id"]:r for r in target_rows("CALIBRATION")}
    c_share=float(rows["PAT007_CONSUMPTION_SHARE_WDI_MEAN"]["target_value"])
    if not 0.0 < c_share < 1.0:
        raise ValueError("Calibration consumption-share anchor must lie in (0,1).")
    uv=float(rows["P2_LABOR_UNEMPLOYED_PER_VACANCY_RECENT_MEAN"]["target_value"])
    if uv <= 0:
        raise ValueError("Calibration U/V anchor must be positive.")
    qhaz=float(rows["P2_LABOR_U_TO_E_HAZARD_RECENT_MEAN"]["target_value"])
    mhaz=1.0-(1.0-qhaz)**(1.0/3.0)
    low_entry=float(rows["P2_HH_LOW_INCOME_ENTRY_MEAN"]["target_value"])
    return {
        "consumption_share_anchor":c_share,
        "nonhousehold_to_consumption_ratio":(1.0-c_share)/c_share,
        "labor_uv_anchor":uv,
        "labor_monthly_hazard_anchor":mhaz,
        "low_income_entry_anchor":low_entry,
    }

@lru_cache(maxsize=1)
def direct_parameters() -> dict[str,float]:
    out={}
    for r in read_csv("test3_parameter_registry.csv"):
        if r["estimation_status"]=="DIRECTLY_IDENTIFIED_FROZEN" and r["estimate"]:
            out[r["parameter_name"]]=float(r["estimate"])
    out.update(calibration_shock_parameters())
    out.update(calibration_closure_parameters())
    return out

@lru_cache(maxsize=1)
def taste_weights() -> dict[str,dict[str,float]]:
    out={}
    for r in read_csv("test3_taste_weights.csv"):
        out.setdefault(r["income_group"],{})[r["category_code"]]=float(r["beta_weight"])
    return out

@lru_cache(maxsize=1)
def wealth_quantiles() -> np.ndarray:
    rows=read_csv("test3_wealth_template.csv")
    return np.asarray([float(r["value_gbp"]) for r in rows],dtype=float)

@lru_cache(maxsize=1)
def io_matrix() -> np.ndarray:
    rows=read_csv("test3_network_coefficients.csv")
    sectors=sorted({r["input_sector_code"] for r in rows}|{r["output_sector_code"] for r in rows})
    idx={s:i for i,s in enumerate(sectors)}
    A=np.zeros((len(sectors),len(sectors)),dtype=float)
    for r in rows:
        A[idx[r["input_sector_code"]],idx[r["output_sector_code"]]]=float(r["direct_requirement_coefficient"])
    return A

@lru_cache(maxsize=1)
def shock_history() -> dict[str,np.ndarray]:
    by={}
    for channel in ["demand","input_cost","production_supply","services_supply","labor_availability","productivity"]:
        _,_,_,resid=_fit_ar1_from_growth(channel)
        by[channel]=np.asarray(list(resid.values()),dtype=float)
    bics=[float(r["level"]) for r in _dated_rows("supply_chain_shortage",BICS_CALIBRATION_CUTOFF)]
    disp=[float(r["level"]) for r in _dated_rows("cross_sector_growth_dispersion",SHOCK_CALIBRATION_CUTOFF)]
    by["supply_chain_shortage"]=np.asarray(bics,dtype=float)
    by["cross_sector_growth_dispersion"]=np.asarray(disp,dtype=float)
    return by

@lru_cache(maxsize=1)
def aligned_monthly_shocks() -> tuple[list[str],np.ndarray]:
    channels=["demand","input_cost","production_supply","services_supply","labor_availability"]
    tables={}
    for channel in channels:
        _,_,_,resid=_fit_ar1_from_growth(channel)
        tables[channel]=resid
    dates=sorted(set.intersection(*(set(tables[c]) for c in channels)))
    matrix=np.asarray([[tables[c][d] for c in channels] for d in dates],dtype=float)
    if matrix.ndim!=2 or matrix.shape[1]!=len(channels) or len(matrix)<12:
        raise ValueError("Unable to construct leakage-safe aligned monthly shock matrix.")
    return channels,matrix

@lru_cache(maxsize=1)
def labor_context() -> dict[str,float]:
    rows=read_csv("test3_labor_profiles.csv")
    out={}
    for r in rows:
        if r["profile"]=="labor_capacity_group":
            g=r["group"]
            out[f"{g}_weight"]=float(r["weight"])
            out[f"{g}_weekly_hours"]=float(r["weekly_hours_recent_mean"])
    return out

@lru_cache(maxsize=1)
def macro_context() -> dict[str,float]:
    out={}
    for r in read_csv("test3_macro_context.csv"):
        try: out[r["context_id"]]=float(r["value"])
        except ValueError: pass
    return out


@lru_cache(maxsize=1)
def temporal_phase_profile() -> tuple[np.ndarray,np.ndarray]:
    rows=read_csv("test3_temporal_profile.csv")
    phases=np.asarray([float(r["phase_midpoint"]) for r in rows],dtype=float)
    probs=np.asarray([float(r["normalized_phase_probability"]) for r in rows],dtype=float)
    if len(phases)!=144 or len(probs)!=144:
        raise ValueError("Test3 temporal phase profile must contain exactly 144 ten-minute bins.")
    if not np.isfinite(phases).all() or not np.isfinite(probs).all() or np.any(probs<0):
        raise ValueError("Invalid Test3 temporal phase profile.")
    total=float(probs.sum())
    if abs(total-1.0)>1e-10:
        raise ValueError(f"Temporal phase probabilities sum to {total}, expected 1.")
    return phases,probs


def _holdout_residuals(channel: str) -> dict[str,float]:
    intercept,phi,_,_= _fit_ar1_from_growth(channel)
    rows=_dated_rows(channel)
    growth={}
    for r in rows:
        try: growth[r["date"]]=float(r.get("transformed_growth",""))
        except (TypeError,ValueError): pass
    dates=sorted(growth)
    out={}
    for i in range(1,len(dates)):
        d0,d1=dates[i-1],dates[i]
        if d1<=SHOCK_CALIBRATION_CUTOFF:
            continue
        x,y=growth[d0],growth[d1]
        if np.isfinite(x) and np.isfinite(y):
            out[d1]=float(y-(intercept+phi*x))
    return out

def _bootstrap_interval(values: np.ndarray, statistic, block: int, seed: int, reps: int = 600) -> tuple[float,float]:
    x=np.asarray(values,dtype=float)
    x=x[np.isfinite(x)]
    if len(x)<3:
        v=float(statistic(x))
        return v,v
    rng=np.random.default_rng(seed)
    block=max(1,min(block,len(x)))
    draws=[]
    for _ in range(reps):
        starts=rng.integers(0,len(x),size=int(np.ceil(len(x)/block)))
        sample=np.concatenate([x[(np.arange(s,s+block)%len(x)).astype(int)] for s in starts])[:len(x)]
        v=float(statistic(sample))
        if np.isfinite(v): draws.append(v)
    if not draws:
        v=float(statistic(x)); return v,v
    return float(np.quantile(draws,0.025)),float(np.quantile(draws,0.975))

@lru_cache(maxsize=1)
def shock_holdout_targets() -> dict[str,tuple[float,float,float]]:
    out={}
    prefix={
        "demand":"DEMAND","input_cost":"INPUT_COST","production_supply":"PRODUCTION_SUPPLY",
        "services_supply":"SERVICES_SUPPLY","labor_availability":"LABOR_AVAILABILITY","productivity":"PRODUCTIVITY",
    }
    for j,(channel,pfx) in enumerate(prefix.items()):
        vals=np.asarray(list(_holdout_residuals(channel).values()),dtype=float)
        if len(vals)<4:
            raise ValueError(f"Insufficient post-cutoff holdout residuals for {channel}")
        sd=max(float(np.std(vals,ddof=1)),1e-12)
        stats={
            f"PAT009_{pfx}_INNOVATION_Q05":lambda z: float(np.quantile(z,0.05)),
            f"PAT009_{pfx}_INNOVATION_Q95":lambda z: float(np.quantile(z,0.95)),
            f"PAT009_{pfx}_INNOVATION_ABS_Q95_OVER_SD":lambda z: float(np.quantile(np.abs(z),0.95)/max(np.std(z,ddof=1),1e-12)),
        }
        block=4 if channel=="productivity" else 12
        for k,(tid,stat) in enumerate(stats.items()):
            v=float(stat(vals)); lo,hi=_bootstrap_interval(vals,stat,block,9100+j*20+k)
            out[tid]=(v,lo,hi)

    monthly=["demand","input_cost","production_supply","services_supply","labor_availability"]
    tables={c:_holdout_residuals(c) for c in monthly}
    pfx={k:prefix[k] for k in monthly}
    pairs=[
        ("demand","input_cost"),("demand","production_supply"),("demand","services_supply"),("demand","labor_availability"),
        ("input_cost","production_supply"),("input_cost","services_supply"),("input_cost","labor_availability"),
        ("production_supply","services_supply"),("production_supply","labor_availability"),("services_supply","labor_availability"),
    ]
    for a,b in pairs:
        dates=sorted(set(tables[a]).intersection(tables[b]))
        xa=np.asarray([tables[a][d] for d in dates],dtype=float)
        xb=np.asarray([tables[b][d] for d in dates],dtype=float)
        if len(xa)<4: raise ValueError(f"Insufficient correlation holdout overlap: {a}/{b}")
        r=float(np.corrcoef(xa,xb)[0,1])
        if len(xa)>3 and abs(r)<1:
            z=np.arctanh(np.clip(r,-0.999999,0.999999)); se=1/np.sqrt(len(xa)-3)
            lo,hi=np.tanh([z-1.96*se,z+1.96*se])
        else: lo=hi=r
        out[f"PAT009_CORR_{pfx[a]}__{pfx[b]}"]=(r,float(lo),float(hi))

    bics=np.asarray([float(r["level"]) for r in _dated_rows("supply_chain_shortage",BICS_CALIBRATION_CUTOFF,after=True)],dtype=float)
    if len(bics)<4: raise ValueError("Insufficient BICS temporal holdout")
    for k,(tid,stat) in enumerate({
        "PAT009_BICS_SHORTAGE_STANDARD_DEVIATION":lambda z: float(np.std(z,ddof=1)),
        "PAT009_BICS_SHORTAGE_Q90":lambda z: float(np.quantile(z,0.90)),
    }.items()):
        v=float(stat(bics)); lo,hi=_bootstrap_interval(bics,stat,2,9500+k)
        out[tid]=(v,lo,hi)

    disp=np.asarray([float(r["level"]) for r in _dated_rows("cross_sector_growth_dispersion",SHOCK_CALIBRATION_CUTOFF,after=True)],dtype=float)
    if len(disp)<12: raise ValueError("Insufficient dispersion temporal holdout")
    stat=lambda z: float(np.quantile(z,0.90))
    v=float(stat(disp)); lo,hi=_bootstrap_interval(disp,stat,12,9600)
    out["PAT009_SECTOR_DISPERSION_Q90"]=(v,lo,hi)
    return out
