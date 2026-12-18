"""G6 adaptive joint development search. Historical registry is immutable.
Old empirical targets are development data; fresh seeds alone do not recertify.
"""
import argparse,copy,hashlib,json,math,sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from n6_g6_historical_matrix import candidate,canon,ROOT
from n6_g6_certification import decision as certification_decision
from stages.Test3 import calibration as cal
from stages.Test3.test3_model import simulate as baseline,PARAMETER_ORDER
from stages.Test3.test3_model_g5h_measurement import simulate as engine
from stages.Test3.test3_data import io_matrix,target_rows
from stages.Test3.run_test3 import load_config
from stages.Test3.validation import evaluate_validation,evaluate_fidelity
from stages.Test3.adjudication import adjudicate
from stages.Test3.n4_coupled_payment import read_csv,STRUCTURES_FILE,original_network,prepare_networks,scenario,settings_for
from stages.Test3.network_structural_closure import moments_from_payment_matrix
CFG=load_config("remediation_cycle_14","B")
A=np.asarray(io_matrix(),float)
STRUCTURES=read_csv(STRUCTURES_FILE)
BOUNDS=[tuple(map(float,CFG["calibration"]["parameter_bounds"][k])) for k in PARAMETER_ORDER]
TARGETS=cal.calibratable_targets()
def identity(c):
    return hashlib.sha256(canon([c["parameters"],c["network"],c["spec"]]+([c["shock_controls"]] if c.get("shock_controls") else [])).encode()).hexdigest()
@lru_cache(None)
def net(i):return prepare_networks(A,STRUCTURES[i],original_network(A))["reconstructed"]
def run(c,seed,sc,pause,periods=240,reference=False,parameters=None):
    P=net(c["network"]["structure_index"]);w=24
    st=settings_for(CFG["simulation"],P,scenario(sc,A,w))
    if not reference:st.update(c.get("shock_controls",{}))
    p=c["parameters"] if parameters is None else parameters
    if reference:return baseline(p,periods,w,seed,st).moments
    spec=copy.deepcopy(c["spec"]);trace=[]
    spec["g4_controls"].update(pause=pause,pause_month=periods-23,audit_warmup=w,audit_periods=periods)
    spec["g4_trace"]=trace;st["n4_coupling"]["n6_funded_settlement"]=spec
    r=engine(p,periods,w,seed,st);m=r.moments;tail=trace[w:]
    assert len(trace)==periods and m["N6_G4_ACTIVE"]==1
    real=np.array([t["audit_real_value_added_unit_prices"] for t in tail])
    annual=real[:len(real)//12*12].reshape(-1,12).sum(axis=1)
    va=np.array([t["audit_nominal_value_added"] for t in tail])
    if np.any(annual<=0) or np.any(va<=0):raise ValueError("nonpositive realized value added")
    m["PAT007_REAL_GDP_GROWTH_SD"]=float(np.std(100*np.diff(np.log(annual)),ddof=1))
    share=float(np.mean([t["actual_funded_sales"]/v for t,v in zip(tail,va)]))
    for k in ("PAT007_CONSUMPTION_SHARE_WDI_MEAN","PAT007_CONSUMPTION_SHARE_PWT_MEAN"):m[k]=share
    m.update(moments_from_payment_matrix(np.asarray(trace[-1]["audit_settled_payment_values"])))
    assert all(math.isfinite(float(v)) for v in m.values()) and r.diagnostics["finite_state"]
    return m
def economic(m,b,pause):
    residual=max(m[k] for k in ("N6_CASH_DOUBLE_ENTRY_MAX_RESIDUAL","N6_MATERIAL_DOUBLE_ENTRY_MAX_RESIDUAL","N6_G2_ECONOMY_CASH_MAX_RESIDUAL","N6_G5B_MAX_VINTAGE_RESIDUAL","N6_G5B_MAX_FINISHED_GOODS_RESIDUAL"))
    return all([m["N6_G4_MAX_OVERDUE"]<1e-8,m["N6_G4_MIN_MARGIN"]>=-1e-8,m["N6_G4_MIN_CAPITAL_RATIO"]>=.1,m["N6_G2_UNPAID_SOURCE_INCOME_MEAN"]<1e-9,m["N6_G2_UNFULFILLED_HOUSEHOLD_SPENDING_MEAN"]<1e-9,residual<1e-8,m["N6_G5C_WORST_MONTH_OUTPUT"]>1e-9,m["N4_PRODUCTION_MEAN"]>=.9*b["N4_PRODUCTION_MEAN"],m["N4_CONSUMPTION_DELIVERED_MEAN"]>=.9*b["N4_CONSUMPTION_DELIVERED_MEAN"],m["N6_G5B_CREDIT_PAUSE_MONTHS"]==(12 if pause else 0)])
def assess(c,confirm=False,seed_block=0):
    n=24 if confirm else 10
    base=(81000000+seed_block*3000000) if confirm else 71000000
    ms=[];econ=[];stress=[]
    # Standard empirical experiment and matched 240-month stress lanes.
    for j in range(n):
        seed=base+104729*j
        m=run(c,seed,"none",False,120)
        ms.append(m)
        sc=("none","mild","severe","alt_source","no_labor","half_exposure")[j%6];pause=j%2==1
        z=run(c,seed,sc,pause);b=run(c,seed,sc,pause,reference=True)
        econ.append(bool(economic(z,b,pause)));stress.append(z)
    qlo=float(CFG["validation"]["model_interval_lower_quantile"]);qhi=float(CFG["validation"]["model_interval_upper_quantile"])
    val=evaluate_validation(ms[0],ms,qlo,qhi);fid=evaluate_fidelity(ms[0],ms,qlo,qhi)
    calibration={k:float(t["tolerance_lower"])<=float(np.mean([m[k] for m in ms]))<=float(t["tolerance_upper"]) for k,t in TARGETS.items()}
    separate=[r for r in val if r.get("independence_level")=="SEPARATE_SOURCE"]
    passes=sum(r["status"]=="PASS" for r in val)
    # Every gate evaluated; rank calculation uses the same calibration objective.
    old=cal.simulate
    class Result:
        def __init__(self,m):self.moments=m
    cal.simulate=lambda p,periods,warmup,seed,settings:Result(run(c,seed,"none",False,periods,parameters=p))
    try:rank,cond,ident=cal.finite_difference_identification(c["parameters"],BOUNDS,120,24,base,CFG["simulation"],float(CFG["calibration"]["identification_step"]))
    finally:cal.simulate=old
    gates=dict(economic=all(econ),calibration=all(calibration.values()),coverage=all(x["accounted"]=="true" for x in cal.calibration_coverage()),validation=len(val)==49 and passes>=40,separate=bool(separate) and all(r["status"]=="PASS" for r in separate),fidelity=len(fid)==9 and all(r["status"]=="PASS" for r in fid),identification=rank==len(PARAMETER_ORDER))
    score=(sum(econ)/n+sum(calibration.values())/len(calibration)+passes/49+sum(r["status"]=="PASS" for r in separate)/max(len(separate),1)+sum(r["status"]=="PASS" for r in fid)/9+rank/len(PARAMETER_ORDER))/6
    # Inherited adjudicator is used as a diagnostic on consumed development data.
    # T3-01/02 are not claims of a full optimizer or untouched holdout.
    status,checks=adjudicate(CFG,[dict(target_id=k,status="PASS" if v else "FAIL") for k,v in calibration.items()],cal.calibration_coverage(),tuple(TARGETS),val,fid,rank,len(PARAMETER_ORDER),True)
    return dict(candidate=c,id=identity(c),score=float(score),gates=gates,development_pass=bool(all(gates.values()) and status=="PASS"),canonical_adjudication=status,canonical_checks=checks,seeds=[base+104729*j for j in range(n)],validation_pass=passes,rank=rank,calibration=calibration,validation=val,fidelity=fid,identification=ident,economic=econ,moments=ms,stress_moments=stress,confirmation=confirm,scientific_certification=False)
def features(c):
    d={**c["parameters"],"structure":str(c["network"]["structure_index"])}
    for k,v in c["spec"].items():
        if isinstance(v,dict):d.update({"g4_"+a:b for a,b in v.items()})
        else:d[k]=v
    return d
def proposals(reg,history,batch,count):
    rng=np.random.default_rng(20261217+batch)
    seen={r["id"] for r in history}
    pool={}
    for _ in range(max(512,count*64)):
        c=candidate(reg,int(rng.integers(reg["total"])))
        # Explicit exploration beyond anchors within original parameter bounds.
        if rng.random()<.35:
            c=copy.deepcopy(c);c["provenance"]["macro_parameters"]+=":bounded_mutation"
            for k,(lo,hi) in zip(PARAMETER_ORDER,BOUNDS):
                if rng.random()<.4:c["parameters"][k]=float(np.clip(c["parameters"][k]+rng.normal(0,.08*(hi-lo)),lo,hi))
        key=identity(c)
        if key not in seen:pool[key]=c
    pool=list(pool.values())
    if len(history)<16:return pool[:count]
    vector=DictVectorizer(sparse=False)
    x=vector.fit_transform([features(r["candidate"]) for r in history])
    y=np.array([r["score"] for r in history])
    ml=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=2,random_state=20261217,n_jobs=1).fit(x,y)
    xp=vector.transform([features(c) for c in pool])
    pred=np.array([t.predict(xp) for t in ml.estimators_])
    order=np.argsort(-(pred.mean(axis=0)+.5*pred.std(axis=0)))
    random_n=max(1,count//3)
    selected=list(range(random_n))
    selected.extend(int(i) for i in order if i not in selected)
    return [pool[i] for i in selected[:count]]
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--previous",type=Path);p.add_argument("--batch",type=int,default=0);p.add_argument("--count",type=int,default=8);p.add_argument("--soft-seconds",type=int,default=12600);a=p.parse_args()
    reg=json.loads(a.registry.read_text());a.out.mkdir(parents=True,exist_ok=True)
    history=[];verified=[]
    if a.previous:
        history=[json.loads(x) for x in (a.previous/"history.jsonl").read_text().splitlines()]
        verified=[json.loads(x) for x in (a.previous/"confirmation.jsonl").read_text().splitlines()]
    hp=a.out/"history.jsonl";vp=a.out/"confirmation.jsonl"
    def persist():
        for path,data in ((hp,history),(vp,verified)):
            temp=path.with_suffix(".tmp");temp.write_text("".join(canon(r)+"\n" for r in data));temp.replace(path)
    persist();start=time.monotonic()
    def pending():return [r for r in history if r["development_pass"] and r["id"] not in {v["id"] for v in verified}]
    def successes():return sum(r["development_pass"] for r in verified)
    # Stage-local confirmation only; external scientific certification remains separate.
    def certified():return certification_decision(history,verified)["certified"]
    def evaluate(c,confirm=False):
        try:return assess(c,confirm,len(verified) if confirm else 0)
        except Exception as e:
            return dict(candidate=c,id=identity(c),score=0.,development_pass=False,error=repr(e),confirmation=confirm,scientific_certification=False)
    # Preserve an open seven-candidate confirmation round across checkpoints.
    queue_path=a.out/"queue.json"
    queue=json.loads((a.previous/"queue.json").read_text()) if a.previous and (a.previous/"queue.json").exists() else []
    def save_queue():
        tmp=queue_path.with_suffix(".tmp");tmp.write_text(canon(queue));tmp.replace(queue_path)
    def room():return time.monotonic()-start < a.soft_seconds-3600
    if not queue and len(pending())>=7:queue=[r["id"] for r in pending()[:7]]
    save_queue()
    if not queue:
        for c in proposals(reg,history,a.batch,a.count):
            if len(pending())>=7 or certified()>=3 or not room():break
            history.append(evaluate(c));persist()
        if len(pending())>=7:queue=[r["id"] for r in pending()[:7]];save_queue()
    for key in list(queue):
        if not room():break
        if key not in {v["id"] for v in verified}:
            row=next(r for r in history if r["id"]==key)
            verified.append(evaluate(row["candidate"],True));persist()
        queue.remove(key);save_queue()
    verdict=dict(batch=a.batch,evaluated=len(history),development_successes=sum(r["development_pass"] for r in history),pending_confirmation=len(pending()),fresh_seed_passes=successes(),certified=certified(),stop_discovery=certified()>=3,scientific_certification=False,requires_new_empirical_lockbox=True,requires_frozen_Q1_Q4_and_measurement_equivalence=True,certification_scope="provisional existing gates and fresh seeds",certification=certification_decision(history,verified),ml_used=len(history)>=16,errors=sum("error" in r for r in history+verified),scope="joint development search and fresh-seed checks; not final certification")
    (a.out/"verdict.json").write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict),flush=True)
if __name__=="__main__":main()
