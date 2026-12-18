"""G6b target-specific acquisition; historical thresholds and assessment unchanged."""
import copy,itertools
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from n6_g6_adaptive_search import candidate,identity,features,BOUNDS,PARAMETER_ORDER,CFG,STRUCTURES
TARGETS=("PAT008_PAYMENT_POSITIVE_PAIR_DENSITY","PAT008_PAYMENT_SUPPLIER_VALUE_HHI_Q90","PAT008_PAYMENT_TOP_SUPPLIER_VALUE_SHARE_Q90","PAT009_PRODUCTIVITY_INNOVATION_Q95","PAT009_BICS_SHORTAGE_Q90","PAT009_SECTOR_DISPERSION_Q90","PAT009_CORR_DEMAND__LABOR_AVAILABILITY")
SHOCK_KEYS=("shock_block_months","shock_covariance_recolor","latent_factor_shocks","productivity_regime_moment_preserving","productivity_regime_only","bics_dispersion_regime_only","regime_block_sampling")
def gap(row):
    if row.get("status")=="NOT_IMPLEMENTED":return 10.
    lo,hi=float(row["tolerance_lower"]),float(row["tolerance_upper"])
    scale=max(hi-lo,1e-9)
    if row.get("acceptance_rule")=="model_95pct_interval_overlaps_empirical_95pct_interval":
        d=max(lo-float(row["model_interval_upper"]),float(row["model_interval_lower"])-hi,0.)
    else:
        m=float(row["model_value"]);d=max(lo-m,m-hi,0.)
    return min(d/scale,10.)
def labels(r):
    rows={x["target_id"]:x for x in r["validation"]}
    return [sum(r["economic"])/len(r["economic"]),sum(r["calibration"].values())/len(r["calibration"]),r["rank"]/10,r["validation_pass"]/49]+[-gap(rows[k]) for k in TARGETS]
def feat(c):
    d=features(c)
    d.setdefault("g4_rail_policy","legacy");d.setdefault("g4_rail_support_fraction",1.)
    d.update({"shock_"+k:c.get("shock_controls",{}).get(k,CFG["simulation"].get(k,24 if k=="shock_block_months" else False)) for k in SHOCK_KEYS})
    return d
def proposals(reg,history,batch,count=20):
    assert count>=14
    rng=np.random.default_rng(20261218+batch)
    h=[r for r in history if not r.get("error") and len(r.get("validation",[]))==49]
    stable=[r for r in h if r["gates"]["economic"]]
    parents=sorted(stable or h,key=lambda r:(sum(r["calibration"].values()),r["validation_pass"],r["rank"]),reverse=True)[:64]
    seen={r["id"] for r in history};pool={}
    for i in range(max(1024,count*100)):
        if parents and i%4:
            c=copy.deepcopy(parents[int(rng.integers(len(parents)))]["candidate"])
            if i%3==0:
                j=int(rng.integers(len(STRUCTURES)))
                c["network"]={"structure_index":j,"structure_id":STRUCTURES[j]["STRUCTURE_ID"]}
            if i%3==1:
                for k,(lo,hi) in zip(PARAMETER_ORDER,BOUNDS):
                    if rng.random()<.3:c["parameters"][k]=float(np.clip(c["parameters"][k]+rng.normal(0,.05*(hi-lo)),lo,hi))
            if i%3==2:
                other=candidate(reg,int(rng.integers(reg["total"])))
                # Recombine one historically executed control, not an entire viable parent.
                k=str(rng.choice(["inventory_release","procurement_floor","wage_unit","payroll_mode","repayment_origin"]))
                c["spec"]["g4_controls"][k]=other["spec"]["g4_controls"][k]
        else:c=candidate(reg,int(rng.integers(reg["total"])))
        if i%2==0:
            c["spec"]["g4_controls"].update(rail_policy="restricted",rail_support_fraction=float(rng.choice([0.,.25,.5,.75,1.])))
        c["shock_controls"]={k:bool(rng.integers(2)) for k in SHOCK_KEYS if k!="shock_block_months"}
        c["shock_controls"]["shock_block_months"]=int(rng.choice([3,6,12,24,36]))
        # Recoloring and factor projection are distinct experimental arms.
        if c["shock_controls"]["shock_covariance_recolor"]:c["shock_controls"]["latent_factor_shocks"]=False
        key=identity(c)
        if key not in seen:pool[key]=c
    pool=list(pool.values())
    if len(h)<16:return pool[:count]
    v=DictVectorizer(sparse=False);x=v.fit_transform([feat(r["candidate"]) for r in h]);xp=v.transform([feat(c) for c in pool])
    y=np.asarray([labels(r) for r in h])
    ml=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=2,random_state=20261218,n_jobs=1).fit(x,y)
    pred=np.asarray([t.predict(xp) for t in ml.estimators_]);mu=pred.mean(0);sd=pred.std(0)
    selected=[]
    def take(order,n):
        if n<=0:return
        for i in order:
            if int(i) not in selected:selected.append(int(i));n-=1
            if n==0:break
    # Four unconditional exploration slots; one dedicated slot per bottleneck.
    take(range(len(pool)),4)
    for j in range(4,11):
        take(np.argsort(-(mu[:,j]+.5*sd[:,j]+.25*mu[:,0])),1)
    # Protect viable economics and calibration, then seek balanced target gaps.
    take(np.argsort(-(mu[:,0]+.5*mu[:,1]+.25*mu[:,2])),3)
    worst=np.min(mu[:,4:],axis=1)
    take(np.argsort(-(worst+.25*mu[:,0]+.1*mu[:,3]+.25*sd[:,4:].mean(1))),count-len(selected))
    assert len(selected)==count and len({identity(pool[i]) for i in selected})==count
    return [pool[i] for i in selected]
def audit(history):
    return {"evaluated":len(history),"economic":sum(r.get("gates",{}).get("economic",False) for r in history),"economic_calibration":sum(r.get("gates",{}).get("economic",False) and r.get("gates",{}).get("calibration",False) for r in history),"targets":{k:{"pass":sum(any(x["target_id"]==k and x["status"]=="PASS" for x in r.get("validation",[])) for r in history),"best_gap":min((gap(x) for r in history for x in r.get("validation",[]) if x["target_id"]==k),default=None)} for k in TARGETS}}

def pilot(history):
    stable=[r for r in history if r.get("gates",{}).get("economic") and r.get("candidate",{}).get("spec",{}).get("g4_controls",{}).get("bank_rail")]
    stable.sort(key=lambda r:(sum(r["calibration"].values()),r["validation_pass"],r["rank"]),reverse=True)
    assert len(stable)>=2
    tasks=[]
    for parent in stable[:2]:
        for arm in range(10):
            c=copy.deepcopy(parent["candidate"])
            if 1<=arm<=5:
                c["spec"]["g4_controls"].update(rail_policy="restricted",rail_support_fraction=[0.,.25,.5,.75,1.][arm-1])
            if arm==6:c["shock_controls"]={"shock_covariance_recolor":True,"latent_factor_shocks":False}
            if arm==7:c["shock_controls"]={"productivity_regime_moment_preserving":True}
            if arm==8:c["shock_controls"]={"bics_dispersion_regime_only":True}
            if arm==9:
                c["spec"]["g4_controls"].update(rail_policy="restricted",rail_support_fraction=.75)
                c["shock_controls"]={"shock_covariance_recolor":True,"latent_factor_shocks":False,"productivity_regime_moment_preserving":True,"bics_dispersion_regime_only":True}
            tasks.append(dict(candidate=c,id=identity(c),confirm=False,seed_block=0,parent_id=parent["id"],arm=arm))
    return tasks
