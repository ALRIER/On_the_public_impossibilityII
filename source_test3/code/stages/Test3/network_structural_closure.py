from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
REGISTRY=ROOT/"apendixes/data/processed/test3_global_target_registry.csv"

TARGETS=[
    "PAT008_PAYMENT_POSITIVE_PAIR_DENSITY",
    "PAT008_PAYMENT_PAIR_VALUE_HHI",
    "PAT008_PAYMENT_SUPPLIER_VALUE_HHI_MEDIAN",
    "PAT008_PAYMENT_SUPPLIER_VALUE_HHI_Q90",
    "PAT008_PAYMENT_TOP_SUPPLIER_VALUE_SHARE_MEDIAN",
    "PAT008_PAYMENT_TOP_SUPPLIER_VALUE_SHARE_Q90",
]

# Semantic ranges are private. Public designs live only on the unit cube Z001..Z006.
CONTROL_RANGES={
    "indirect_support_quantile": (0.00,0.99),
    "indirect_mass_share": (0.00,1.50),
    "pair_value_exponent": (0.50,3.00),
    "tail_activation_quantile": (0.50,0.95),
    "tail_power": (1.00,5.00),
    "buyer_heterogeneity_strength": (0.00,2.00),
}
CONTROL_NAMES=list(CONTROL_RANGES)

def decode_unit(z):
    out={}
    for name,u in zip(CONTROL_NAMES,z):
        lo,hi=CONTROL_RANGES[name]
        out[name]=lo+float(u)*(hi-lo)
    return out

@lru_cache(maxsize=1)
def target_intervals():
    rows=list(csv.DictReader(REGISTRY.open(encoding="utf-8")))
    by={r["target_id"]:r for r in rows if r["target_id"] in TARGETS}
    if set(by)!=set(TARGETS):
        missing=sorted(set(TARGETS)-set(by))
        raise RuntimeError(f"Missing PAT008 targets: {missing}")
    return {
        t:(float(by[t]["target_value"]),float(by[t]["tolerance_lower"]),float(by[t]["tolerance_upper"]))
        for t in TARGETS
    }

def payment_matrix_from_controls(A, controls):
    Apos=np.maximum(np.asarray(A,dtype=float),0.0)
    second=Apos@Apos

    positive=second[second>0.0]
    q=float(controls["indirect_support_quantile"])
    threshold=float(np.quantile(positive,q)) if len(positive) else np.inf
    support=(second>0.0)&(second>=threshold)

    mass=float(controls["indirect_mass_share"])
    network=Apos.copy()
    for j in range(Apos.shape[1]):
        direct_total=float(Apos[:,j].sum())
        raw=np.where(support[:,j],second[:,j],0.0)
        rs=float(raw.sum())
        if rs>0.0 and direct_total>0.0 and mass>0.0:
            network[:,j]+=raw*((mass*direct_total)/rs)

    rho=float(controls["pair_value_exponent"])
    P=np.where(network>0.0,network**rho,0.0)

    direct_hhi=[]
    for j in range(Apos.shape[1]):
        col=Apos[:,j]
        s=float(col.sum())
        direct_hhi.append(float(np.sum((col/s)**2)) if s>0 else 0.0)
    positive_hhi=np.array([x for x in direct_hhi if x>0.0],dtype=float)
    hmed=max(float(np.median(positive_hhi)),1e-12) if len(positive_hhi) else 1.0
    tq=float(controls["tail_activation_quantile"])
    cutoff=float(np.quantile(positive_hhi,tq)) if len(positive_hhi) else np.inf
    tail_power=float(controls["tail_power"])
    hetero=float(controls["buyer_heterogeneity_strength"])

    for j,hhi in enumerate(direct_hhi):
        col=P[:,j]
        total=float(col.sum())
        if total<=0.0 or hhi<=0.0:
            continue
        ratio=max(hhi/hmed,1e-12)
        local=1.0+hetero*(np.sqrt(ratio)-1.0)
        local=float(np.clip(local,0.35,3.5))
        if hhi>=cutoff:
            local*=tail_power
        transformed=np.where(col>0.0,col**local,0.0)
        s=float(transformed.sum())
        if s>0.0:
            P[:,j]=transformed*(total/s)
    return P

def moments_from_payment_matrix(P):
    P=np.asarray(P,dtype=float)
    pos=P>0.0
    total=max(float(P.sum()),1e-15)
    shares=P.ravel()/total
    pair_hhi=float(np.sum(shares**2))
    supplier_hhi=[]
    top=[]
    for j in range(P.shape[1]):
        col=P[:,j]
        s=float(col.sum())
        if s<=0.0:
            continue
        p=col/s
        supplier_hhi.append(float(np.sum(p*p)))
        top.append(float(np.max(p)))
    if not supplier_hhi:
        raise ValueError('Undefined payment concentration: no positive settled buyer flows')
    return {
        TARGETS[0]:float(np.mean(pos)),
        TARGETS[1]:pair_hhi,
        TARGETS[2]:float(np.median(supplier_hhi)),
        TARGETS[3]:float(np.quantile(supplier_hhi,0.90)),
        TARGETS[4]:float(np.median(top)),
        TARGETS[5]:float(np.quantile(top,0.90)),
    }

def evaluate(A,z):
    controls=decode_unit(z)
    P=payment_matrix_from_controls(A,controls)
    vals=moments_from_payment_matrix(P)
    intervals=target_intervals()

    rows=[]
    gaps=[]
    center_dist=[]
    for t in TARGETS:
        value=float(vals[t])
        empirical,lo,hi=intervals[t]
        passed=(lo<=value<=hi)
        half=max((hi-lo)/2.0,1e-12)
        if value<lo:
            gap=(lo-value)/half
        elif value>hi:
            gap=(value-hi)/half
        else:
            gap=0.0
        gaps.append(gap)
        center_dist.append(abs(value-empirical)/half)
        rows.append((t,value,passed,gap))
    return controls,rows,{
        "pass_count":sum(int(x[2]) for x in rows),
        "max_gap":float(max(gaps)),
        "sum_gap":float(sum(gaps)),
        "center_distance":float(sum(center_dist)),
    }
