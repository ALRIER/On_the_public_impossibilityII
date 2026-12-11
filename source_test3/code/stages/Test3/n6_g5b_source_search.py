"""G5b: search full executable Test3 source, not the public G3 proxy.
Development candidates are a finite mixed-radix lattice seeded by G2l-v2.
The published source snapshot is immutable; all interventions are opt-in.
"""
from __future__ import annotations
import argparse,csv,gzip,hashlib,itertools,json,math,sys,traceback,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"code/stages/Test3")]
from stages.Test3.test3_model import simulate,PARAMETER_ORDER
from stages.Test3.test3_model_g5b_search import simulate as enhanced
from stages.Test3.test3_data import io_matrix,assert_no_validation_leakage
from stages.Test3.run_test3 import load_config
from n4_coupled_payment import read_csv,ANCHORS_FILE,STRUCTURES_FILE,original_network,prepare_networks,scenario,settings_for
from network_structural_closure import moments_from_payment_matrix,target_intervals
AXES={
 "gross_weight":(0.,.5,1.),
 "reference_blend":(0.,.5,1.),
 "capacity_alignment":(0.,1.),
 "price_mode":("legacy","bounded","partial","unit_cost"),
 "payroll_mode":("source","planned","value_added"),
 "initial_input_buffer_months":(1.5,3.,6.),
 "initial_cash_months":(.35,2.,6.),
 "credit_multiplier":(.5,1.,2.),
 "reserve_input_months":(0.,.5,1.),
 "funded_wealth_feedback":(False,True),
 "repayment_origin":("received_any","received_opening"),
 "price_cap":(1.5,2.5,4.)
}
# Each priority profile is a real lattice point, not an extra duplicate.
FOCUS=(
 (1.,0.,0.,"unit_cost","planned",1.5,6.,1.,.5,True,"received_any",2.5),
 (1.,1.,1.,"bounded","value_added",3.,2.,1.,.5,True,"received_any",2.5),
 (1.,1.,1.,"partial","planned",3.,6.,2.,.5,True,"received_any",4.),
 (.5,.5,1.,"bounded","planned",3.,2.,1.,1.,True,"received_opening",2.5),
)
DEVELOPMENT=((0,"reconstructed_00","none",18122026,False),(4,"reconstructed_31","severe",19122026,True))
def read_seeds(path):
    with open(path,newline="") as f:rows=list(csv.DictReader(f))
    seeds=sorted([r for r in rows if r["stage"]=="fresh" and r["strict_pass"]=="1" and float(r["refi_fraction"])==0.],key=lambda r:r["id"])
    assert len(seeds)==54 and len({r["id"] for r in seeds})==54
    return seeds
def encode(seed,values):
    i=seed
    for k,v in zip(AXES,values):i=i*len(AXES[k])+AXES[k].index(v)
    return i
def decode(i,seeds):
    vals={}
    for k,opts in reversed(list(AXES.items())):i,j=divmod(i,len(opts));vals[k]=opts[j]
    return seeds[i],vals
def ordered_ids(seeds,start,count):
    total=len(seeds)*math.prod(map(len,AXES.values()))
    priority=[encode(j,p) for p in FOCUS for j in range(len(seeds))]
    assert len(set(priority))==len(priority)
    assert 0<=start<=total and 0<=count<=total-start
    # An affine permutation covers the entire finite lattice without replacement.
    # Priority points are moved to the front and skipped in their old locations.
    a=104729
    while math.gcd(a,total)!=1:a+=2
    b=61013%total;inv=pow(a,-1,total)
    excluded=sorted(((x-b)*inv)%total for x in priority)
    for rank in range(start,start+count):
        if rank<len(priority):yield rank,priority[rank];continue
        j=rank-len(priority)
        for hole in excluded:
            if hole<=j:j+=1
            else:break
        yield rank,(a*j+b)%total
def controls(base,v,pause,periods):
    f=lambda k:float(base[k])
    return dict(integration_mode="active",source_cashflow_mode="g4_enhanced",
      initial_input_buffer_months=v["initial_input_buffer_months"],initial_cash_months=v["initial_cash_months"],
      cumulative_credit_months=f("credit_limit")*v["credit_multiplier"],payment_headroom=.6,route_policy="direct",
      reserve_input_months=v["reserve_input_months"],initial_household_cash=12.,
      gross_weight=v["gross_weight"],reference_blend=v["reference_blend"],capacity_alignment=v["capacity_alignment"],
      price_mode=v["price_mode"],price_cap=v["price_cap"],funded_wealth_feedback=v["funded_wealth_feedback"],
      g4_controls=dict(capital=f("capital")*104/4,repay_fraction=f("surplus_repay_fraction"),reserve_ratio=f("reserve_ratio"),
         prefinance_fraction=f("prefinance_fraction"),reserve_release=f("reserve_release"),payroll_mode=v["payroll_mode"],
         repayment_origin=v["repayment_origin"],bank_rail=base["bank_rail"]=="True",pause=pause,pause_month=periods-23,pause_duration=12))
def ratio(a,b):return float(a)/max(float(b),1e-12)
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--start",type=int,default=0);pa.add_argument("--count",type=int,default=128)
    pa.add_argument("--shard",type=int,required=True);pa.add_argument("--shards",type=int,default=32)
    pa.add_argument("--seed-policies",type=Path,required=True);pa.add_argument("--out",type=Path,required=True)
    a=pa.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    seeds=read_seeds(a.seed_policies);total=len(seeds)*math.prod(map(len,AXES.values()))
    assert 0<=a.shard<a.shards and 0<a.count<=total-a.start
    jobs=[(rank,idx) for rank,idx in ordered_ids(seeds,a.start,a.count) if (rank-a.start)%a.shards==a.shard]
    A=np.asarray(io_matrix(),float);assert A.shape==(104,104) and np.isfinite(A).all() and np.min(A)>=0
    public_A=np.asarray(json.loads((ROOT.parent/"public_bundle/n5_v1/m001.json").read_text())["M001"],float)
    assert np.allclose(A,public_A,rtol=0.,atol=1e-12),"authorized public A does not match source"
    assert_no_validation_leakage()
    anchors=read_csv(ANCHORS_FILE);structures=read_csv(STRUCTURES_FILE)
    assert len(anchors)==8 and len(structures)==32
    cfg=load_config("remediation_cycle_14","B")["simulation"];periods=int(cfg["periods"]);warmup=int(cfg["warmup_periods"])
    assert periods==120 and warmup==24
    P0=original_network(A)
    nets={"inherited":P0,**{f"reconstructed_{i:02d}":prepare_networks(A,structures[i],P0)["reconstructed"] for i in (0,31)}}
    bands=target_intervals()
    structural={}
    for name,P in nets.items():
        vals=moments_from_payment_matrix(P)
        structural[name]={"metrics":vals,"bands_passed":sum(lo<=vals[k]<=hi for k,(_,lo,hi) in bands.items()),"network_sha256":hashlib.sha256(P.tobytes()).hexdigest()}
    # No candidate selection on external holdout targets. Verify neutral
    # original-source parity and cache identical control for every context.
    old0=simulate({k:float(anchors[0][k]) for k in PARAMETER_ORDER},periods,warmup,18122026,dict(cfg))
    new0=enhanced({k:float(anchors[0][k]) for k in PARAMETER_ORDER},periods,warmup,18122026,dict(cfg))
    assert set(old0.moments)==set(new0.moments)
    parity=max(abs(float(old0.moments[k])-float(new0.moments[k])) for k in old0.moments)
    assert np.isfinite(parity) and parity<=1e-11,("neutral source parity",parity)
    refs={}
    for ai,net,sc,seed,pause in DEVELOPMENT:
        params={k:float(anchors[ai][k]) for k in PARAMETER_ORDER};st=settings_for(cfg,nets[net],scenario(sc,A,warmup))
        m=simulate(params,periods,warmup,seed,st).moments
        refs[(ai,net,sc,seed,pause)]={k:float(v) for k,v in m.items()}
    (a.out/"design.json").write_text(json.dumps(dict(grid_size=total,axes=AXES,priority_count=len(seeds)*len(FOCUS),start=a.start,count=a.count,shard=a.shard,shards=a.shards,jobs=jobs,contexts=DEVELOPMENT,periods=periods,warmup=warmup,sector_count=104,source_neutral_parity=parity,structural=structural,controls=[dict(context=k,moments=v) for k,v in refs.items()],source_snapshot=json.loads((ROOT/"SNAPSHOT_MANIFEST.json").read_text())["source_snapshot"]),indent=2,allow_nan=False))
    rows=[];errors=[];t0=time.monotonic()
    with gzip.open(a.out/"monthly.jsonl.gz","wt",encoding="utf-8") as f:
      for rank,idx in jobs:
        base,v=decode(idx,seeds)
        for ctx,ref in refs.items():
          ai,net,sc,seed,pause=ctx
          try:
            params={k:float(anchors[ai][k]) for k in PARAMETER_ORDER}
            active=settings_for(cfg,nets[net],scenario(sc,A,warmup));spec=controls(base,v,pause,periods);trace=[]
            active["n4_coupling"]["n6_funded_settlement"]={**spec,"g4_trace":trace}
            m={k:float(x) for k,x in enhanced(params,periods,warmup,seed,active).moments.items()}
            assert len(trace)==periods and m["N6_G5B_CREDIT_PAUSE_MONTHS"]==(12. if pause else 0.)
            tail=trace[warmup:]
            # Keep historic strict gates and separate diagnostic comparisons.
            prod=ratio(m["N4_PRODUCTION_MEAN"],ref["N4_PRODUCTION_MEAN"])
            cons=ratio(m["N4_CONSUMPTION_DELIVERED_MEAN"],ref["N4_CONSUMPTION_DELIVERED_MEAN"])
            income_coverage=ratio(m["N6_G2_WAGES_PAID_MEAN"],m["N6_G5B_SOURCE_INCOME_MEAN"])
            spending_coverage=ratio(m["N6_G2_FUNDED_FINAL_SALES_MEAN"],m["N6_G2_SOURCE_PLANNED_SPENDING_MEAN"])
            accounting=max(m["N6_CASH_DOUBLE_ENTRY_MAX_RESIDUAL"],m["N6_MATERIAL_DOUBLE_ENTRY_MAX_RESIDUAL"],m["N6_G2_ECONOMY_CASH_MAX_RESIDUAL"],m["N6_G5B_MAX_VINTAGE_RESIDUAL"],m["N6_G5B_MAX_FINISHED_GOODS_RESIDUAL"])
            strict=prod>=.9 and cons>=.9 and m["N6_G4_MIN_MARGIN"]>=-1e-8 and m["N6_G4_MAX_OVERDUE"]<1e-8 and m["N6_G2_UNPAID_SOURCE_INCOME_MEAN"]<1e-9 and m["N6_G2_UNFULFILLED_HOUSEHOLD_SPENDING_MEAN"]<1e-9 and accounting<1e-8 and m["N6_G4_MIN_CAPITAL_RATIO"]>=.1
            first=next((x for x in trace if x["production"]<.9*x["planned_output"]),None)
            row=dict(rank=rank,config_id=idx,g2_policy=base["id"],anchor=ai,network=net,scenario=sc,seed=seed,credit_pause=int(pause),**v,
              production_ratio=prod,consumption_ratio=cons,net_output_ratio=ratio(m["N6_G5B_NET_OUTPUT"],ref["N4_PRODUCTION_MEAN"]),
              employment_ratio=ratio(m["N4_EMPLOYMENT_MEAN"],ref["N4_EMPLOYMENT_MEAN"]),
              income_coverage=income_coverage,spending_coverage=spending_coverage,real_consumption_units=m["N6_G4_REAL_CONSUMPTION"],
              min_margin=m["N6_G4_MIN_MARGIN"],max_overdue=m["N6_G4_MAX_OVERDUE"],peak_debt=m["N6_G4_MAX_DEBT"],
              min_capital_ratio=m["N6_G4_MIN_CAPITAL_RATIO"],accounting_residual=accounting,q2_bands=structural[net]["bands_passed"],
              credit_pause_months=m["N6_G5B_CREDIT_PAUSE_MONTHS"],first_output_shortfall_month=first["period"] if first else 0,
              first_material_gap=max(first["planned_output"]-first["physical_cap_output"],0.) if first else 0.,
              first_payroll_gap=first["payroll_output_gap"] if first else 0.,
              mean_supplier_physical_gap=float(np.mean([x["supplier_physical_gap"] for x in tail])),
              mean_supplier_cash_gap=float(np.mean([x["supplier_cash_gap"] for x in tail])),
              strict_pass=int(strict),**{k:x for k,x in m.items() if k.startswith("N6_")})
            assert all(np.isfinite(x) for x in row.values() if isinstance(x,(float,int)))
            f.write(json.dumps(dict(row=row,policy=spec,original_control=ref,enhanced_moments=m,months=trace),allow_nan=False)+"\n");f.flush()
            rows.append(row);print(rank,idx,ai,net,prod,cons,strict,flush=True)
          except Exception as e:
            errors.append(dict(rank=rank,config_id=idx,context=ctx,error=repr(e),traceback=traceback.format_exc()))
            print("ERROR",rank,idx,ctx,repr(e),flush=True)
    if rows:
      with (a.out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    verdict=dict(grid_size=total,assigned_candidates=len(jobs),expected_trajectories=len(jobs)*len(DEVELOPMENT),completed=len(rows),errors=errors,strict_pass=sum(r["strict_pass"] for r in rows),engineering=len(rows)==len(jobs)*len(DEVELOPMENT) and not errors,scientific_certification=False,neutral_parity=parity,elapsed_seconds=time.monotonic()-t0,scope="full source Test3 104 sectors, 120-month development contexts; original source unchanged; independent external confirmation pending")
    (a.out/"verdict.json").write_text(json.dumps(verdict,indent=2,allow_nan=False));print(json.dumps(verdict,indent=2),flush=True)
    if not verdict["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
