"""G6 historical recombination registry and lazy Cartesian generator.

Build from pinned historical CSVs, not invented successful candidates.
Projected controls inherit evidence from their parent, not independent proof.
No validation data are used to rank alternatives.
"""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"code/stages/Test3")]
from stages.Test3.n6_g5f_debt_search import read_seeds,decode,policy_decode,controls
from stages.Test3.test3_model import PARAMETER_ORDER
from stages.Test3.n4_coupled_payment import ANCHORS_FILE,STRUCTURES_FILE
from stages.Test3.n6_g5b_source_search import AXES as EARLY

PINS={
 "credit":"0ecf5b5e5b6d1a795ace5862c55c9e730634acf4",
 "production":"a2a80f38a13c9cb40ae2cc90d9ffe81e16b2f522",
 "debt":"5337a605896fd8d9adad0c74d27a6a71e482df05",
 "anchors":"98be96d0a18f71abcc8141f9ae53af0216713a7e",
 "network":"98be96d0a18f71abcc8141f9ae53af0216713a7e",
 "early_source":"ff75825291c1aad2296972bea1c882c5010386d7",
}
def rows(path):
    with Path(path).open(newline="") as f:return list(csv.DictReader(f))
def canon(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)
def unique(options,limit=8):
    out=[];seen=set()
    for value,source,status in options:
        key=canon(value)
        if key in seen:continue
        seen.add(key);out.append(dict(value=value,source=source,evidence=status))
        if len(out)==limit:break
    return out
def build(credit,production,debt):
    seeds=read_seeds(credit)
    prod=rows(production);deb=rows(debt)
    assert len(prod)==640 and len(deb)==210
    assert sum(r["strict_both"]=="1" for r in prod)==5
    assert sum(r["strict_both"]=="1" for r in deb)==173
    parents=[]
    for r in prod:
        b,v=decode(int(r["config_id"]),seeds)
        assert b["id"]==r["g2_policy"]
        parents.append((v,"G5c:"+r["config_id"],"strict_parent" if r["strict_both"]=="1" else "non_strict_parent"))
    def project(keys):
        return unique(({k:v[k] for k in keys},src,status) for v,src,status in parents)
    axes={}
    axes["production"]=project(["gross_weight","reference_blend","planning_floor","capacity_multiplier"])
    axes["inventory"]=project(["initial_input_buffer_months","procurement_floor","inventory_release"])
    axes["firm_cash"]=project(["initial_cash_months"])
    axes["investment"]=project(["funded_investment"])
    axes["credit"]=unique(({k:(r[k]=="True" if k=="bank_rail" else float(r[k])) for k in ("credit_limit","reserve_ratio","surplus_repay_fraction","prefinance_fraction","capital","reserve_release","bank_rail")},"G2lv2:"+r["id"],"strict_parent") for r in sorted(seeds,key=lambda r:(-float(r["worst_real_consumption"]),r["id"])))
    debt_options=[]
    for r in deb:
        if r["strict_both"]!="1":continue
        parent,policy,arm=policy_decode(int(r["config_id"]))
        assert parent==int(r["parent_id"])
        debt_options.append((policy,"G5g:"+r["config_id"],"strict_parent"))
    axes["debt"]=unique(debt_options)
    # G5b alternatives are executed historical controls, NOT certified winners.
    axes["prices"]=unique(({"price_mode":m,"price_cap":c},"G5b:AXES","historical_search_level") for m in reversed(EARLY["price_mode"]) for c in (2.5,1.5,4.))
    axes["labor"]=unique(({"payroll_mode":m,"wage_unit":w},"G5c/G5b:AXES","historical_search_level") for m in ("unit",*EARLY["payroll_mode"]) for w in (.22,.12,.32) if m=="unit" or w==.22)
    axes["household_feedback"]=unique(({"funded_wealth_feedback":v},"G5b:AXES","historical_search_level") for v in (True,False))
    axes["liquidity_route"]=unique(({"credit_multiplier":c,"reserve_input_months":r,"repayment_origin":o},"G5b:AXES","historical_search_level") for c in (1.,.5,2.) for r in (.5,0.,1.) for o in EARLY["repayment_origin"])
    anchors=rows(ANCHORS_FILE);structures=rows(STRUCTURES_FILE)
    assert len(anchors)==8 and len(structures)==32
    # Keep historical macro anchors coherent. No holdout-driven ranking.
    axes["macro_parameters"]=unique(({k:float(r[k]) for k in PARAMETER_ORDER},"Wave07:"+r["case_id"],"historical_confirmed_anchor") for r in anchors)
    axes["payment_network"]=unique(({"structure_index":i,"structure_id":r["STRUCTURE_ID"]},"N2b:"+r["STRUCTURE_ID"],"historical_frozen_structure") for i,r in enumerate(structures))
    assert all(axes.values())
    sizes={k:len(v) for k,v in axes.items()}
    return dict(schema="G6_registry_v1",pins=PINS,axes=axes,sizes=sizes,total=math.prod(sizes.values()),seeds_per_candidate=10,limitations=["Projected alternatives are not independently certified.","Fewer than eight distinct recovered levels in some branches; no padding.","Shock contexts are stress tests, not alternative solutions; shock-process mechanisms and earlier household alternatives still need recovery.","No full G6 certification or automatic stopping controller in this generator."])
def candidate(reg,rank):
    total=reg["total"]
    if not 0<=rank<total:raise IndexError(rank)
    a=104729
    while math.gcd(a,total)!=1:a+=2
    idx=(a*rank+61013)%total
    i=idx;chosen={}
    for k,opts in reversed(list(reg["axes"].items())):
        i,j=divmod(i,len(opts));chosen[k]=opts[j]
    assert i==0
    v={**chosen["production"]["value"],**chosen["inventory"]["value"],**chosen["firm_cash"]["value"],**chosen["investment"]["value"],"wage_unit":chosen["labor"]["value"]["wage_unit"]}
    base=dict(chosen["credit"]["value"]);base["bank_rail"]=str(base["bank_rail"])
    spec=controls(base,v,False,240)
    spec.update(chosen["prices"]["value"],**chosen["household_feedback"]["value"])
    route=chosen["liquidity_route"]["value"]
    spec["cumulative_credit_months"]*=route["credit_multiplier"]
    spec["reserve_input_months"]=route["reserve_input_months"]
    spec["g4_controls"].update(chosen["debt"]["value"],**chosen["labor"]["value"],repayment_origin=route["repayment_origin"])
    return dict(rank=rank,configuration_id=idx,parameters=chosen["macro_parameters"]["value"],network=chosen["payment_network"]["value"],spec=spec,provenance={k:v["source"] for k,v in chosen.items()},contexts=[dict(seed=60000000+104729*j,scenario=("none","mild","severe","alt_source","no_labor","half_exposure")[j%6],credit_pause=j%2==1) for j in range(10)])
def main():
    p=argparse.ArgumentParser();p.add_argument("--credit",type=Path,required=True);p.add_argument("--production",type=Path,required=True);p.add_argument("--debt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--count",type=int,default=100);a=p.parse_args()
    reg=build(a.credit,a.production,a.debt)
    if not 0<=a.start<=a.start+a.count<=reg["total"]:raise ValueError("range outside lattice")
    a.out.mkdir(parents=True,exist_ok=True)
    # Preserve insertion order because mixed radix depends on it.
    (a.out/"registry.json").write_text(json.dumps(reg,indent=2))
    with (a.out/"candidates.jsonl").open("w") as f:
        for rank in range(a.start,a.start+a.count):f.write(canon(candidate(reg,rank))+"\n")
    print(json.dumps({"sizes":reg["sizes"],"total":reg["total"],"generated":a.count},indent=2))
if __name__=="__main__":main()
