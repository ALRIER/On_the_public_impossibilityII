"""Parallel G6 generation coordinator. No new acceptance thresholds."""
import argparse,json,sys
from pathlib import Path
from n6_g6_adaptive_search import identity,assess,canon
from n6_g6b_targeted_search import proposals
from n6_g6_certification import decision,valid
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp");t.write_text(canon(x)+"\n");t.replace(p)
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def plan(reg,state):
    h=state["history"];v=state["confirmations"]
    if decision(h,v)["stop_discovery"] and not state["pending"]:return []
    if state["pending"]:return state["pending"]
    done={r["id"] for r in v}
    eligible=[r for r in h if valid(r,10,False) and r["id"] not in done]
    if len(eligible)>=7:
        return [dict(candidate=r["candidate"],id=r["id"],confirm=True,seed_block=len(v)+i) for i,r in enumerate(eligible[:7])]
    new=proposals(reg,h,state["generation"],20)
    assert len(new)==20 and len({identity(c) for c in new})==20
    return [dict(candidate=c,id=identity(c),confirm=False,seed_block=0) for c in new]
def merge(state,tasks,receipts):
    h=state["history"];v=state["confirmations"];pending=[]
    for t in tasks:
        r=receipts.get(t["id"])
        if not r or r.get("error") or r.get("confirmation") is not t["confirm"]:
            pending.append(t);continue
        assert r["id"]==identity(r["candidate"])==t["id"]
        if t["confirm"]:assert r["seeds"]==[81000000+t["seed_block"]*3000000+104729*j for j in range(24)]
        dest=v if t["confirm"] else h
        if t["id"] not in {x["id"] for x in dest}:dest.append(r)
    state["pending"]=pending
    state["generation"]+=1
    state["verdict"]=decision(h,v)
    state["verdict"]["stop_discovery"]=state["verdict"]["stop_discovery"] and not pending
    state["verdict"].update(generation=state["generation"],evaluated=len(h),retry_pending=len(pending),scientific_certification=False)
    return state
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["plan","work","merge"]);p.add_argument("--state",type=Path,required=True);p.add_argument("--registry",type=Path);p.add_argument("--tasks",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--slot",type=int);p.add_argument("--receipts",type=Path);a=p.parse_args()
    if a.mode=="plan":
        state=read(a.state);tasks=plan(read(a.registry),state);write(a.out,tasks)
        print(json.dumps(list(range(len(tasks)))))
    elif a.mode=="work":
        t=read(a.tasks)[a.slot]
        try:
            r=assess(t["candidate"],t["confirm"],t["seed_block"])
        except ValueError as exc:
            if not (str(exc).startswith("Undefined payment concentration:") or str(exc)=="nonpositive realized value added"): raise
            r=dict(candidate=t["candidate"],id=t["id"],confirmation=t["confirm"],error=str(exc),development_pass=False,scientific_certification=False)
        assert r["id"]==t["id"]
        write(a.out,r)
    else:
        state=read(a.state);tasks=read(a.tasks)
        receipts={}
        for f in a.receipts.glob("*/result.json"):
            r=read(f);assert r["id"] not in receipts;receipts[r["id"]]=r
        write(a.out,merge(state,tasks,receipts))
if __name__=="__main__":main()
