"""Bounded distributed G6 pilot; no final certification claims.
Each candidate is a separate independently archived job.
"""
import argparse,json,time
from pathlib import Path
from n6_g6_adaptive_search import candidate,identity,assess,proposals,canon
from n6_g6_certification import decision
from stages.Test3.n6_g5i_integrated_363 import BASE,PRODUCTIVE,POLICY
from stages.Test3.n6_g5f_debt_search import controls
def write(p,x):
    t=p.with_suffix(".tmp");t.write_text(canon(x)+"\n");t.replace(p)
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--shard",type=int);p.add_argument("--collect",type=Path);a=p.parse_args()
    reg=json.loads(a.registry.read_text());a.out.mkdir(parents=True,exist_ok=True)
    if a.collect:
        history=[json.loads(f.read_text()) for f in sorted(a.collect.glob("*/result.json"))]
        assert len(history)==16 and len({r["id"] for r in history})==16
        errors=[r for r in history if "error" in r]
        write(a.out/"history.json",history)
        if errors:
            write(a.out/"verdict.json",dict(engineering=False,errors=len(errors),details=[r["error"] for r in errors],certification=decision(history,[])))
            raise RuntimeError("Candidate assessment error")
        new=proposals(reg,history,1,8)
        assert len(new)==8 and len({identity(c) for c in new})==8
        assert not {identity(c) for c in new}&{r["id"] for r in history}
        write(a.out/"next_candidates.json",new)
        write(a.out/"verdict.json",dict(engineering=True,evaluated=len(history),development_passes=sum(r["development_pass"] for r in history),real_ml_training=True,checkpoint_restored=True,certification=decision(history,[]),production_ready=False))
        return
    assert a.shard is not None and 0<=a.shard<16
    c=candidate(reg,a.shard)
    if a.shard==0:
        c["spec"]=controls(BASE,PRODUCTIVE,False,240)
        c["spec"]["g4_controls"].update(POLICY)
        c["network"]={"structure_index":2,"structure_id":"G5i-anchor-network"}
        c["provenance"]={"positive_control":"G5i historical candidate 363"}
    write(a.out/"candidate.json",c)
    start=time.monotonic()
    try:
        r=assess(c);r["elapsed_seconds"]=time.monotonic()-start
        write(a.out/"result.json",r)
    except Exception as e:
        import traceback
        write(a.out/"result.json",dict(id=identity(c),candidate=c,development_pass=False,error=traceback.format_exc(),elapsed_seconds=time.monotonic()-start))
        raise
if __name__=="__main__":main()
