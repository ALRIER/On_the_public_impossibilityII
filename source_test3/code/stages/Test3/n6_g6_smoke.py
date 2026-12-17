"""Short engineering smoke, not scientific evidence."""
import argparse,json,time
from pathlib import Path
from n6_g6_adaptive_search import candidate,identity,run,proposals,economic,assess
from n6_g6_certification import smoke,decision
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);reg=json.loads(a.registry.read_text());smoke()
    # Recover the real registry, run a complete 120-month engine and matched control.
    c=candidate(reg,0);t=time.monotonic()
    m=run(c,91012027,"none",False,120);b=run(c,91012027,"none",False,120,reference=True)
    elapsed=time.monotonic()-t
    # Synthetic labels are strictly an engineering fixture to exercise ML, not evidence.
    history=[]
    for i in range(16):
        x=candidate(reg,i)
        history.append(dict(id=identity(x),candidate=x,score=i/16,development_pass=True))
    pth=a.out/"fixture_history.jsonl";pth.write_text("".join(json.dumps(r)+"\n" for r in history))
    restored=[json.loads(x) for x in pth.read_text().splitlines()]
    assert restored==history
    new=proposals(reg,restored,1,8)
    assert len(new)==8 and len({identity(x) for x in new})==8
    assert not {identity(x) for x in new}&{r["id"] for r in restored}
    gate=decision(restored,[dict(id=r["id"],development_pass=True) for r in restored[:7]])
    assert gate["certified"]==0 and not gate["stop_discovery"]
    result=dict(engine_executed=True,engine_pair_seconds=elapsed,economic_pass=economic(m,b,False),ml_fixture_pass=True,checkpoint_fixture_pass=True,certification_fail_closed=True,scientific_certification=False,scope="one real engine pair, synthetic ML/controller fixtures; not full search or Q1-Q4 certification",certification=gate)
    actual=assess(c)
    assert len(actual["canonical_checks"])==9 and len(actual["seeds"])==10
    assert len(actual["economic"])==10 and len(actual["validation"])==49
    (a.out/"actual_assessment.json").write_text(json.dumps(actual,allow_nan=False))
    result.update(real_assessment=True,canonical_adjudication=actual["canonical_adjudication"],actual_gates=actual["gates"],three_distinct_stop_fixture=True,duplicate_rejection_fixture=True)
    (a.out/"verdict.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
