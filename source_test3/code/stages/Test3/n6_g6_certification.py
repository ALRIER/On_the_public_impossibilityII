"""G6 provisional certification using inherited Test3 gates and fresh RNG.
Final unused empirical lockbox and full reviewer closure are separate stages.
No external scientific certification is implied by a development stop.
"""
import hashlib,json
GATES={"economic","calibration","coverage","validation","separate","fidelity","identification"}
def fingerprint(c):
    return hashlib.sha256(json.dumps([c["parameters"],c["network"],c["spec"]]+([c["shock_controls"]] if c.get("shock_controls") else []),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def valid(r,n,confirmation):
    try:
        return (r.get("confirmation") is confirmation and r.get("development_pass") is True
            and r["id"]==fingerprint(r["candidate"]) and set(r["gates"])==GATES
            and all(v is True for v in r["gates"].values())
            and len(r["economic"])==n and all(x is True for x in r["economic"])
            and len(r["moments"])==len(r["stress_moments"])==n
            and len(r["validation"])==49 and r["validation_pass"]>=40
            and all(x["status"]!="NOT_IMPLEMENTED" for x in r["validation"])
            and len(r["fidelity"])==9 and all(x["status"]=="PASS" for x in r["fidelity"])
            and len(r["calibration"])==5 and all(r["calibration"].values())
            and r["rank"]==10 and not r.get("error"))
    except (KeyError,TypeError,ValueError):return False
def decision(history,confirmations):
    eligible={r["id"]:r for r in history if valid(r,10,False)}
    confirmed=set();used_seeds=set()
    for r in confirmations:
        if not valid(r,24,True) or r["id"] not in eligible or r["id"] in confirmed:continue
        seeds=r.get("seeds",[])
        if len(seeds)!=24 or len(set(seeds))!=24 or any(not isinstance(s,int) or s<81000000 for s in seeds):continue
        if set(seeds)&used_seeds:continue
        if r.get("canonical_adjudication")!="PASS":continue
        confirmed.add(r["id"]);used_seeds.update(seeds)
    return dict(eligible=len(eligible),fresh_seed_confirmed=len(confirmed),certified_ids=sorted(confirmed),certified=len(confirmed),stop_discovery=len(confirmed)>=3,certification_status="PROVISIONAL_COMPLETE" if len(confirmed)>=3 else "SEARCHING",scientific_certification=False,scope="existing Test3 gates plus fresh-seed robustness; external lockbox and full reviewer closure deferred")
def smoke():
    h=[{"id":str(i),"development_pass":True} for i in range(7)]
    v=[{"id":str(i),"development_pass":True,"scientific_certification":True} for i in range(7)]
    assert decision(h,v)["certified"]==0
    assert not decision(h,v)["stop_discovery"]
    h=[];v=[]
    for i in range(3):
        c=dict(parameters={"x":i},network={},spec={})
        row=dict(id=fingerprint(c),candidate=c,development_pass=True,gates={k:True for k in GATES},validation=[{"status":"PASS"}]*49,validation_pass=49,fidelity=[{"status":"PASS"}]*9,calibration={str(j):True for j in range(5)},rank=10)
        h.append(dict(row,confirmation=False,economic=[True]*10,moments=[{}]*10,stress_moments=[{}]*10))
        v.append(dict(row,confirmation=True,economic=[True]*24,moments=[{}]*24,stress_moments=[{}]*24,seeds=list(range(81000000+i*24,81000024+i*24)),canonical_adjudication="PASS"))
    assert not decision(h,v[:2])["stop_discovery"]
    assert decision(h,v)["stop_discovery"]
    assert not decision(h,[v[0]]*3)["stop_discovery"]
if __name__=="__main__":smoke()
