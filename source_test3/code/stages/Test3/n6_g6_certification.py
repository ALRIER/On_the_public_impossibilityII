"""Fail-closed G6 certification boundary.
A new empirical lockbox and executable candidate-specific Q1-Q4 adapters
are prerequisites, not substitutes for a fresh-seed confirmation.
"""
def decision(history, confirmations):
    eligible={r["id"] for r in history if r.get("development_pass")}
    confirmed={r["id"] for r in confirmations if r.get("development_pass") and r["id"] in eligible}
    # No independent evidence adapter has yet been registered. Never trust
    # a boolean supplied by discovery or a historical reviewer receipt.
    return {"eligible":len(eligible),"fresh_seed_confirmed":len(confirmed),
            "certified_ids":[],"certified":0,"stop_discovery":False,
            "certification_status":"BLOCKED",
            "missing":["unused empirical lockbox","candidate-specific Q1-Q4 adapters","measurement equivalence audit"]}
def smoke():
    h=[{"id":str(i),"development_pass":True} for i in range(7)]
    v=[{"id":str(i),"development_pass":True,"scientific_certification":True} for i in range(7)]
    assert decision(h,v)["certified"]==0
    assert not decision(h,v)["stop_discovery"]
if __name__=="__main__":smoke()
