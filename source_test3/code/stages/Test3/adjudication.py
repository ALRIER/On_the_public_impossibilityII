from __future__ import annotations

def adjudicate(
    config,
    calibration_rows,
    calibration_coverage_rows,
    fit_target_ids,
    validation_rows,
    fidelity_rows,
    identification_rank,
    parameter_count,
    finite_state,
):
    implemented=[r for r in validation_rows if r["status"]!="NOT_IMPLEMENTED"]
    validation_pass=sum(r["status"]=="PASS" for r in implemented)
    share=validation_pass/max(len(implemented),1)
    separate=[r for r in validation_rows if r.get("independence_level")=="SEPARATE_SOURCE"]
    separate_ok=bool(separate) and all(r["status"]=="PASS" for r in separate)
    fidelity_ok=bool(fidelity_rows) and all(r["status"]=="PASS" for r in fidelity_rows)
    complete=bool(validation_rows) and all(r["status"]!="NOT_IMPLEMENTED" for r in validation_rows)
    identified=identification_rank>=parameter_count

    validation_ids={r["target_id"] for r in validation_rows}
    fit_ids=set(fit_target_ids)
    no_validation_in_fit=fit_ids.isdisjoint(validation_ids)

    coverage_complete=(
        bool(calibration_coverage_rows)
        and all(r.get("accounted")=="true" for r in calibration_coverage_rows)
    )

    checks=[
      ("T3-01","joint calibration pipeline executed",len(calibration_rows)>0),
      ("T3-02","no independent-validation target entered fitting",no_validation_in_fit),
      ("T3-03","independent-validation adapter complete",complete),
      ("T3-04","minimum independent-validation pass share",share>=float(config["validation"]["minimum_validation_pass_share"])),
      ("T3-05","all separate-source validation targets pass",separate_ok),
      ("T3-06","all implementation-fidelity checks pass",fidelity_ok),
      ("T3-07","all evaluated simulation states finite",bool(finite_state)),
      ("T3-08","joint parameter system full-rank identified",identified),
      ("T3-09","all frozen calibration evidence accounted for",coverage_complete),
    ]
    rows=[{"check_id":cid,"check_name":name,"status":"PASS" if ok else "FAIL"} for cid,name,ok in checks]
    status="PASS" if all(r["status"]=="PASS" for r in rows) else "FAIL"
    return status,rows
