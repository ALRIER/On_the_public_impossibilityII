"""Opt-in integrated Test3 candidate 363. No changes to canonical defaults.
Measurement lanes: legacy proxy continuity, structural P, and settled receipts.
Never substitute structural P for actual payments in final certification.
"""
from __future__ import annotations
import numpy as np
from stages.Test3.test3_model_g5h_measurement import simulate as engine
from stages.Test3.test3_model import PARAMETER_ORDER
from stages.Test3.n6_g5f_debt_search import controls
from stages.Test3.test3_data import io_matrix
from stages.Test3.n4_coupled_payment import read_csv,STRUCTURES_FILE,original_network,prepare_networks,scenario,settings_for
from stages.Test3.network_structural_closure import moments_from_payment_matrix

POLICY={"amortization_mode":4,"surplus_sweep":1.0,"reserve_slope":0.9,"underwriting":0.5,"debt_service_fraction":0.8,"cashflow_window":6,"credit_age_limit":12,"interest_rate":0.003,"principal_priority":0,"reserve_scale":0.25,"liquidity_buffer":0.25,"maturity_acceleration":0.75,"repayment_cash_mode":0}
BASE={"id":"2111111-4.0-1.0-0.2-0-r0.0-n0","credit_limit":3.0,"reserve_ratio":1.0,"surplus_repay_fraction":0.2,"prefinance_fraction":0.5,"capital":4.0,"reserve_release":1.0,"bank_rail":"True"}
PRODUCTIVE={"funded_investment":False,"inventory_release":0.75,"wage_unit":0.22,"procurement_floor":1.0,"initial_cash_months":12.0,"initial_input_buffer_months":6.0,"capacity_multiplier":1.25,"planning_floor":0.5,"reference_blend":1.0,"gross_weight":1.25}
def simulate(parameters,periods,warmup,seed,settings):
    A=np.asarray(io_matrix(),float)
    structures=read_csv(STRUCTURES_FILE)
    P=prepare_networks(A,structures[2],original_network(A))["reconstructed"]
    st=settings_for(settings,P,scenario("none",A,warmup))
    spec=controls(BASE,PRODUCTIVE,False,periods)
    spec["g4_controls"].update(POLICY,audit_warmup=warmup,audit_periods=periods)
    trace=[];spec["g4_trace"]=trace
    st["n4_coupling"]["n6_funded_settlement"]=spec
    result=engine(parameters,periods,warmup,seed,st)
    assert len(trace)==periods
    m=result.moments;tail=trace[warmup:]
    assert m["N6_G4_ACTIVE"]==1
    real=np.asarray([x["audit_real_value_added_unit_prices"] for x in tail])
    annual=real[:len(real)//12*12].reshape(-1,12).sum(axis=1)
    assert len(annual)>2 and np.all(annual>0)
    # Preserve original measurements and separately identify the realized series.
    m["AUDIT_LEGACY_GDP_SD"]=m["PAT007_REAL_GDP_GROWTH_SD"]
    m["PAT007_REAL_GDP_GROWTH_SD"]=float(np.std(100*np.diff(np.log(annual)),ddof=1))
    va=np.asarray([x["audit_nominal_value_added"] for x in tail])
    assert np.all(va>0)
    share=float(np.mean([x["actual_funded_sales"]/y for x,y in zip(tail,va)]))
    for k in ("PAT007_CONSUMPTION_SHARE_WDI_MEAN","PAT007_CONSUMPTION_SHARE_PWT_MEAN"):
        m["AUDIT_LEGACY_"+k]=m[k];m[k]=share
    settled=np.asarray(trace[-1]["audit_settled_payment_values"])
    assert settled.shape==A.shape and settled.sum()>0
    structural=moments_from_payment_matrix(P)
    for k,val in moments_from_payment_matrix(settled).items():
        m["AUDIT_LEGACY_"+k]=m[k]
        m["AUDIT_STRUCTURAL_"+k]=structural[k]
        m[k]=float(val)
    return result
