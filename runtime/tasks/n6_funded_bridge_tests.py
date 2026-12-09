"""N6 public source-identical bridge numerical invariants and falsifications."""
import json
import numpy as np
from runtime.tasks.n6_funded_bilateral_bridge import FundedSupplierBridge
from runtime.tasks.n5_clearing_engine import equilibrium

def need(b,msg):
    if not bool(b):raise AssertionError(msg)
def main():
    A=np.array([[.16,.07,.09],[.03,.18,.13],[.08,.06,.11]])
    P=np.ones((3,3))
    x,_=equilibrium(A)
    y=np.array([1.,1.,1.])
    base=FundedSupplierBridge(A,P,x,
             initial_input_buffer_months=1.5,initial_cash_months=7.,
             cumulative_credit_months=2.,payment_headroom=.6,
             reserve_input_months=.4)
    record=[]
    for t in range(12):
       out=base.step(x,np.ones(3),x)
       record.append(out)
       need(out["material_residual"]<1e-9,"Input stock conservation")
       need(out["cash_residual"]<1e-9,"Money double-entry")
       need(out["seller_supply_residual"]<1e-9,"Unfunded supplier allotment")
       need(out["settled_units"]<=out["physically_allocatable_units"]+1e-9,
            "More delivered goods than supplier allotment")
       need(np.isfinite(out["mean_buyer_coverage"]),"Nonfinite coverage")
    allfull=np.ones_like(A)
    disconnected=np.eye(3)
    one=FundedSupplierBridge(A,allfull,x,route_policy="zero_frictions")
    two=FundedSupplierBridge(A,disconnected,x,route_policy="zero_frictions")
    for t in range(8):
        z1=one.step(x,np.ones(3),x)
        z2=two.step(x,np.ones(3),x)
        need(z1==z2 and np.array_equal(one.buyer_coverage(),two.buyer_coverage()),
             "Zero financial friction placebo changed by topology")
    sparse=FundedSupplierBridge(A,disconnected,x,route_policy="direct",
           initial_cash_months=7.,payment_headroom=.6)
    r=sparse.step(x,np.ones(3),x)
    need(r["route_denied_units"]>0,"Deliberately disconnected links failed to bind")
    # NEW N6 source-production preflight: every strictly positive
    # technological input is indispensable. Zero inventory physically caps
    # production even if the network promises unlimited payment capacity.
    low=FundedSupplierBridge(A,P,x,initial_input_buffer_months=.5,
         initial_cash_months=7.,cumulative_credit_months=2.)
    physical_cap=low.input_feasible_production_cap()
    need(np.allclose(physical_cap,.5*x,atol=1e-10),
         "N6 initial buyer-specific Leontief cap incorrect")
    impossible=False
    try:low.step(x,np.ones(3),x,strict_physical_feasibility=True)
    except ValueError:impossible=True
    need(impossible,"N6 source production cannot exceed actual physical stocks")
    physically_legal=np.minimum(x,physical_cap)
    paid=low.step(physically_legal,np.ones(3),x,
                  strict_physical_feasibility=True)
    need(paid["unmet_current_input_units"]<1e-9,
         "N6 supposedly capped production still consumed nonexistent inputs")
    zero=np.zeros_like(x)
    no_material=FundedSupplierBridge(A,P,x,initial_input_buffer_months=0.)
    need(np.allclose(no_material.input_feasible_production_cap(),zero),
         "No initial input stock must prohibit real output for positive A")
    flag=False
    try:FundedSupplierBridge(np.eye(3),np.ones((4,4)),np.ones(3))
    except ValueError:flag=True
    need(flag,"Invalid dimensions must fail closed")
    flag=False
    try:base.step(np.ones(3),np.array([-1.,1.,1.]),np.ones(3))
    except ValueError:flag=True
    need(flag,"Negative price must fail closed")
    print(json.dumps({
       "schema":"n6_public_source_identical_funded_bridge_unit_tests_v1",
       "months":len(record),
       "max_material_residual":max(v["material_residual"] for v in record),
       "max_cash_residual":max(v["cash_residual"] for v in record),
       "max_seller_supply_residual":max(v["seller_supply_residual"] for v in record),
       "route_denied_positive_control":r["route_denied_units"],
       "no_friction_payment_topology_placebo":True,
       "invalid_inputs_rejected":True,
       "strict_active_original_A_physical_cap_enforced":True,
       "zero_input_stock_zero_production_cap":True,
       "original_test3_source_parity_executed":False},indent=2))
if __name__=="__main__":main()
