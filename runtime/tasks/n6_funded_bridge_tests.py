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
       "original_test3_source_parity_executed":False},indent=2))
if __name__=="__main__":main()
