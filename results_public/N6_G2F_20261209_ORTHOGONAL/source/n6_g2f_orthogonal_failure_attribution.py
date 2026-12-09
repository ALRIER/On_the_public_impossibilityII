"""G2f PREDECLARED public causal factorial, no original Test3 source or A/P.

3 input burdens × 3 wage costs × 3 opening cash scales × 3 payment graphs
× 4 interventions × 3 common random seeds × 2 outages = 1,944 cases.

The 27 economic cells orthogonalize the previously confounded G2e parameters.
Each monthly period records first output and material/credit/wage binding causes.
The five-country modules are only hypothetical policy variants, NOT original
country-level causal claims. Negative outcomes are intentionally retained.
"""
from __future__ import annotations
import csv,hashlib,itertools,json,os,statistics
from pathlib import Path
import numpy as np
from n6_g2d_five_country_hybrid import Hybrid,FEATURES

IO=(.35,.48,.65)
WAGE=(.30,.37,.51)
CASH=(.20,.35,.65)
GRAPHS=("complete","star","isolated")
DESIGNS=("none","minimal","full","without_rail")
SEEDS=(113,719,2026)
OUTAGES=(False,True)
N_MONTHS=48
CASES_EXPECTED=3*3*3*3*4*3*2

class DiagnosedHybrid(Hybrid):
    """Read-only diagnostics and exact treatment accounting around old kernel."""
    def __init__(self,network,features):
        super().__init__(network,features)
        self.month_route_blocked=0.
        self.month_requested=0.
        self.month_cash_limited=0.
        self.month_credit_issued=0.
        self.month_wage_credit_issued=0.
        self.month_supplier_credit_issued=0.
        self._credit_purpose="supplier"
        self.month_first_blocked_supplier=-1
        self.month_first_cash_limited_supplier=-1

    def borrow(self,buyer,needed):
        new=super().borrow(buyer,needed)
        self.month_credit_issued+=new
        if self._credit_purpose=="wages":self.month_wage_credit_issued+=new
        else:self.month_supplier_credit_issued+=new
        return new

    def path(self,seller,buyer):
        route=super().path(seller,buyer)
        return route

    def settle(self,seller,buyer,requested,route):
        if requested<=1e-13:return 0.
        self.month_requested+=requested
        if route[0]=="blocked":
            self.month_route_blocked+=requested
            if self.month_first_blocked_supplier<0:
                self.month_first_blocked_supplier=seller
            return 0.
        self._credit_purpose="supplier"
        shipped=super().settle(seller,buyer,requested,route)
        if requested-shipped>1e-11:
            self.month_cash_limited+=requested-shipped
            if self.month_first_cash_limited_supplier<0:
                self.month_first_cash_limited_supplier=seller
        return shipped

    def step(self):
        self.month_route_blocked=0.
        self.month_requested=0.
        self.month_cash_limited=0.
        self.month_credit_issued=0.
        self.month_wage_credit_issued=0.
        self.month_supplier_credit_issued=0.
        self.month_first_blocked_supplier=-1
        self.month_first_cash_limited_supplier=-1
        # Prior-month inventory and wage-financing upper bounds diagnose
        # constraints independently of the month transaction accounting.
        cap=np.divide(self.stock,self.A,
                      out=np.full_like(self.stock,np.inf),where=self.A>0)
        cap_by_buyer=np.maximum(0.,np.minimum(1.,np.min(cap,axis=0)))
        material_loss=float(np.sum(1.-cap_by_buyer))
        first_material=-1
        if np.any(cap_by_buyer<.9):
            first_material=int(np.argmin(cap_by_buyer))
        payroll_budget=(self.firms+np.maximum(self.credit_cap-self.loans,0.))
        due_by_firm=self.wage_per_unit*cap_by_buyer
        payroll_shortfall=np.maximum(due_by_firm-payroll_budget,0.)
        first_wage=int(np.argmax(payroll_shortfall)) if payroll_shortfall.max()>1e-10 else -1
        self._credit_purpose="wages"
        # Credit-purpose switch inside original step uses supplier settle(),
        # where it switches to "supplier" before borrowing.
        old_borrow=self.borrow
        orig_step=super().step()
        return {
            **orig_step,
            "requested_supplier_units":float(self.month_requested),
            "route_denied_units":float(self.month_route_blocked),
            "cash_denied_supplier_units":float(self.month_cash_limited),
            "credit_new_total":float(self.month_credit_issued),
            "credit_new_wages":float(self.month_wage_credit_issued),
            "credit_new_supplier_invoices":float(self.month_supplier_credit_issued),
            "credit_outstanding":float(self.loans.sum()),
            "unused_credit_headroom":float(np.maximum(self.credit_cap-self.loans,0.).sum()),
            "before_month_input_limited_output_gap":float(material_loss/4.),
            "before_month_unfunded_wage_claim":float(payroll_shortfall.sum()),
            "first_material_bottleneck_buyer":int(first_material),
            "first_wage_bottleneck_firm":int(first_wage),
            "first_route_denied_supplier":int(self.month_first_blocked_supplier),
            "first_cash_limited_supplier":int(self.month_first_cash_limited_supplier),
            "min_buyer_material_cap":float(cap_by_buyer.min()),
            "min_firm_balance":float(self.firms.min()),
            "min_supplier_stock":float(self.stock.min()),
            "max_credit_exhaustion_fraction":float(np.max(self.loans/max(self.credit_cap,1e-12))),
        }

def simulate(network,design,seed,io_load,wage,opening,outage):
    configs={
        "none":set(),
        "minimal":{"two_hop","bank_rail"},
        "full":set(FEATURES),
        "without_rail":set(FEATURES)-{"bank_rail"},
    }
    e=DiagnosedHybrid(network,{k:k in configs[design] for k in FEATURES})
    rng=np.random.default_rng(seed)
    sector_coeff=rng.uniform(.75,1.25,size=4)
    e.A*=sector_coeff[:,None]
    e.A*=io_load/max(float(np.max(e.A.sum(axis=1))),1e-10)
    e.stock=e.A*1.5
    e.wage_per_unit=wage
    e.firms[:]=opening
    e.household=opening*2.3
    e.bank=-float(e.firms.sum()+e.household)
    e.money0=0.
    P0=e.P.copy()
    case=f"{network}|{design}|{seed}|{io_load:.2f}|{wage:.2f}|{opening:.2f}|{int(outage)}"
    receipts=[]
    for month in range(N_MONTHS):
        e.P=P0.copy()
        if outage and 12<=month<18:
            e.P[:,::2]=np.eye(4)[:,::2]
        rec=e.step()
        receipts.append({"case":case,**rec})
    last=receipts[-12:]
    mean_last=float(np.mean([x["production"] for x in last]))
    below=next((r for r in receipts if r["production"]<.9),None)
    first_date=int(below["month"]) if below else 0
    def summed(key):
        return float(sum(r[key] for r in receipts))
    def maxed(key):
        return float(max(r[key] for r in receipts))
    return {
      "case":case,"network":network,"design":design,"seed":seed,
      "io_load":io_load,"wage_cost":wage,"initial_firm_cash":opening,
      "payment_outage":int(outage),"months":N_MONTHS,
      "output_last12":mean_last,
      "terminal_output":float(receipts[-1]["production"]),
      "viable90":int(mean_last>=.9),
      "collapsed10":int(mean_last<.1),
      "first_below90_month":first_date,
      "first_below90_material_cap":float(below["min_buyer_material_cap"]) if below else 1.,
      "first_below90_wage_claim":float(below["before_month_unfunded_wage_claim"]) if below else 0.,
      "first_below90_route_denied":float(below["route_denied_units"]) if below else 0.,
      "first_below90_cash_denied":float(below["cash_denied_supplier_units"]) if below else 0.,
      "first_below90_unused_credit":float(below["unused_credit_headroom"]) if below else 4*e.credit_cap,
      "sum_requested_supplier":summed("requested_supplier_units"),
      "sum_route_denied":summed("route_denied_units"),
      "sum_cash_denied":summed("cash_denied_supplier_units"),
      "sum_wages_paid":summed("wages_paid"),
      "sum_paid_final":summed("final_sales_paid"),
      "sum_supplier_shipments":summed("supplier_shipments"),
      "sum_credit_issued":summed("credit_new_total"),
      "sum_fiscal_benefits":summed("transfer_paid"),
      "max_money_residual":maxed("cash_residual"),
      "max_material_residual":maxed("material_residual"),
      "max_seller_residual":maxed("seller_capacity_residual"),
      "research_status":"PUBLIC SYNTHETIC ONLY — ORIGINAL TEST3 NO",
    },receipts

def main():
    output=Path(os.environ.get("N6_G2F_OUTPUT","outputs/n6_g2f"))
    output.mkdir(parents=True,exist_ok=True)
    jobs=list(itertools.product(IO,WAGE,CASH,GRAPHS,DESIGNS,SEEDS,OUTAGES))
    assert len(jobs)==CASES_EXPECTED==1944
    records=[];monthly=[];errors=[]
    for i,(load,wage,cash,graph,design,seed,outage) in enumerate(jobs):
        try:
            r,receipts=simulate(graph,design,seed,load,wage,cash,outage)
            records.append(r)
            monthly.extend(receipts)
        except Exception as exc:
            errors.append({"io":load,"wage":wage,"cash":cash,
                "network":graph,"design":design,"seed":seed,
                "outage":int(outage),"type":type(exc).__name__,
                "message":str(exc)})
        if (i+1)%324==0:
            print(f"G2f progress: {i+1}/{len(jobs)} trajectories",flush=True)
    lookup={(r["io_load"],r["wage_cost"],r["initial_firm_cash"],
           r["network"],r["seed"],r["payment_outage"],r["design"]):r for r in records}
    pairs=[]
    for r in records:
        if r["design"]!="full":continue
        k=(r["io_load"],r["wage_cost"],r["initial_firm_cash"],r["network"],r["seed"],r["payment_outage"])
        baseline=lookup.get((*k,"none"))
        if baseline:
            pairs.append({"io_load":k[0],"wage_cost":k[1],
              "initial_firm_cash":k[2],"network":k[3],"seed":k[4],
              "payment_outage":k[5],"full_hybrid_output":r["output_last12"],
              "no_modules_output":baseline["output_last12"],
              "difference":r["output_last12"]-baseline["output_last12"]})
    full=[x for x in records if x["design"]=="full"]
    def grouped(field):
        return {str(value):{
            "n":sum(r[field]==value for r in full),
            "n_viable90":sum(r[field]==value and r["viable90"] for r in full),
            "n_collapsed10":sum(r[field]==value and r["collapsed10"] for r in full),
            "mean_output":float(np.mean([r["output_last12"] for r in full if r[field]==value]))
        } for value in sorted(set(x[field] for x in full))}
    cells=[]
    for lo,wa,ca in itertools.product(IO,WAGE,CASH):
        a=[x for x in full if (x["io_load"],x["wage_cost"],x["initial_firm_cash"])==(lo,wa,ca)]
        cells.append({"io_load":lo,"wage_cost":wa,"initial_firm_cash":ca,
            "n":len(a),"n_viable90":sum(x["viable90"] for x in a),
            "n_collapsed10":sum(x["collapsed10"] for x in a),
            "mean_output":float(np.mean([x["output_last12"] for x in a]))})
    def csv_write(name,rows):
        if not rows:return
        with (output/name).open("w",newline="") as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    csv_write("G2F_ORTHOGONAL_ALL_1944_CASES.csv",records)
    csv_write("G2F_MONTHLY_BINDING_CAUSES_93312_ROWS.csv",monthly)
    csv_write("G2F_MATCHED_486_HYBRID_EFFECTS.csv",pairs)
    csv_write("G2F_FULL_HYBRID_27_ECONOMIC_CELLS.csv",cells)
    csv_write("G2F_EXECUTION_ERRORS.csv",errors)
    checks={
      "full_independent_factorial":len(records)==1944 and len(errors)==0,
      "all_monthly_cause_receipts":len(monthly)==93312,
      "paired_comparisons_exact":len(pairs)==486,
      "all_27_economic_cells_present":len(cells)==27 and all(x["n"]==18 for x in cells),
      "all_cash_material_seller_ledger_identities":all(
        x["max_money_residual"]<1e-8 and x["max_material_residual"]<1e-9
         and x["max_seller_residual"]<1e-9 for x in records),
      "all_money_and_material_finite":all(
        np.isfinite(x["output_last12"]) and 0<=x["output_last12"]<=1+1e-9 for x in records),
    }
    verdict={
      "schema":"N6_G2F_PUBLIC_27_CELL_ORTHOGONAL_DIAGNOSTIC_V1",
      "source":"Only public 4-sector synthetic G2d, NO private Test3 source/A/P",
      "expected_trajectories":1944,"completed_trajectories":len(records),
      "monthly_cause_receipts":len(monthly),
      "matched_full_vs_none_pairs":len(pairs),
      "all_engineering_checks_pass":bool(all(checks.values())),
      "checks":checks,
      "full_hybrid_count":len(full),
      "full_hybrid_viable90":sum(r["viable90"] for r in full),
      "full_hybrid_collapsed10":sum(r["collapsed10"] for r in full),
      "hybrid_better_pairs":sum(x["difference"]>1e-8 for x in pairs),
      "hybrid_equal_pairs":sum(abs(x["difference"])<=1e-8 for x in pairs),
      "hybrid_worse_pairs":sum(x["difference"]< -1e-8 for x in pairs),
      "factors":{"io_load":grouped("io_load"),"wage_cost":grouped("wage_cost"),
                 "initial_firm_cash":grouped("initial_firm_cash"),
                 "network":grouped("network"),"payment_outage":grouped("payment_outage")},
      "worst_five_cells":sorted(cells,key=lambda x:x["mean_output"])[:5],
      "source_scientific_n6_certified":False,
      "interpretation":"Orthogonal response surface is an experimental mechanism sensitivity, not 104-sector source cause or country causal inference.",
      "next":"Assess independent factor effects and first binding causes, then gate Sobol structural screen and grouped held-out ML."
    }
    (output/"G2F_VERDICT.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(json.dumps(verdict,indent=2),flush=True)
    if not verdict["all_engineering_checks_pass"]:raise SystemExit(2)

if __name__=="__main__":
    main()
