"""G2b public-only falsification: explicit paid bank settlement rail and circular income.

This file NEVER reads original private Test3 source, sector A/P, parameter
vectors, household calibration or source-run output data. All physical
technologies and counterfactuals are synthetic and predeclared.

Bank rail ≠ an extra physical supplier: buyer has to pay the real seller,
and the intermediary bank retains a fee. P is held fixed. This is a NEW
labeled economic policy arm, NOT a retroactive Q2-compliant P modification.
"""
from __future__ import annotations
import csv
import itertools
import json
import os
from pathlib import Path
import numpy as np
from n6_g2_closed_economy import ClosedEconomy,synthetic_graph,EPS


class BankRailEconomy(ClosedEconomy):
    """A bank-mediated rail for P-unreachable invoices, paid and receipt-backed."""
    def __post_init__(self):
        super().__post_init__()
        self.rail_payments=0
        self.rail_value=0.
        self.rail_fees=0.

    def route(self,i,j):
        route=super().route(i,j)
        if route[0]=="blocked" and self.mode=="bank_rail":
            return ("bank_rail",None)
        return route

    def settle(self,i,j,units,price,route):
        if route[0]!="bank_rail":
            return super().settle(i,j,units,price,route)
        assert self.P[i,j]==0
        fee=self.fee
        need=units*price*(1+fee)
        self.credit(j,max(need-self.firms[j],0.))
        quantity=min(units,max(self.firms[j],0.)/(price*(1+fee)))
        if quantity<=EPS:return 0.,0.,0.
        amount=quantity*price
        charge=amount*fee
        before=self.firms.sum()+self.household+self.bank
        # Single atomic settlement: real buyer -> real seller, bank receives
        # transparent service fee; bank does NOT invent goods or purchasing power.
        self.firms[j]-=amount+charge
        self.firms[i]+=amount
        self.bank+=charge
        assert abs(before-self.firms.sum()-self.household-self.bank)<1e-9
        self.rail_payments+=1
        self.rail_value+=amount
        self.rail_fees+=charge
        return quantity,amount,charge


def graph(n,kind):
    if n==4:
        A,P=synthetic_graph(kind)
        return A,P
    assert n==104 and kind in ("full","diagonal")
    # Purely synthetic dense 104x104 Leontief technology with sum of
    # each supplier's input obligations 0.416 of full monthly output.
    A=np.full((n,n),.004)
    P=np.ones((n,n)) if kind=="full" else np.eye(n)
    return A,P


def experiment(n,network,mode,sales,cash,credit,price_scale=1.,months=48):
    A,P=graph(n,network)
    e=BankRailEconomy(
        A=A,P=P,mode="direct" if mode=="bank_rail" else mode,
        household_sales=sales,wage_rate=.52,cash_months=cash,
        credit_limit=credit,reference_scale=price_scale)
    if mode=="bank_rail":e.mode="bank_rail"
    # This unit-scaling arm changes all INITIAL nominal accounts proportionally,
    # but not actual prices. It is a negative check of financial unit
    # consistency, NOT an arbitrary calibrated source parameter.
    timeline=[]
    for month in range(months):
        row=e.step()
        row["bank_rail_payment_count_cumulative"]=e.rail_payments
        row["bank_rail_value_cumulative"]=e.rail_value
        row["bank_rail_fees_cumulative"]=e.rail_fees
        timeline.append(row)
    last=timeline[-1]
    return {
      "sector_count":n,"network":network,"payment_policy":mode,
      "household_sales":int(sales),"firm_cash_months":cash,
      "credit_limit":credit,"nominal_opening_scale":price_scale,
      "months":months,
      "output_first":timeline[0]["production"],
      "output_last":last["production"],
      "output_last_12_avg":float(np.mean([r["production"] for r in timeline[-12:]])),
      "first_month_under_90pct":next((r["month"] for r in timeline if r["production"]<.9),0),
      "total_paid_wages":sum(r["wages"] for r in timeline),
      "total_paid_final_sales":sum(r["final_sales"] for r in timeline),
      "total_paid_intermediates":sum(r["invoice_paid"] for r in timeline),
      "total_route_denied_units":sum(r["route_denied_units"] for r in timeline),
      "total_cash_denied_units":sum(r["cash_shortfall_units"] for r in timeline),
      "rail_transactions":e.rail_payments,
      "rail_invoice_value":e.rail_value,
      "rail_bank_fee_income":e.rail_fees,
      "max_cash_residual":max(r["cash_residual"] for r in timeline),
      "max_material_residual":max(r["material_residual"] for r in timeline),
      "negative_firm_balance":bool(np.any(e.firms<-1e-9)),
      "negative_household_balance":e.household<-1e-9,
      "negative_material_stock":bool(np.any(e.stocks<-1e-9)),
      "source_economic_certified":False,
    }


def main():
    dest=Path(os.environ.get("N6_G2B_OUTPUT","outputs/n6_g2b"))
    dest.mkdir(parents=True,exist_ok=True)
    # A small, prospective, exactly crossed policy design. No ML/tuning.
    jobs=list(itertools.product(
        (4,),("full","diagonal"),("direct","two_hop","bank_rail"),
        (False,True),(0.,4.),(0.,2.),(1.,)
    ))
    rows=[experiment(n,net,mode,sales,cash,credit,scale) for
          n,net,mode,sales,cash,credit,scale in jobs]
    # Three source-scale READINESS CONTROLS on purely synthetic n=104.
    for net,mode in (("full","direct"),("diagonal","direct"),("diagonal","bank_rail")):
        rows.append(experiment(104,net,mode,True,4.,0.,1.,24))
    assert len(rows)==51
    get=lambda n,net,mode,sales,cash,credit:next(
        r for r in rows if (r["sector_count"],r["network"],r["payment_policy"],
        r["household_sales"],r["firm_cash_months"],r["credit_limit"])==
        (n,net,mode,int(sales),cash,credit))
    p=get(4,"full","direct",True,4.,0.)
    d=get(4,"diagonal","direct",True,4.,0.)
    b=get(4,"diagonal","bank_rail",True,4.,0.)
    no_sales=get(4,"full","direct",False,4.,0.)
    no_money=get(4,"full","direct",True,0.,0.)
    p104=get(104,"full","direct",True,4.,0.)
    d104=get(104,"diagonal","direct",True,4.,0.)
    b104=get(104,"diagonal","bank_rail",True,4.,0.)
    checks={
       "direct_full_routes_stable":p["output_last"]>.9,
       "sparse_direct_routes_collapse":d["output_last"]<.1,
       "paid_bank_rail_reopens_unreachable_synthetic_inputs":b["output_last"]>.9,
       "paid_rail_real_receipts_and_positive_bank_fees":b["rail_transactions"]>0 and b["rail_invoice_value"]>0 and b["rail_bank_fee_income"]>0,
       "no_funded_final_sales_economy_declines":no_sales["output_last"]<.9,
       "no_free_wages_when_no_firm_cash_and_no_credit":no_money["output_last"]<.01,
       "104sector_full_support_stable":p104["output_last"]>.9,
       "104sector_sparse_direct_fails":d104["output_last"]<.1,
       "104sector_bank_rail_preserves_paid_supply":b104["output_last"]>.9,
       "all_51_cases_cash_and_goods_ledger_exact":all(
          r["max_cash_residual"]<1e-8 and r["max_material_residual"]<1e-8 for r in rows),
       "no_negative_or_ghost_balance":all(
          not(r["negative_firm_balance"] or r["negative_household_balance"] or
              r["negative_material_stock"]) for r in rows),
    }
    gate={
       "schema":"N6_G2B_PUBLIC_PAID_BANK_RAIL_AND_CIRCULAR_INCOME_V1",
       "source":"PURELY SYNTHETIC 4 AND 104 SECTORS; no original private source inputs",
       "case_count":len(rows),
       "synthetic_months":sum(r["months"] for r in rows),
       "tests":checks,
       "all_engineering_checks_pass":all(checks.values()),
       "four_sector_paid_rail_output_ratio":b["output_last"],
       "four_sector_unreachable_direct_output_ratio":d["output_last"],
       "104_sector_paid_rail_output_ratio":b104["output_last"],
       "104_sector_unreachable_direct_output_ratio":d104["output_last"],
       "max_abs_cash_residual":max(r["max_cash_residual"] for r in rows),
       "max_abs_physical_residual":max(r["max_material_residual"] for r in rows),
       "research_limitations":[
          "BANK RAIL IS A DIFFERENT DECLARED MONETARY POLICY, NOT Q2 PAYMENT-NETWORK RECONSTRUCTION",
          "Bank rail clears only against buyer cash or explicitly capped sector credit; no free merchandise",
          "Physical A never changed and supplier output still bounds material deliveries",
          "104-sector matrix here is ARTIFICIAL and not original private A/P",
          "Synthetic household wage and demand mapping is NOT original Test3 source's employment-income equation",
          "No original macro-model compatibility, eight-anchor science, Q3/Q4 or independent validation claims",
       ],
       "next":"Instrument endogenous source household paychecks, stock-flow-consistent output/demand and sector-specific financial units before any new private original-source run."
    }
    with (dest/"G2B_BANK_RAIL_FACTORIAL_ALL_CASES.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    (dest/"G2B_GATE.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(gate,indent=2),flush=True)
    if not gate["all_engineering_checks_pass"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
