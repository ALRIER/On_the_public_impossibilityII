"""G2: self-contained PUBLIC synthetic closed-economy payments and physical goods.

Not the original private Test3 model. Testable 4-sector implementation of
real households, wage, sales, supplier cash, bank credit, direct and atomic
two-hop payments. Financial route P does not replace physical recipe A.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import csv
import itertools
import json
import os
import numpy as np

EPS=1e-12

@dataclass
class ClosedEconomy:
    A: np.ndarray
    P: np.ndarray
    mode: str
    household_sales: bool
    wage_rate: float=.52
    cash_months: float=4.
    credit_limit: float=0.
    reference_scale: float=1.
    initial_buffer: float=1.5
    reserve: float=.5
    fee: float=.01
    stocks: np.ndarray=field(init=False,repr=False)
    firms: np.ndarray=field(init=False,repr=False)
    household: float=field(init=False)
    bank: float=field(init=False)
    loans: np.ndarray=field(init=False,repr=False)
    money0: float=field(init=False)
    count: int=field(init=False,default=0)

    def __post_init__(self):
        self.A=np.asarray(self.A,float).copy()
        self.P=np.asarray(self.P,float).copy()
        n=self.A.shape[0]
        assert self.A.shape==self.P.shape==(n,n) and np.min(self.A)>=0
        assert np.isfinite(self.A).all() and np.isfinite(self.P).all()
        assert self.mode in ("direct","two_hop","zero_frictions")
        assert self.wage_rate>=0 and self.credit_limit>=0 and self.cash_months>=0
        self.stocks=self.A*(self.initial_buffer*self.reference_scale)
        self.firms=np.full(n,self.cash_months*self.reference_scale)
        self.household=4.*self.reference_scale
        self.bank=-self.firms.sum()-self.household
        self.loans=np.zeros(n)
        self.money0=float(self.firms.sum()+self.household+self.bank)

    def route(self,i,j):
        if self.mode=="zero_frictions":
            return ("frictionless",None)
        if self.P[i,j]>0:
            return ("direct",None)
        if self.mode=="two_hop":
            for k in range(len(self.firms)):
                if k!=i and k!=j and self.P[k,j]>0 and self.P[i,k]>0:
                    return ("two_hop",k)
        return ("blocked",None)

    def credit(self,j,amount):
        if amount<=EPS:return 0.
        allowed=max(self.credit_limit*self.reference_scale-self.loans[j],0.)
        issued=min(amount,allowed)
        self.firms[j]+=issued
        self.bank-=issued
        self.loans[j]+=issued
        return issued

    def pay_wages(self,q):
        # Work is paid before production: no free worker labor.
        total=0.
        for j in range(len(q)):
            needed=self.wage_rate*q[j]
            self.credit(j,max(needed-self.firms[j],0.))
            amount=min(needed,max(self.firms[j],0.))
            if amount+EPS<needed:
                raise AssertionError("Production must be reduced to financially payable wages")
            self.firms[j]-=amount
            self.household+=amount
            total+=amount
        return total

    def settle(self,i,j,units,price,route):
        kind,k=route
        fee=(self.fee if kind=="two_hop" else 0.)
        amount=units*price
        need=amount*(1.+fee)
        self.credit(j,max(need-self.firms[j],0.))
        units=min(units,max(self.firms[j],0.)/(price*(1.+fee)))
        if units<=EPS:return 0.,0.,0.
        amount=units*price
        charge=amount*fee
        self.firms[j]-=amount+charge
        if kind=="two_hop":
            before=float(self.firms[k])
            self.firms[k]+=amount           # buyer -> intermediary
            self.firms[k]-=amount           # intermediary -> real seller
            assert abs(self.firms[k]-before)<1e-9
        self.firms[i]+=amount
        self.bank+=charge                  # actual fee recipient, no money creation
        return units,amount,charge

    def step(self):
        n=len(self.firms)
        before_stock=self.stocks.copy()
        money_before=self.firms.sum()+self.household+self.bank
        # Physical feasibility and wage affordability both bind before production.
        feasible=np.divide(self.stocks,self.A,
                           out=np.full_like(self.A,np.inf),where=self.A>EPS)
        q=np.minimum(1.,np.min(feasible,axis=0))
        for j in range(n):
            if self.wage_rate>0:
                wage_budget=max(self.firms[j],0.)+max(
                    self.credit_limit*self.reference_scale-self.loans[j],0.)
                q[j]=min(q[j],wage_budget/self.wage_rate)
        q=np.maximum(q,0.)
        wages=self.pay_wages(q)
        consumed=self.A*q[None,:]
        assert np.all(consumed<=self.stocks+1e-9)
        self.stocks-=consumed
        demand=np.maximum(self.A*self.reference_scale*(1.+self.reserve)-self.stocks,0.)
        seller_available=q.copy()
        sold_inputs=0.;invoices=0.;fees=0.;denied=0.;cash_denied=0.
        first_blocked=0
        routed_transfers=0
        # Invariant: a seller's total goods to intermediates + final demand
        # must not exceed goods actually produced in this period.
        shipments=np.zeros_like(self.A)
        for i in range(n):
            target=float(np.sum(demand[i]))
            if target<=EPS: continue
            cap=min(seller_available[i],target)
            for j in range(n):
                units=min(float(demand[i,j])*cap/target,seller_available[i])
                if units<=EPS:continue
                route=self.route(i,j)
                if route[0]=="blocked":
                    denied+=units
                    first_blocked+=1
                    continue
                shipped,money,fee=self.settle(i,j,units,1.,route)
                cash_denied+=units-shipped
                if shipped>EPS:
                    shipments[i,j]=shipped
                    seller_available[i]-=shipped
                    sold_inputs+=shipped
                    invoices+=money
                    fees+=fee
                    if route[0]=="two_hop":
                        routed_transfers+=1
        self.stocks+=shipments
        # Finished goods (not intermediates): purchase only actual unallocated
        # seller output. Household pays firms; no automatic income injection.
        sales=0.;final_units=0.
        if self.household_sales:
            available_final=float(np.sum(seller_available))
            if available_final>EPS:
                planned=min(available_final,self.household)
                for i in range(n):
                    amount=planned*(seller_available[i]/available_final)
                    amount=min(amount,self.household)
                    self.household-=amount
                    self.firms[i]+=amount
                    sales+=amount
                    final_units+=amount
        # Voluntary repayments only from surplus above one period of wages;
        # principal reverses bank's credit issuance entry.
        repaid=0.
        for j in range(n):
            repay=min(self.loans[j],max(self.firms[j]-self.wage_rate*self.reference_scale,0.))
            if repay>EPS:
                self.firms[j]-=repay
                self.bank+=repay
                self.loans[j]-=repay
                repaid+=repay
        # Exact physical seller capacity: intermediates + final sales <= q.
        seller_over=np.maximum(np.sum(shipments,axis=1)+
                                np.asarray([0.]*n)-q,0.)
        stock_res=float(np.max(np.abs(before_stock-consumed+shipments-self.stocks)))
        money_after=self.firms.sum()+self.household+self.bank
        resid=abs(money_after-self.money0)
        assert abs(money_before-self.money0)<1e-8
        assert resid<1e-8 and stock_res<1e-8 and np.max(seller_over)<1e-8
        assert np.min(self.stocks)>=-1e-9 and np.min(self.firms)>=-1e-9
        assert self.household>=-1e-9 and np.min(self.loans)>=-1e-9
        assert sold_inputs+final_units<=float(q.sum())+1e-8
        self.count+=1
        return {
            "month":self.count,"production":float(np.mean(q)),
            "wages":float(wages),"final_sales":sales,
            "goods_to_households":final_units,"intermediate_units":sold_inputs,
            "invoice_paid":invoices,"two_hop_transactions":routed_transfers,
            "fees_paid":fees,"route_denied_units":denied,
            "route_denied_transactions":first_blocked,
            "cash_shortfall_units":cash_denied,
            "household_balance":self.household,
            "firm_cash_total":float(self.firms.sum()),
            "bank_balance":float(self.bank),
            "outstanding_loans":float(self.loans.sum()),
            "loan_repayments":float(repaid),
            "cash_residual":float(resid),
            "material_residual":stock_res,
            "seller_allocation_residual":float(np.max(seller_over)),
        }


def synthetic_graph(network):
    A=np.full((4,4),.12)
    if network=="full":return A,np.ones((4,4))
    if network=="diagonal":return A,np.eye(4)
    if network=="star":
        P=np.eye(4)
        P[0,:]=1.
        P[:,0]=1.
        return A,P
    raise ValueError(network)


def simulate(network="full",mode="direct",household_sales=True,
             cash_months=4.,credit_limit=0.,reference_scale=1.,wage_rate=.52):
    A,P=synthetic_graph(network)
    e=ClosedEconomy(A,P,mode,household_sales,wage_rate,
                    cash_months,credit_limit,reference_scale)
    rows=[]
    for _ in range(48):
        rows.append(e.step())
    return rows


def main():
    dest=Path(os.getenv("N6_G2_OUTPUT","outputs/n6_g2"))
    dest.mkdir(parents=True,exist_ok=True)
    cases=list(itertools.product(
        ("full","star","diagonal"),
        ("direct","two_hop","zero_frictions"),
        (False,True),
        (0.,4.),
        (0.,2.),
    ))
    # 3 x 3 x 2 x 2 x 2 = 72 controlled cases.
    summaries=[];months=[]
    for network,mode,sales,cash,credit in cases:
        id_=f"{network}_{mode}_sales{int(sales)}_cash{cash:g}_credit{credit:g}"
        timeline=simulate(network,mode,sales,cash,credit)
        for row in timeline:months.append({"case":id_,**row})
        last=timeline[-1]
        summaries.append({"case":id_,"network":network,"mode":mode,
            "household_sales":int(sales),"initial_firm_cash_months":cash,
            "credit_limit":credit,"month_48_output":last["production"],
            "month_48_final_sales":last["final_sales"],
            "mean_last_24_output":float(np.mean([r["production"] for r in timeline[24:]])),
            "first_under_90pct":next((r["month"] for r in timeline if r["production"]<.9),0),
            "total_intermediary_payments":sum(r["two_hop_transactions"] for r in timeline),
            "cumulative_paid_final_sales":sum(r["final_sales"] for r in timeline),
            "cumulative_paid_inputs":sum(r["invoice_paid"] for r in timeline),
            "cumulative_wages":sum(r["wages"] for r in timeline),
            "cumulative_route_denied_units":sum(r["route_denied_units"] for r in timeline),
            "cumulative_cash_denied_units":sum(r["cash_shortfall_units"] for r in timeline),
            "max_cash_residual":max(r["cash_residual"] for r in timeline),
            "max_material_residual":max(r["material_residual"] for r in timeline),
            "outstanding_loans_final":last["outstanding_loans"],
        })
    assert len(summaries)==72
    assert all(r["max_cash_residual"]<1e-8 and r["max_material_residual"]<1e-8 for r in summaries)
    index={(r["network"],r["mode"],r["household_sales"],r["initial_firm_cash_months"],r["credit_limit"]):r for r in summaries}
    # Clear expensive private-source reruns only after independent synthetic closure.
    tests={
        "full_direct_with_income":index["full","direct",1,4.,0.]["month_48_output"]>.9,
        "star_direct_without_missing_route_repair_collapses":index["star","direct",1,4.,0.]["month_48_output"]<.1,
        "star_twohop_with_income_survives":index["star","two_hop",1,4.,0.]["month_48_output"]>.9,
        "closed_no_sales_control_collapses":index["full","direct",0,4.,0.]["month_48_output"]<.9,
        "zero_firm_cash_and_credit_disallows_free_wages":index["full","direct",1,0.,0.]["month_48_output"]<.01,
        "at_least_one_real_intermediary_transaction":index["star","two_hop",1,4.,0.]["total_intermediary_payments"]>0,
    }
    for name,rows in (("G2_FULL_MONEY_ACCOUNTS.csv",months),
                      ("G2_FACTORIAL_CASES.csv",summaries)):
        with (dest/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    gate={"schema":"N6_G2_PUBLIC_BALANCED_CLOSED_ECONOMY_V1",
          "source":"4-sector synthetic public source only; NOT canonical Test3 source",
          "n_48_month_cases":len(summaries),"n_months":len(months),
          "checks":tests,"all_checks_pass":all(tests.values()),
          "max_cash_residual":max(r["max_cash_residual"] for r in summaries),
          "max_material_residual":max(r["max_material_residual"] for r in summaries),
          "scope_limits":["synthetic unit prices and physical coefficients",
              "final sector sales are limited by seller production after intermediate allocation",
              "loans are sector bank-credit accounting; interest/default not yet modeled",
              "two-hop intermediary posts two balanced cash entries; no routing bandwidth limit",
              "no canonical 104-sector price, labor or household equations integrated"],
          "next_gate":"G3 one original-source anchor only AFTER review and credible 104-sector A/P path feasibility"}
    (dest/"G2_GATE.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(gate,indent=2))
    if not gate["all_checks_pass"]:raise SystemExit(2)


if __name__=="__main__":
    main()
