"""Opt-in G2 original-source economic cash/material bridge.

Uses the actual Test3 monthly *measured* income, household expenditure,
sector final-goods shipments and prices. Does NOT alter original household
expectations/wealth or ten source transition equations. Hence ledger parity
is an experimental source-linked RECONCILIATION TEST, NOT a claim that
original exogenous nonemployment income and business payroll are equal.

Physical supplier delivery is delegated to the existing private N6 bridge.
No confidential source or inputs are moved to a public worker.
"""
from __future__ import annotations

import numpy as np
from stages.Test3.n6_funded_bilateral_bridge import FundedSupplierBridge,EPS


class SourceCashFlowBridge(FundedSupplierBridge):
    """Add a separately visible household account and trace real goods sales."""

    def __init__(self,*args,initial_household_cash=0.,**kwargs):
        kwargs["book_intermediary_transfers"]=True
        super().__init__(*args,**kwargs)
        if not np.isfinite(initial_household_cash) or initial_household_cash<0:
            raise ValueError("Initial household cash must be finite and nonnegative")
        self._household=float(initial_household_cash)
        self._bank-=self._household  # opening household deposit liability
        self._money0=self._bank+float(np.sum(self._cash))+self._household
        self._payroll_discrepancies=[]
        self._monthly_source_cash=[]
        self._total_cash_before=0.

    def _book_credit(self,j,needed):
        if needed<=EPS:return 0.
        limit=self.cumulative_credit_months*float(self.reference_output[j])
        amount=min(needed,max(limit-self._loans[j],0.))
        if amount>EPS:
            self._cash[j]+=amount
            self._bank-=amount
            self._loans[j]+=amount
        return amount

    def settle_source_income_sales(self,production,sold,prices,source_income,planned_spending):
        q=np.asarray(production,float)
        goods=np.asarray(sold,float)
        px=np.asarray(prices,float)
        if not(q.shape==goods.shape==px.shape==self.reference_output.shape
               and np.isfinite(q).all() and np.isfinite(goods).all()
               and np.isfinite(px).all() and np.min(q)>=0
               and np.min(goods)>=0 and np.min(px)>0
               and np.isfinite(source_income) and source_income>=0
               and np.isfinite(planned_spending) and planned_spending>=0):
            raise ValueError("Invalid Test3 original-source monetary mapping")
        # The economic original source's monthly income is externally
        # determined by employment and transfers. We attempt to finance this
        # recorded amount through real firms and LOG the unfunded gap.
        total_weights=float(np.sum(q))
        shares=q/max(total_weights,EPS) if total_weights>EPS else np.zeros_like(q)
        wages_due=shares*float(source_income)
        paid=0.;new_credit=0.
        for j in range(len(q)):
            new_credit+=self._book_credit(j,max(wages_due[j]-self._cash[j],0.))
            w=min(float(wages_due[j]),max(float(self._cash[j]),0.))
            self._cash[j]-=w
            self._household+=w
            paid+=w
        unpaid=float(source_income)-paid
        # Households may buy only real sector final goods, at actual old
        # sector prices; there are no unbacked goods or duplicate purchases.
        total_nominal=float(np.dot(goods,px))
        budget=min(float(planned_spending),self._household,total_nominal)
        sales=0.
        if total_nominal>EPS and budget>EPS:
            value_share=(goods*px)/total_nominal
            transfers=budget*value_share
            self._cash+=transfers
            self._household-=budget
            sales=float(np.sum(transfers))
        resid=abs(self._bank+float(np.sum(self._cash))+self._household-self._money0)
        if resid>1e-9 or self._household<-1e-9 or np.min(self._cash)<-1e-9:
            raise RuntimeError("N6 source-linked household/firm cash identity violated")
        record={
            "wages_due":float(source_income),
            "wages_paid":float(paid),
            "unpaid_source_income":float(unpaid),
            "source_planned_household_spending":float(planned_spending),
            "actual_funded_sales":float(sales),
            "available_final_goods_nominal":total_nominal,
            "unfulfilled_household_spending":max(float(planned_spending)-sales,0.),
            "household_cash":float(self._household),
            "economy_money_residual":float(resid),
            "payroll_credit":float(new_credit),
        }
        self._monthly_source_cash.append(record)
        self._payroll_discrepancies.append(unpaid)
        return record

    def step(self,*args,**kwargs):
        # Exact algebraic extension of the old ring-fenced payment ledger:
        # temporarily fold household balance into bank compensation so that
        # the original bridge's double-entry predicate sees the same total.
        self._bank+=self._household
        try:
            receipt=super().step(*args,**kwargs)
        finally:
            self._bank-=self._household
        residue=abs(self._bank+float(np.sum(self._cash))+self._household-self._money0)
        if residue>1e-9:
            raise RuntimeError("Source-linked household + firm + bank reconciliation failed")
        receipt["economy_money_residual"]=residue
        receipt["household_cash"]=float(self._household)
        return receipt
