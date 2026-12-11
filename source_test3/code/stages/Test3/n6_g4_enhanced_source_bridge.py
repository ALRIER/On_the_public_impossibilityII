"""Experimental G4 source-linked intervention. Original source remains untouched
when disabled. A/P remain distinct; bank rail is an additional institution.
No assertion of consolidated original macro wealth/investment accounting.
"""
import numpy as np
from stages.Test3.n6_g2_source_cashflow_bridge import SourceCashFlowBridge
from stages.Test3.n6_funded_bilateral_bridge import EPS

class EnhancedSourceBridge(SourceCashFlowBridge):
    def __init__(self,*args,capital=208.,repay_fraction=.08,reserve_ratio=1.,prefinance_fraction=.5,pause=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.capital=float(capital);self.rate=repay_fraction;self.reserve_ratio=reserve_ratio
        self.prefinance_fraction=prefinance_fraction;self.pause=pause
        self.opening=float(self._cash.sum()+self._household)
        self.tags=np.zeros((len(self._cash)+1,4));self.tags[:-1,0]=self._cash;self.tags[-1,0]=self._household
        self.retired=np.zeros(2);self.issued=0.;self.principal=0.;self.revenue=0.
        self.vintages=[[] for _ in self._cash];self.month=0
        self.last={};self.trace=[];self._last_wages=np.zeros_like(self._cash)
        self._last_prices=np.ones_like(self._cash)
    def _check(self):
        bal=np.r_[self._cash,self._household]
        o=self.tags.sum(axis=0)
        r=max(float(np.max(abs(self.tags.sum(axis=1)-bal))),abs(o[0]+o[1]+self.retired[0]-self.opening),abs(o[2]+o[3]+self.retired[1]-self.issued),abs(self._loans.sum()-self.issued+self.principal),abs(self.opening+self.capital+self._loans.sum()-bal.sum()-self.capital-self.revenue),abs(self._bank+bal.sum()-self._money0))
        assert r<1e-8 and self.tags.min()>=-1e-8,(self.month,r)
        return float(r)
    def _pay(self,src,dst,amount,eligible=None):
        amount=max(float(amount),0.)
        a=self.tags[src];take=np.zeros(4)
        if eligible is None:
            total=float(np.maximum(a,0).sum())
            assert amount<=total+1e-8
            if total>0:take=np.maximum(a,0)*(min(amount,total)/total)
        else:
            rem=amount
            for k in eligible:
                v=min(max(float(a[k]),0.),rem);take[k]=v;rem-=v
            assert rem<1e-8
        a-=take;origin=np.array([take[:2].sum(),take[2:].sum()])
        if src==len(self._cash):self._household-=amount
        else:self._cash[src]-=amount
        if dst is None:self._bank+=amount;self.retired+=origin
        else:
            self.tags[dst,1:3]+=origin
            if dst==len(self._cash):self._household+=amount
            else:self._cash[dst]+=amount
        return origin
    def _book_credit(self,j,needed):
        if self.pause and self.month>=217:return 0.
        debt=float(self._loans.sum())
        available=max(0.,min(self.capital+self.revenue-debt,(self.capital+self.revenue)/.1-debt))
        grant=min(max(float(needed),0.),available,max(self.cumulative_credit_months*self.reference_output[j]-self._loans[j],0.))
        if grant>EPS:
            self._cash[j]+=grant;self._bank-=grant;self._loans[j]+=grant;self.tags[j,3]+=grant
            self.issued+=grant;self.vintages[j].append([self.month,grant,grant])
        return grant
    def prepare(self,desired,prices,income):
        self.month+=1;self._last_prices=np.asarray(prices).copy()
        q=np.maximum(np.asarray(desired),0.)
        wage=q/max(float(q.sum()),EPS)*income
        need=np.maximum(wage+q*(self.A.T@prices)-self._cash,0.)
        for j in range(len(q)):self._book_credit(j,need[j]*self.prefinance_fraction)
    def settle_month(self,production,inventory,request,prices,desired,income,spending,shock):
        q=np.asarray(production).copy();px=np.asarray(prices).copy();n=len(q)
        before=self._inputs.copy();consumed=self.A*q[None,:]
        assert np.max(consumed-before)<1e-8
        self._inputs-=consumed
        wages=q/max(float(q.sum()),EPS)*float(income)
        paid=np.zeros(n)
        for j in range(n):
            self._book_credit(j,max(wages[j]-self._cash[j],0.))
            paid[j]=min(wages[j],max(self._cash[j],0.))
            self._pay(j,n,paid[j])
        self._last_wages=paid
        target=self.A*np.maximum(desired,q)[None,:]*(1+self.reserve_input_months)
        req=np.maximum(target-self._inputs,0.)
        totals=req.sum(axis=1);supply=q*(1-np.asarray(shock))
        avail=req*np.minimum(np.divide(supply,totals,out=np.ones(n),where=totals>EPS),1.)[:,None]
        ship=np.zeros_like(self.A);bill=np.zeros_like(self.A);fees=0.;cashgap=0.
        for i,j in zip(*np.nonzero(avail>EPS)):
            fee=.01 if self.P[i,j]<=0 else 0.
            ask=float(avail[i,j]);due=ask*px[i]*(1+fee)
            self._book_credit(j,max(due-self._cash[j],0.))
            got=min(ask,max(self._cash[j],0.)/(px[i]*(1+fee)))
            value=got*px[i];self._pay(j,i,value);self._pay(j,None,value*fee)
            fees+=value*fee;self.revenue+=value*fee;ship[i,j]=got;bill[i,j]=value;cashgap+=ask-got
        self._inputs+=ship
        remaining=np.maximum(inventory+q-ship.sum(axis=1),0.)
        wanted=np.minimum(remaining,request)
        # Household receives no unbooked funds; nonhousehold final demand is
        # not financed here and is explicitly outside this experimental ledger.
        budget=min(float(spending),max(self._household,0.),float(wanted@px))
        final=wanted*min(1.,budget/max(float(wanted@px),EPS))
        for i in range(n):self._pay(n,i,final[i]*px[i])
        reserve=(np.maximum(desired,q)*(self.A.T@px)+paid)*self.reserve_ratio
        repaid=np.zeros(2);interest=0.
        for j in range(n):
            availcash=lambda:float(self.tags[j,1:3].sum())
            fee=min(max(self._cash[j]-reserve[j],0.),.003*self._loans[j],availcash())
            self._pay(j,None,fee,(1,2));interest+=fee;self.revenue+=fee
            for v in self.vintages[j]:
                age=self.month-v[0];target=max(v[2]-v[1]*max(0.,1-age/24),v[2]*self.rate,0.)
                floor=0. if age>=24 else reserve[j]
                amt=min(v[2],target,max(self._cash[j]-floor,0.),availcash())
                repaid+=self._pay(j,None,amt,(1,2));v[2]-=amt;self._loans[j]-=amt;self.principal+=amt
            self.vintages[j]=[v for v in self.vintages[j] if v[2]>1e-10]
        nextneed=self.A*np.maximum(desired,self.reference_output)[None,:]
        frac=np.divide(self._inputs,nextneed,out=np.full_like(self.A,np.inf),where=nextneed>EPS)
        self._coverage=np.clip(frac.min(axis=0),0.,1.)
        material=float(np.max(abs(before-consumed+ship-self._inputs)))
        seller=float(np.max(np.maximum(ship.sum(axis=1)+final-inventory-q,0.)))
        residual=self._check()
        overdue=sum(v[2] for vs in self.vintages for v in vs if self.month-v[0]>=24)
        margin=px-self.A.T@px-np.divide(paid,q,out=np.zeros(n),where=q>EPS)
        hhi=float(((bill/max(float(bill.sum()),EPS))**2).sum())
        rec=dict(period=self.month,settled_units=float(ship.sum()),unmet_current_input_units=0.,mean_buyer_coverage=float(self._coverage.mean()),capacity_shortfall_units=0.,cash_residual=residual,material_residual=material,seller_supply_residual=seller,real_two_hop_intermediary_transactions=0,wages_paid=float(paid.sum()),unpaid_source_income=max(float(income-paid.sum()),0.),actual_funded_sales=float(final@px),source_planned_household_spending=float(spending),unfulfilled_household_spending=max(float(spending-final@px),0.),economy_money_residual=residual,household_cash=float(self._household),debt=float(self._loans.sum()),overdue=float(overdue),bank_capital_ratio=float((self.capital+self.revenue)/max(self._loans.sum(),EPS)),min_margin=float(margin.min()),opening_repaid=float(repaid[0]),credit_repaid=float(repaid[1]),payment_hhi=hhi,production=float(q.sum()),consumption=float(final.sum()),supplier_cash_gap=float(cashgap),bank_fee_paid=float(fees),interest_paid=float(interest))
        assert max(material,seller)<1e-8
        self.trace.append(rec);self.last=rec
        return final,ship.sum(axis=1),rec
