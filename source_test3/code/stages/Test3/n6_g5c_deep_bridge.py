"""Experimental G4 source-linked intervention. Original source remains untouched
when disabled. A/P remain distinct; bank rail is an additional institution.
No assertion of consolidated original macro wealth/investment accounting.
"""
import numpy as np
from stages.Test3.n6_g2_source_cashflow_bridge import SourceCashFlowBridge
from stages.Test3.n6_funded_bilateral_bridge import EPS

class DeepSourceBridge(SourceCashFlowBridge):
    def __init__(self,*args,capital=208.,repay_fraction=.08,reserve_ratio=1.,prefinance_fraction=.5,pause=False,pause_month=97,pause_duration=12,reserve_release=1.,payroll_mode='source',wage_share=.8,repayment_origin='received_any',bank_rail=True,procurement_floor=1.,inventory_release=1.,wage_unit=.22,retail_share=1.,**kwargs):
        super().__init__(*args,**kwargs)
        self.capital=float(capital);self.rate=repay_fraction;self.reserve_ratio=reserve_ratio
        self.prefinance_fraction=float(prefinance_fraction);self.pause=bool(pause)
        self.pause_month=int(pause_month);self.pause_duration=int(pause_duration)
        self.reserve_release=float(reserve_release);self.payroll_mode=str(payroll_mode)
        self.wage_share=float(wage_share);self.repayment_origin=str(repayment_origin);self.bank_rail=bool(bank_rail)
        self.procurement_floor=float(procurement_floor);self.inventory_release=float(inventory_release);self.wage_unit=float(wage_unit);self.retail_share=float(retail_share)
        assert 0<=self.inventory_release<=1 and 0<=self.retail_share<=1
        self.payroll_unit=np.zeros_like(self._cash);self.pause_months=0;self.credit_denied=0.
        self.total_loan_draws=0;self.max_vintage_residual=0.
        assert 0<=self.reserve_release<=1 and 0<=self.wage_share<=1
        assert self.payroll_mode in ('source','planned','value_added','unit')
        assert self.repayment_origin in ('received_any','received_opening')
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
        vint=np.array([sum(v[2] for v in vs) for vs in self.vintages]);vr=float(np.max(np.abs(vint-self._loans)))
        self.max_vintage_residual=max(self.max_vintage_residual,vr)
        assert max(r,vr)<1e-8 and self.tags.min()>=-1e-8 and self._cash.min()>=-1e-8 and self._household>=-1e-8,(self.month,r,vr)
        return float(max(r,vr))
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
        if self.pause and self.pause_month<=self.month<self.pause_month+self.pause_duration:
            self.credit_denied+=max(float(needed),0.);return 0.
        debt=float(self._loans.sum())
        available=max(0.,min(self.capital+self.revenue-debt,(self.capital+self.revenue)/.1-debt))
        grant=min(max(float(needed),0.),available,max(self.cumulative_credit_months*self.reference_output[j]-self._loans[j],0.))
        if grant<=EPS:grant=0.
        if grant>EPS:
            self._cash[j]+=grant;self._bank-=grant;self._loans[j]+=grant;self.tags[j,3]+=grant
            self.issued+=grant;self.total_loan_draws+=1;self.vintages[j].append([self.month,grant,grant])
        self.credit_denied+=max(float(needed)-grant,0.)
        return grant
    def prepare_source(self,production,desired,prices,income):
        self.month+=1;self._last_prices=np.asarray(prices).copy()
        if self.pause and self.pause_month<=self.month<self.pause_month+self.pause_duration:self.pause_months+=1
        self.credit_denied=0.
        q=np.maximum(np.asarray(production),0.).copy()
        planned=np.maximum(np.asarray(desired),0.)
        nominal_unit=float(income)/max(float(planned.sum()),EPS)
        if self.payroll_mode=='source':self.payroll_unit=np.full(len(q),float(income)/max(float(q.sum()),EPS))
        elif self.payroll_mode=='planned':self.payroll_unit=np.full(len(q),nominal_unit)
        elif self.payroll_mode=='unit':self.payroll_unit=np.minimum(self.wage_unit,self.wage_share*np.maximum(prices-self.A.T@prices,0.))
        else:self.payroll_unit=np.minimum(nominal_unit,self.wage_share*np.maximum(prices-self.A.T@prices,0.))
        wage=q*self.payroll_unit
        need=np.maximum(wage+q*(self.A.T@prices)-self._cash,0.)
        for j in range(len(q)):self._book_credit(j,need[j]*self.prefinance_fraction)
        # Output-linked wages require funds BEFORE physical production; source
        # mode intentionally retains the G4 comparator's fixed obligation.
        if self.payroll_mode!='source':
            for j in range(len(q)):
                self._book_credit(j,max(wage[j]-self._cash[j],0.))
                if self.payroll_unit[j]>EPS:q[j]=min(q[j],max(self._cash[j],0.)/self.payroll_unit[j])
        return q
    def settle_month(self,production,inventory,request,prices,desired,income,spending,shock):
        q=np.asarray(production).copy();px=np.asarray(prices).copy();n=len(q)
        before=self._inputs.copy();consumed=self.A*q[None,:]
        assert np.max(consumed-before)<1e-8
        self._inputs-=consumed
        assert float(self._inputs.min())>=-1e-9
        self._inputs=np.maximum(self._inputs,0.)
        wages=q*self.payroll_unit
        paid=np.zeros(n)
        for j in range(n):
            self._book_credit(j,max(wages[j]-self._cash[j],0.))
            paid[j]=min(wages[j],max(self._cash[j],0.))
            self._pay(j,n,paid[j])
        self._last_wages=paid
        target=self.A*np.maximum(np.maximum(desired,q),self.procurement_floor*self.reference_output)[None,:]*(1+self.reserve_input_months)
        req=np.maximum(target-self._inputs,0.)
        totals=req.sum(axis=1);supply=(q+self.inventory_release*np.maximum(inventory,0.))*(1-np.asarray(shock))
        avail=req*np.minimum(np.divide(supply,totals,out=np.ones(n),where=totals>0.),1.)[:,None]
        ship=np.zeros_like(self.A);bill=np.zeros_like(self.A);fees=0.;cashgap=0.;routegap=0.
        supplygap=float(np.maximum(totals-supply,0.).sum())
        for i,j in zip(*np.nonzero(avail>0.)):
            ask=float(avail[i,j])
            if self.P[i,j]<=0 and not self.bank_rail:routegap+=ask;continue
            fee=.01 if self.P[i,j]<=0 else 0.
            due=ask*px[i]*(1+fee)
            self._book_credit(j,max(due-self._cash[j],0.))
            got=min(ask,max(self._cash[j],0.)/(px[i]*(1+fee)))
            value=got*px[i];self._pay(j,i,value);self._pay(j,None,value*fee)
            fees+=value*fee;self.revenue+=value*fee;ship[i,j]=got;bill[i,j]=value;cashgap+=ask-got
        self._inputs+=ship
        remaining=np.maximum(inventory+q-ship.sum(axis=1),0.)
        wanted=np.minimum(remaining,request)
        # Household receives no unbooked funds; nonhousehold final demand is
        # not financed here and is explicitly outside this experimental ledger.
        budget=min(float(spending),self.retail_share*max(self._household,0.),float(wanted@px))
        final=wanted*min(1.,budget/max(float(wanted@px),EPS))
        for i in range(n):self._pay(n,i,final[i]*px[i])
        reserve=(np.maximum(desired,q)*(self.A.T@px)+paid)*self.reserve_ratio
        repaid=np.zeros(2);interest=0.
        eligible=(1,) if self.repayment_origin=='received_opening' else (1,2)
        for j in range(n):
            availcash=lambda:float(sum(max(float(self.tags[j,k]),0.) for k in eligible))
            fee=min(max(self._cash[j]-reserve[j],0.),.003*self._loans[j],availcash())
            self._pay(j,None,fee,eligible);interest+=fee;self.revenue+=fee
            for v in self.vintages[j]:
                age=self.month-v[0];target=max(v[2]-v[1]*max(0.,1-age/24),v[2]*self.rate,0.)
                floor=reserve[j]*(1-self.reserve_release if age>=24 else 1.)
                amt=max(0.,min(v[2],target,max(self._cash[j]-floor,0.),availcash()))
                repaid+=self._pay(j,None,amt,eligible);v[2]-=amt;self._loans[j]-=amt;self.principal+=amt
            self.vintages[j]=[v for v in self.vintages[j] if v[2]>0.]
        nextneed=self.A*np.maximum(desired,self.procurement_floor*self.reference_output)[None,:]
        frac=np.divide(self._inputs,nextneed,out=np.full_like(self.A,np.inf),where=nextneed>0.)
        self._coverage=np.clip(frac.min(axis=0),0.,1.)
        material=float(np.max(abs(before-consumed+ship-self._inputs)))
        seller=float(np.max(np.maximum(ship.sum(axis=1)+final-inventory-q,0.)))
        residual=self._check()
        overdue=sum(v[2] for vs in self.vintages for v in vs if self.month-v[0]>=24)
        margin=px-self.A.T@px-np.divide(paid,q,out=np.zeros(n),where=q>EPS)
        hhi=float(((bill/max(float(bill.sum()),EPS))**2).sum())
        rec=dict(period=self.month,settled_units=float(ship.sum()),unmet_current_input_units=0.,mean_buyer_coverage=float(self._coverage.mean()),capacity_shortfall_units=0.,cash_residual=residual,material_residual=material,seller_supply_residual=seller,real_two_hop_intermediary_transactions=0,wages_paid=float(paid.sum()),unpaid_source_income=max(float(income-paid.sum()),0.),actual_funded_sales=float(final@px),source_planned_household_spending=float(spending),unfulfilled_household_spending=max(float(spending-final@px),0.),economy_money_residual=residual,household_cash=float(self._household),debt=float(self._loans.sum()),overdue=float(overdue),bank_capital_ratio=float((self.capital+self.revenue)/max(self._loans.sum(),EPS)),min_margin=float(margin.min()),opening_repaid=float(repaid[0]),credit_repaid=float(repaid[1]),payment_hhi=hhi,production=float(q.sum()),consumption=float(final.sum()),supplier_cash_gap=float(cashgap),supplier_route_gap=float(routegap),supplier_physical_gap=supplygap,credit_denied=float(self.credit_denied),credit_pause_active=int(self.pause and self.pause_month<=self.month<self.pause_month+self.pause_duration),credit_pause_months=self.pause_months,vintage_residual=self.max_vintage_residual,sector_payroll_due=wages.tolist(),sector_payroll_paid=paid.tolist(),sector_supplier_gap=(req-ship).sum(axis=0).tolist(),source_income_claim=float(income),actual_wage_obligation=float(wages.sum()),bank_fee_paid=float(fees),interest_paid=float(interest))
        assert max(material,seller)<1e-8
        self.trace.append(rec);self.last=rec
        return final,ship.sum(axis=1),rec
