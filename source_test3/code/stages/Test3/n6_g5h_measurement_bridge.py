"""Experimental G4 source-linked intervention. Original source remains untouched
when disabled. A/P remain distinct; bank rail is an additional institution.
No assertion of consolidated original macro wealth/investment accounting.
"""
import numpy as np
from stages.Test3.n6_g2_source_cashflow_bridge import SourceCashFlowBridge
from stages.Test3.n6_funded_bilateral_bridge import EPS

class DeepSourceBridge(SourceCashFlowBridge):
    def __init__(self,*args,capital=208.,repay_fraction=.08,reserve_ratio=1.,prefinance_fraction=.5,pause=False,pause_month=97,pause_duration=12,reserve_release=1.,payroll_mode='source',wage_share=.8,repayment_origin='received_any',bank_rail=True,procurement_floor=1.,inventory_release=1.,wage_unit=.22,retail_share=1.,amortization_mode=0,surplus_sweep=1.,reserve_slope=0.,underwriting=0.,debt_service_fraction=1.,cashflow_window=6,credit_age_limit=24,interest_rate=.003,principal_priority=0,reserve_scale=1.,liquidity_buffer=0.,maturity_acceleration=0.,repayment_cash_mode=0,audit_warmup=24,audit_periods=120,rail_policy='legacy',rail_support_fraction=1.,**kwargs):
        super().__init__(*args,**kwargs)
        self.capital=float(capital);self.rate=repay_fraction;self.reserve_ratio=reserve_ratio
        self.prefinance_fraction=float(prefinance_fraction);self.pause=bool(pause)
        self.pause_month=int(pause_month);self.pause_duration=int(pause_duration)
        self.reserve_release=float(reserve_release);self.payroll_mode=str(payroll_mode)
        self.wage_share=float(wage_share);self.repayment_origin=str(repayment_origin);self.bank_rail=bool(bank_rail)
        self.rail_policy=str(rail_policy);self.rail_support_fraction=float(rail_support_fraction)
        assert self.rail_policy in ('legacy','restricted') and 0<=self.rail_support_fraction<=1
        self.rail_allowed=self.P>0
        if self.rail_policy=='restricted' and self.bank_rail:
            # Fixed eligible fallback links, ranked by technological input intensity.
            # Never substitute physical input types or conceal settled transactions.
            for j in range(self.A.shape[1]):
                ix=np.flatnonzero((self.A[:,j]>0)&(~self.rail_allowed[:,j]))
                order=ix[np.argsort(-self.A[ix,j],kind='stable')]
                self.rail_allowed[order[:int(np.ceil(len(ix)*self.rail_support_fraction))],j]=True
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
        self.amortization_mode=int(amortization_mode);self.surplus_sweep=float(surplus_sweep);self.reserve_slope=float(reserve_slope);self.underwriting=float(underwriting);self.debt_service_fraction=float(debt_service_fraction);self.cashflow_window=int(cashflow_window);self.credit_age_limit=int(credit_age_limit);self.interest_rate=float(interest_rate);self.principal_priority=int(principal_priority)
        self.reserve_scale=float(reserve_scale);self.liquidity_buffer=float(liquidity_buffer);self.maturity_acceleration=float(maturity_acceleration);self.repayment_cash_mode=int(repayment_cash_mode)
        self.audit_warmup=int(audit_warmup);self.audit_periods=int(audit_periods);self.audit_bills=np.zeros_like(self.A)
        self.cashflow_history=[];self.opening_month_cash=self._cash.copy();self.month_draw=np.zeros_like(self._cash)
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
        if self.amortization_mode and self.vintages[j] and max(self.month-v[0] for v in self.vintages[j])>=self.credit_age_limit:
            self.credit_denied+=max(float(needed),0.);return 0.
        debt=float(self._loans.sum())
        available=max(0.,min(self.capital+self.revenue-debt,(self.capital+self.revenue)/.1-debt))
        grant=min(max(float(needed),0.),available,max(self.cumulative_credit_months*self.reference_output[j]-self._loans[j],0.))
        if self.amortization_mode and self.underwriting>0 and self.cashflow_history:
            recent=np.mean(self.cashflow_history[-self.cashflow_window:],axis=0)[j]
            grant=min(grant,max(24*self.underwriting*recent-self._loans[j],0.))
        if grant<=EPS:grant=0.
        if grant>EPS:
            self._cash[j]+=grant;self._bank-=grant;self._loans[j]+=grant;self.tags[j,3]+=grant
            self.month_draw[j]+=grant;self.issued+=grant;self.total_loan_draws+=1;self.vintages[j].append([self.month,grant,grant])
        self.credit_denied+=max(float(needed)-grant,0.)
        return grant
    def prepare_source(self,production,desired,prices,income):
        self.opening_month_cash=self._cash.copy();self.month_draw.fill(0.)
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
            if self.P[i,j]<=0 and (not self.bank_rail or (self.rail_policy=='restricted' and not self.rail_allowed[i,j])):routegap+=ask;continue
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
        reserve=reserve*self.reserve_scale+self.liquidity_buffer*self.reference_output
        operating_cashflow=self._cash-self.opening_month_cash-self.month_draw
        self.cashflow_history.append(np.maximum(operating_cashflow,0.))
        repaid=np.zeros(2);interest=0.
        eligible=(1,) if self.repayment_origin=='received_opening' else (1,2)
        diagnostics=[]
        for j in range(n):
            before_debt=float(self._loans[j]);before_cash=float(self._cash[j]);oldest=max((self.month-v[0] for v in self.vintages[j]),default=0)
            availcash=lambda:float(sum(max(float(self.tags[j,k]),0.) for k in eligible))
            fee=min(max(self._cash[j]-reserve[j],0.),self.interest_rate*self._loans[j],availcash())
            self._pay(j,None,fee,eligible);interest+=fee;self.revenue+=fee
            sweep_budget=max(self._cash[j]-reserve[j],0.)*self.surplus_sweep
            if self.amortization_mode==2:sweep_budget=min(sweep_budget,max(operating_cashflow[j],0.)*self.debt_service_fraction)
            elif self.amortization_mode==3:sweep_budget=min(sweep_budget,float(np.mean(self.cashflow_history[-self.cashflow_window:],axis=0)[j])*self.debt_service_fraction)
            elif self.amortization_mode==4:sweep_budget=max(self._cash[j]-reserve[j]*(1-self.reserve_slope),0.)*self.surplus_sweep
            if self.repayment_cash_mode==1:sweep_budget=max(sweep_budget,max(self._cash[j]-reserve[j],0.)*self.surplus_sweep)
            elif self.repayment_cash_mode==2:sweep_budget=max(sweep_budget,min(max(self._cash[j]-reserve[j],0.),availcash())*min(oldest/24,1.))
            elif self.repayment_cash_mode==3:sweep_budget=min(sweep_budget,max(self._cash[j]-self.month_draw[j]-reserve[j],0.))
            if oldest>=18:sweep_budget=max(sweep_budget,max(self._cash[j]-reserve[j]*(1-self.reserve_slope),0.)*self.maturity_acceleration)
            vintages=self.vintages[j] if self.principal_priority==0 else sorted(self.vintages[j],key=lambda v:(v[0]+24,-v[2]))
            for v in vintages:
                age=self.month-v[0];target=max(v[2]-v[1]*max(0.,1-age/24),v[2]*self.rate,0.)
                floor=reserve[j]*(1-self.reserve_release if age>=24 else 1.)
                if self.amortization_mode:
                    floor=reserve[j]*(1-self.reserve_slope*min(age/24,1.))
                    target=max(target,v[2]*self.surplus_sweep,v[2]*self.maturity_acceleration*min(age/24,1.))
                amt=max(0.,min(v[2],target,max(self._cash[j]-floor,0.),availcash(),sweep_budget if self.amortization_mode else float('inf')))
                if self.amortization_mode:sweep_budget-=amt
                repaid+=self._pay(j,None,amt,eligible);v[2]-=amt;self._loans[j]-=amt;self.principal+=amt
            self.vintages[j]=[v for v in self.vintages[j] if v[2]>0.]
            if before_debt>EPS:diagnostics.append(dict(firm=j,cash_before=before_cash,reserve=float(reserve[j]),operating_cashflow=float(operating_cashflow[j]),draw=float(self.month_draw[j]),oldest_age=oldest,debt_before=before_debt,debt_after=float(self._loans[j]),eligible_cash_after=availcash(),overdue=float(sum(v[2] for v in self.vintages[j] if self.month-v[0]>=24))))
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
        rec['debt_diagnostics']=diagnostics
        rec['audit_nominal_value_added']=float(q@(px-self.A.T@px))
        rec['audit_real_value_added_unit_prices']=float(q.sum()-(self.A@q).sum())
        if self.month>self.audit_warmup:self.audit_bills+=bill
        if self.month==self.audit_periods:rec['audit_settled_payment_values']=self.audit_bills.tolist()
        self.trace.append(rec);self.last=rec
        return final,ship.sum(axis=1),rec
