"""G2l-v3: system-wide persistent monetary origin, matched attribution and credit pause.
Public synthetic only. No refinancing or private source. Opening reserve backing
remains hypothetical. A zero-credit-origin payment requirement is a diagnostic,
not a universal economic necessity for a credit-money economy.
"""
import csv,gzip,itertools,json
from pathlib import Path
import numpy as np
from n6_g2l_funded_bank_amortization import BankEconomy,N,FRESH
from n6_g2lv2_provenance_refinance import NEW,judge,receipt_json,serialization_selftest
OUT=Path("outputs/n6_g2lv3_correction");OUT.mkdir(parents=True,exist_ok=True)
HOLD=(("isolated",39107,.65,.51,.20,False),("star",39119,.65,.51,.35,True),("complete",39133,.48,.51,.20,True),("isolated",39139,.48,.37,.35,False))
# columns: opening unused, opening received, credit received, own direct draw.
class NetworkEconomy(BankEconomy):
    def __init__(self,p,c):
        super().__init__(p,c)
        assert p["instant"] and not p["fiscal"]
        self.tags=np.zeros((N+1,4))
        self.tags[:N,0]=self.firms;self.tags[N,0]=self.household
        self.opening_total=float(self.tags.sum())
        self.reserves=self.initial_deposits+self.equity0
        self.retired=np.zeros(2);self.paid_origin=np.zeros(2)
        self.max_tag_residual=0.;self.max_origin_residual=0.;self.max_debt_identity=0.
        self.min_ratio=1.;self.events=[];self.next_id=0
        self.loan_retail=0.;self.total_retail=0.;self.loan_wages=0.;self.total_wages=0.
        self.max_intraday_debt=0.
    def check(self):
        balances=np.r_[self.firms,self.household]
        r=float(np.max(np.abs(self.tags.sum(axis=1)-balances)))
        origin=self.tags.sum(axis=0)
        o=max(abs(origin[0]+origin[1]+self.retired[0]-self.opening_total),
              abs(origin[2]+origin[3]+self.retired[1]-self.gross_issued))
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        b=abs(self.reserves+debt-float(balances.sum())-self.equity())
        self.max_tag_residual=max(self.max_tag_residual,r)
        self.max_origin_residual=max(self.max_origin_residual,o)
        self.max_funding_residual=max(self.max_funding_residual,b)
        self.min_ratio=min(self.min_ratio,self.equity()/max(debt,1e-12))
        self.max_intraday_debt=max(self.max_intraday_debt,debt)
        assert max(r,o,b)<1e-8 and self.tags.min()>=-1e-8,("ledger",self.period,r,o,b,float(self.tags.min()))
    def take(self,src,amount,eligible=None):
        # Stable proportional split even when the account is nearly empty.
        # No money creation: transfer() uses the sum actually withdrawn.
        a=self.tags[src];taken=np.zeros(4)
        assert np.isfinite(amount) and amount>=0,(self.period,src,amount)
        if eligible is not None:order=eligible
        elif self.policy["attribution"]=="credit_first":order=(3,2,0,1)
        elif self.policy["attribution"]=="opening_first":order=(0,1,2,3)
        else:
            total=float(sum(max(float(x),0.) for x in a))
            assert amount<=total+1e-8,("proportional funds",self.period,src,amount,total,a.tolist())
            amount=min(amount,total)
            if total>0 and amount>0:
                taken=np.maximum(a,0.)*(amount/total)
                taken=np.minimum(taken,np.maximum(a,0.))
                a-=taken
            return taken
        rem=amount
        for k in order:
            z=min(max(a[k],0.),rem);taken[k]=z;a[k]-=z;rem-=z
        assert rem<1e-8,("eligible funds",self.period,src,amount,rem)
        return taken
    def transfer(self,src,dst,amount,kind,eligible=None):
        amount=float(amount)
        if amount<=0:return np.zeros(2)
        t=self.take(src,amount,eligible);origin=np.array([t[0]+t[1],t[2]+t[3]])
        assert abs(float(t.sum())-amount)<1e-8,("transfer mismatch",self.period,src,amount,t.tolist())
        if src==N:self.household-=amount
        else:self.firms[src]-=amount
        if dst is None:
            self.bank+=amount;self.retired+=origin
        else:
            self.tags[dst,1]+=origin[0];self.tags[dst,2]+=origin[1]
            if dst==N:self.household+=amount
            else:self.firms[dst]+=amount
        if kind=="retail":self.loan_retail+=origin[1];self.total_retail+=amount
        if kind=="wage":self.loan_wages+=origin[1];self.total_wages+=amount
        self.events.append((self.period,kind,int(src),None if dst is None else int(dst),amount,float(origin[0]),float(origin[1])))
        return origin
    def borrow(self,j,needed,restricted=False):
        if self.policy["pause"] and self.period+int(self._prefunding)>=217:return 0.
        paid=super().borrow(j,needed,restricted)
        if paid>1e-12:
            self.tags[j,3]+=paid
            self.next_id+=1;self.vintages[j][-1]["id"]=self.next_id
            self.events.append((self.period+int(self._prefunding),"draw",int(j),self.next_id,float(paid),0.,float(paid)))
        self.check()
        return paid
    def invoice(self,seller,buyer,ask):
        path=self.route(seller,buyer)
        if ask<=1e-12:return 0.
        if path=="blocked":
            self.metrics["route_denied"]+=ask
            return 0.
        fee=.01 if path=="bank_rail" else 0.
        due=ask*self.price[seller]*(1.+fee)
        missing=max(due-self.firms[buyer],0.)
        self.borrow(buyer,missing)
        missing=max(due-self.firms[buyer],0.)
        self.borrow(buyer,missing,restricted=True)
        got=min(ask,max(self.firms[buyer],0.)/
                max(self.price[seller]*(1.+fee),1e-12))
        self.metrics["cash_denied"]+=max(ask-got,0.)
        if got<=1e-12:return 0.
        payment=got*self.price[seller]
        bank_fee=payment*fee
        self.transfer(buyer,seller,payment,'supplier')
        self.transfer(buyer,None,bank_fee,'fee')
        if path=="bank_rail":
            self.metrics["bank_fee_paid"]+=bank_fee
        self.metrics["supplier_paid_cash"]+=payment
        self.metrics["supplier_paid_units"]+=got
        return got


    def physical_step(self):
        self.period+=1
        # Funded escrow settlement; no new money on arrival.
        assert not self.escrow.any() and not self.policy['fiscal'] and self.policy['instant']
        self.repay()
        if self.policy["fiscal"]:
            paid=min(self.treasury,.10)
            self.treasury-=paid
            self.household+=paid
            self.metrics["transfers_paid"]+=paid
        self.price,wage=self.prices_and_wages()
        cap=np.divide(self.stock,self.A,out=np.full_like(self.A,np.inf),where=self.A>0)
        q=np.maximum(0.,np.minimum(1.,np.min(cap,axis=0)))
        # Same source-physical A across all policy modes on the matched seed.
        for j in range(N):
            obligation=q[j]*wage
            self.borrow(j,max(obligation-self.firms[j],0.))
            if wage>0:q[j]=min(q[j],max(self.firms[j],0.)/wage)
            actual=q[j]*wage
            self.transfer(j,N,actual,'wage')
            self.metrics["wages_paid"]+=actual
        before=self.stock.copy()
        consumed=self.A*q[None,:]
        assert np.all(self.stock-consumed>=-1e-9),("material stock",self.period,float((self.stock-consumed).min()))
        self.stock-=consumed
        needs=np.maximum(1.5*self.A-self.stock,0.)
        shipments=np.zeros_like(self.A)
        remaining=q.copy()
        self._P=self.P0.copy()
        if self.outage and 12<=self.period-1<18:
            self._P[:,::2]=np.eye(N)[:,::2]
        for seller in range(N):
            needs_total=float(needs[seller].sum())
            if needs_total<=1e-12:continue
            allotment=min(q[seller],needs_total)
            for buyer in range(N):
                needed=allotment*needs[seller,buyer]/needs_total
                got=self.invoice(seller,buyer,needed)
                shipments[seller,buyer]+=got
                remaining[seller]-=got
        self.stock+=shipments
        # Household purchases are constrained by REAL production and cash,
        # at the actual chosen price; no nominal income is presumed paid.
        access=1. if self.policy["wallet"] else .55
        budget=self.household*access
        final=np.zeros(N)
        available_total=float(remaining.sum())
        if available_total>1e-12 and budget>1e-12:
            quantity_demand=remaining.copy()
            nominal_needed=float(np.dot(quantity_demand,self.price))
            scale=min(1.,budget/max(nominal_needed,1e-12))
            final=quantity_demand*scale
            expense=float(np.dot(final,self.price))
            revenue=final*self.price
            for seller,amount in enumerate(revenue):self.transfer(N,seller,float(amount),'retail')
            self.last_paid_sales=revenue.copy()
            self.metrics["final_paid_cash"]+=expense
            self.metrics["final_paid_units"]+=float(final.sum())
        else:self.last_paid_sales[:]=0.
        if self.policy["fiscal"]:
            # Taxes on actual settled firm deposits ONLY.
            for seller in range(N):
                tax_expected=.08*final[seller]*self.price[seller]
                paid=min(max(self.firms[seller],0.),tax_expected)
                self.firms[seller]-=paid
                self.treasury+=paid
                self.metrics["taxes_paid"]+=paid
        # Cash-conserving bank accounts, good inventories and seller feasibility.
        residual=abs(float(self.firms.sum()+self.household+
              self.treasury+self.escrow.sum()+self.bank-self.money0))
        goods_res=float(np.max(np.abs(before-consumed+shipments-self.stock)))
        seller_res=float(np.max(np.maximum(shipments.sum(axis=1)+final-q,0.)))
        assert residual<1e-8 and goods_res<1e-9 and seller_res<1e-9,("physical ledger",self.period,residual,goods_res,seller_res)
        assert min(self.firms.min(),self.stock.min(),self.household,self.treasury,
                   self.escrow.min())>=-1e-9
        loan=float(self.loans.sum()+self.invoice_loans.sum())
        m=self.metrics
        m["max_ledger_residual"]=max(m["max_ledger_residual"],residual)
        m["max_material_residual"]=max(m["max_material_residual"],goods_res)
        m["max_seller_residual"]=max(m["max_seller_residual"],seller_res)
        m["max_debt"]=max(m["max_debt"],loan)
        # Price-specific variable margin before loan costs; nominal.
        margin=self.price-self.A.T@self.price-wage
        if np.min(margin)<-1e-8 and not m["first_negative_margin_month"]:
            m["first_negative_margin_month"]=self.period
        return {"month":self.period,"production":float(q.mean()),
          "real_final_consumption":float(final.sum()),
          "nominal_paid_wages":float(wage*q.sum()),
          "nominal_paid_final":float(final@self.price),
          "mean_price":float(self.price.mean()),
          "min_nominal_margin":float(margin.min()),
          "loan_outstanding":loan,
          "household_real_affordability":float(final.sum()/max(q.sum(),1e-12)),
          "cash_residual":residual,"goods_residual":goods_res,
          "seller_residual":seller_res}

    def step(self):
        p,w=self.prices_and_wages()
        caps=np.divide(self.stock,self.A,out=np.full_like(self.A,np.inf),where=self.A>0)
        q=np.maximum(0.,np.minimum(1.,np.min(caps,axis=0)))
        need=np.maximum(q*(w+self.A.T@p)-self.firms,0.)
        self._prefunding=True
        for j in range(N):self.new_precredit+=self.borrow(j,float(need[j]*self.policy["prefinance_fraction"]))
        self._prefunding=False
        row=self.physical_step()
        wage=self.wage0*(1.+(.35 if self.policy["wage_index"] else 0.)*max(float(self.price.mean())-1.,0.))
        reserve=(self.A.T@self.price+wage)*self.policy["reserve_ratio"]
        paid_month=0.;orig_month=np.zeros(2)
        # Same received-origin eligibility for interest and principal. Direct
        # unspent proceeds and unused initial firm cash never service debt.
        eligible=(1,) if self.policy["repayment_origin"]=="opening_only" else (1,2)
        for j in range(N):
            debt=self.loans[j]+self.invoice_loans[j]
            available=lambda:float(sum(self.tags[j,k] for k in eligible))
            interest=min(max(self.firms[j]-reserve[j],0.),.003*debt,available())
            self.transfer(j,None,interest,"interest",eligible)
            self.metrics["interest_paid"]+=interest
            for v in sorted(self.vintages[j],key=lambda v:v["due"]):
                age=max(0,self.period-v["month"])
                target=max(0.,v["amount"]-v["original"]*max(0.,1-age/24),v["amount"]*self.policy["surplus_repay_fraction"])
                floor=reserve[j]*(1-self.policy["reserve_release"] if v["due"]<=self.period else 1.)
                amount=min(v["amount"],target,max(self.firms[j]-floor,0.),available())
                origin=self.transfer(j,None,amount,"principal",eligible)
                if amount>1e-12:self.events.append((self.period,"vintage_repay",int(j),v["id"],float(amount),float(origin[0]),float(origin[1])))
                v["amount"]-=amount
                (self.invoice_loans if v["restricted"] else self.loans)[j]-=amount
                self.metrics["loans_repaid"]+=amount;paid_month+=amount;orig_month+=origin
            self.vintages[j]=[v for v in self.vintages[j] if v["amount"]>1e-10]
        self.paid_origin+=orig_month
        if paid_month>0:self.debt_service_months+=1
        overdue=sum(v["amount"] for vs in self.vintages for v in vs if v["due"]<=self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        self.max_due_failure=max(self.max_due_failure,overdue)
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        diff=abs(debt-sum(v["amount"] for vs in self.vintages for v in vs))
        self.ledger_vintage_residual=max(self.ledger_vintage_residual,diff)
        self.max_debt_identity=max(self.max_debt_identity,abs(debt-self.gross_issued+self.metrics["loans_repaid"]))
        cash=abs(float(self.firms.sum()+self.household+self.bank-self.money0))
        assert max(diff,cash,self.max_debt_identity)<1e-8,("debt ledger",self.period,diff,cash,self.max_debt_identity)
        self.check()
        row.update(repayment_cash_actual=paid_month,opening_origin_repaid=float(orig_month[0]),credit_origin_repaid=float(orig_month[1]),overdue_principal=overdue,debt_after_waterfall=debt,origin_balances=self.tags.tolist(),retired_origins=self.retired.tolist(),gross_issued=self.gross_issued,bank_equity=self.equity(),bank_reserves=self.reserves,bank_deposits=float(self.firms.sum()+self.household),tag_residual=self.max_tag_residual,origin_residual=self.max_origin_residual)
        return row
def run(p,c,months=240):
    e=NetworkEconomy(p,c);rows=[e.step() for _ in range(months)];tail=rows[-12:]
    z=dict(production_last12=float(np.mean([r["production"] for r in tail])),real_consumption_last12=float(np.mean([r["real_final_consumption"] for r in tail])),minimum_unit_margin_last12=min(r["min_nominal_margin"] for r in tail),max_debt=e.max_intraday_debt,final_debt=float(e.loans.sum()+e.invoice_loans.sum()),paid_principal=float(e.paid_origin.sum()),supplier_cash_denied=e.metrics["cash_denied"],supplier_route_denied=e.metrics["route_denied"],max_cash_residual=e.metrics["max_ledger_residual"],max_goods_residual=e.metrics["max_material_residual"],max_seller_residual=e.metrics["max_seller_residual"],max_price=max(r["mean_price"] for r in rows),actual_debt_service_months=e.debt_service_months,matured_unpaid_debt_observed=e.highest_overdue,max_overdue_principal=e.highest_overdue,max_loan_vintage_residual=e.ledger_vintage_residual,prefinance_credit_actual=e.new_precredit,total_overdue_months=sum(r["overdue_principal"]>1e-9 for r in rows),gross_issued=e.gross_issued,bank_loss=0.,max_due_failure=e.max_due_failure,min_capital_ratio=e.min_ratio,max_funding_residual=e.max_funding_residual,max_provenance=max(e.max_tag_residual,e.max_origin_residual),max_debt_identity=e.max_debt_identity,refinanced=0.,opening_origin_repaid=float(e.paid_origin[0]),credit_origin_repaid=float(e.paid_origin[1]),credit_origin_retail=e.loan_retail,total_retail=e.total_retail,credit_origin_wages=e.loan_wages,total_wages=e.total_wages,opening_money=e.opening_total,months_below90=sum(r["production"]<.9 for r in rows))
    return z,rows,e.events
def main():
    serialization_selftest()
    with Path("v2_evidence/results_public/N6_G2LV2/policies.csv").open(newline="") as f:raw=list(csv.DictReader(f))
    base=[r for r in raw if r["stage"]=="fresh" and r["strict_pass"]=="1" and float(r["refi_fraction"])==0.]
    assert len(base)==54
    jobs=[]
    for r,rule,origin,pause in itertools.product(base,("proportional",),("received_any",),(True,)):
        p={k:float(r[k]) for k in ("credit_limit","reserve_ratio","surplus_repay_fraction","prefinance_fraction","capital","reserve_release")}
        p.update({k:r[k]=="True" for k in ("repay","bank_rail","instant","fiscal","invoice_credit","wage_index","wallet")})
        p.update(pricing=r["pricing"],resolve_default=False,attribution=rule,repayment_origin=origin,pause=pause)
        jobs.append((r["id"]+f"-{rule}-{origin}-{int(pause)}",p))
    assert len(jobs)==54
    # Smoke all six origin/attribution arms before the full experiment.
    # Full-duration smoke on a failed arm, with traceback on any error.
    run(jobs[0][1],FRESH[0],240)
    records=[];errors=[];winners=[];counts={"development":0,"fresh":0}
    with gzip.open(OUT/"traces.jsonl.gz","wt",compresslevel=3) as f:
        for stage,contexts in (("development",FRESH+NEW),("fresh",HOLD)):
            for ident,p in (jobs if stage=="development" else winners):
                try:
                    rs=[]
                    for i,c in enumerate(contexts):
                        z,rows,events=run(p,c);rs.append(z)
                        f.write(receipt_json(dict(stage=stage,id=ident,context=i,metrics=z,months=rows,events=events))+"\n");counts[stage]+=1
                    a=judge(rs)
                    for k in ("opening_origin_repaid","credit_origin_repaid","credit_origin_retail","total_retail","credit_origin_wages","total_wages","opening_money"):
                        a[k]=sum(r[k] for r in rs)
                    records.append(dict(stage=stage,id=ident,**p,**a))
                    if stage=="development" and a["strict_pass"]:winners.append((ident,p))
                except Exception as ex:
                    import traceback
                    errors.append(dict(stage=stage,id=ident,error=repr(ex),traceback=traceback.format_exc()))
                if (len(records)+len(errors))%18==0:print(stage,len(records),len(errors),flush=True)
    if records:
        with (OUT/"policies.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fresh=[r for r in records if r["stage"]=="fresh" and r["strict_pass"]]
    v=dict(expected=54,development=sum(r["stage"]=="development" for r in records),development_pass=len(winners),fresh_completed=sum(r["stage"]=="fresh" for r in records),fresh_pass=len(fresh),fresh_opening_only=sum(r["repayment_origin"]=="opening_only" for r in fresh),fresh_pause=sum(r["pause"] for r in fresh),counts=counts,errors=errors,original_N6=False,promotion="separate audit required")
    v["engineering"]=v["development"]==54 and v["fresh_completed"]==len(winners) and not errors and counts=={"development":54*8,"fresh":len(winners)*4}
    (OUT/"verdict.json").write_text(receipt_json(v));print(v,flush=True)
    if not v["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
