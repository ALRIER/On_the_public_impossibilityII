"""G2l: synthetic finite funded bank, scheduled vintage principal, explicit loss resolution.
No private source, no maturity extension, no rollover counted as cash repayment.
"""
import csv,itertools,json
from pathlib import Path
import numpy as np
from n6_g2k_exante_procurement_vintage_factorial import DatedProcurementEconomy,aggregate,gate,N
from n6_g2k_all273_longrun_exhaustive import policy
from n6_g2k_fresh_12_holdout_and_vintage_risk import selected,CONTEXTS
from n6_g2i_joint_price_household_finance_factorial import HOLDOUT_CONTEXTS
OUT=Path("outputs/n6_g2l"); OUT.mkdir(parents=True,exist_ok=True)
FRESH=(("isolated",18041,.65,.51,.20,True),("star",18043,.65,.51,.35,False),("complete",18047,.48,.51,.20,True),("isolated",18049,.48,.37,.35,False))
class BankEconomy(DatedProcurementEconomy):
    def __init__(self,p,c):
        super().__init__(p,c)
        # Explicit opening outside equity funding, fixed thereafter; inherited
        # negative bank settlement position is a deposit liability, not cash.
        self.initial_deposits=-self.bank
        self.equity0=p["capital"]
        self.loss=0.; self.min_capital_ratio=1.; self.max_funding_residual=0.
        self.max_due_failure=0.; self.rejected_credit=0.; self.max_cash_floor_shortfall=0.
        self.defaulted=np.zeros(N,dtype=bool)
    def equity(self):
        return self.equity0+self.metrics["interest_paid"]+self.metrics["bank_fee_paid"]-self.loss
    def borrow(self,j,needed,restricted=False):
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        # Fixed equity-funded lending capacity; no outside recapitalization.
        # Cash capacity = initial equity + accumulated paid bank revenue - net
        # advances (including written-off advances, which never return cash).
        liquidity=self.equity0+self.bank+self.initial_deposits
        capacity=max(0.,min(liquidity,self.equity()/.10-debt))
        allowed=0. if self.defaulted[j] else min(needed,capacity)
        self.rejected_credit+=max(needed-allowed,0.)
        paid=super().borrow(j,allowed,restricted)
        if paid>1e-12:
            self.vintages[j][-1]["original"]=paid
        return paid
    def _post_sales_waterfall(self):
        wage=self.wage0*(1.+(.35 if self.policy["wage_index"] else 0.)*max(float(self.price.mean())-1.,0.))
        reserve=(self.A.T@self.price+wage)*self.policy["reserve_ratio"]
        repaid=0.
        for j in range(N):
            debt=self.loans[j]+self.invoice_loans[j]
            if debt<=1e-12:continue
            free=max(self.firms[j]-reserve[j],0.)
            interest=min(free,.003*debt)
            self.firms[j]-=interest; self.bank+=interest; self.metrics["interest_paid"]+=interest
            # Straight-line vintage amortization, with maturity priority.
            # Reserve may be released only by the prespecified fraction.
            for v in sorted(self.vintages[j],key=lambda v:v["due"]):
                age=max(0,self.period-v["month"])
                target=max(0.,v["amount"]-v["original"]*max(0.,1-age/24))
                target=max(target,v["amount"]*self.policy["surplus_repay_fraction"])
                floor=reserve[j]*(1-self.policy["reserve_release"] if v["due"]<=self.period else 1.)
                paid=min(v["amount"],target,max(self.firms[j]-floor,0.))
                self.firms[j]-=paid;self.bank+=paid;v["amount"]-=paid
                (self.invoice_loans if v["restricted"] else self.loans)[j]-=paid
                self.metrics["loans_repaid"]+=paid;repaid+=paid
            for v in self.vintages[j]:
                if v["due"]<=self.period and v["amount"]>1e-9:
                    self.max_due_failure=max(self.max_due_failure,v["amount"])
                    # Explicit charge-off, not a payment; borrower excluded
                    # from subsequent credit. Retain loss and failure forever.
                    if self.policy["resolve_default"]:
                        amount=v["amount"];self.loss+=amount;self.defaulted[j]=True
                        (self.invoice_loans if v["restricted"] else self.loans)[j]-=amount
                        v["amount"]=0.
            self.vintages[j]=[v for v in self.vintages[j] if v["amount"]>1e-10]
        if repaid>0:self.debt_service_months+=1
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        overdue=sum(v["amount"] for vs in self.vintages for v in vs if v["due"]<=self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        diff=abs(debt-sum(v["amount"] for vs in self.vintages for v in vs))
        cash=abs(float(self.firms.sum()+self.household+self.treasury+self.escrow.sum()+self.bank-self.money0))
        liquidity=self.equity0+self.bank+self.initial_deposits
        balance=abs(liquidity+debt-self.equity())
        self.max_funding_residual=max(self.max_funding_residual,balance)
        self.min_capital_ratio=min(self.min_capital_ratio,self.equity()/max(debt,1e-12))
        assert diff<1e-8 and cash<1e-8 and balance<1e-8 and liquidity>=-1e-8
        self.ledger_vintage_residual=max(self.ledger_vintage_residual,diff)
        return {"repayment_cash_actual":repaid,"protected_cash_reserve_total":float(reserve.sum()),"debt_after_waterfall":debt,"overdue_principal":overdue,"loan_vintage_residual":diff,"waterfall_ledger_residual":cash,"bank_equity":self.equity(),"bank_liquidity":liquidity,"bank_loss":self.loss,"max_due_failure":self.max_due_failure}
def run(p,c):
    e=BankEconomy(p,c); rows=[e.step() for _ in range(240)];last=rows[-12:]
    return dict(production_last12=float(np.mean([x["production"] for x in last])),real_consumption_last12=float(np.mean([x["real_final_consumption"] for x in last])),minimum_unit_margin_last12=min(x["min_nominal_margin"] for x in last),max_debt=e.metrics["max_debt"],final_debt=float(e.loans.sum()+e.invoice_loans.sum()),paid_principal=e.metrics["loans_repaid"],supplier_cash_denied=e.metrics["cash_denied"],supplier_route_denied=e.metrics["route_denied"],max_cash_residual=e.metrics["max_ledger_residual"],max_goods_residual=e.metrics["max_material_residual"],max_seller_residual=e.metrics["max_seller_residual"],max_price=max(x["mean_price"] for x in rows),actual_debt_service_months=e.debt_service_months,matured_unpaid_debt_observed=e.highest_overdue,max_overdue_principal=e.highest_overdue,max_loan_vintage_residual=e.ledger_vintage_residual,prefinance_credit_actual=e.new_precredit,total_overdue_months=sum(x["overdue_principal"]>1e-9 for x in rows),gross_issued=e.gross_issued,bank_loss=e.loss,max_due_failure=e.max_due_failure,min_capital_ratio=e.min_capital_ratio,max_funding_residual=e.max_funding_residual)
def evaluate(p,contexts):
    rs=[run(p,c) for c in contexts]; a=aggregate(rs)
    a.update(bank_loss=max(r["bank_loss"] for r in rs),max_due_failure=max(r["max_due_failure"] for r in rs),min_capital_ratio=min(r["min_capital_ratio"] for r in rs),max_funding_residual=max(r["max_funding_residual"] for r in rs))
    a["old_pass"]=int(gate(a));a["strict_pass"]=int(gate(a) and a["max_due_failure"]<1e-8 and a["bank_loss"]<1e-8 and a["min_capital_ratio"]>=.10-1e-9 and a["max_funding_residual"]<1e-8)
    return a,rs
def save(name,rows):
    if rows:
        with (OUT/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    records=[];cases=[];errors=[];winners=[];fresh=[];fresh_cases=[]
    for r,capital,release,rate,default in itertools.product(selected,(4.,8.,16.),(0.,.5,1.),(.08,.2,.4),(False,True)):
        p={**policy(r),"capital":capital,"reserve_release":release,"surplus_repay_fraction":rate,"resolve_default":default}
        ident=f'{r["id"]}-{capital}-{release}-{rate}-{int(default)}'
        try:
            a,rs=evaluate(p,HOLDOUT_CONTEXTS+CONTEXTS)
            records.append({"id":ident,"parent":r["id"],**p,**a})
            cases.extend({"id":ident,"context":i,**z} for i,z in enumerate(rs))
            if a["strict_pass"]:winners.append((ident,p))
        except Exception as e:errors.append({"id":ident,"error":repr(e)})
        if (len(records)+len(errors))%36==0:print(len(records),len(errors),flush=True)
    save("all_policies.csv",records);save("all_contexts.csv",cases)
    for ident,p in winners:
        try:
            a,rs=evaluate(p,FRESH);fresh.append({"id":ident,**p,**a})
            fresh_cases.extend({"id":ident,"context":i,**z} for i,z in enumerate(rs))
        except Exception as e:errors.append({"id":ident,"error":repr(e)})
    save("fresh_policies.csv",fresh);save("fresh_contexts.csv",fresh_cases);save("errors.csv",errors)
    verdict={"scope":"public synthetic only","original_N6":False,"expected":648,"completed":len(records),"development_contexts":len(cases),"strict_development":len(winners),"fresh_completed":len(fresh),"strict_fresh":sum(x["strict_pass"] for x in fresh),"errors":errors,"engineering":len(records)==648 and len(cases)==648*8 and len(fresh)==len(winners) and not errors}
    (OUT/"verdict.json").write_text(json.dumps(verdict,indent=2));print(verdict)
    if not verdict["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
