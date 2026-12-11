"""G2l-v2: conservative firm cash provenance and explicitly funded refinancing.
Public synthetic only. Preserve G2l; never promote original Test3 automatically.
"""
import csv,json,itertools,gzip
from pathlib import Path
import numpy as np
from n6_g2l_funded_bank_amortization import BankEconomy, FRESH, N, aggregate, gate
from n6_g2k_fresh_12_holdout_and_vintage_risk import CONTEXTS
from n6_g2i_joint_price_household_finance_factorial import HOLDOUT_CONTEXTS, Economy
OUT=Path("outputs/n6_g2lv2"); OUT.mkdir(parents=True,exist_ok=True)
NEW=(("isolated",29011,.65,.51,.20,True),("star",29021,.65,.51,.35,True),("complete",29023,.48,.51,.20,False),("isolated",29027,.48,.37,.35,False))
class ProvenanceEconomy(BankEconomy):
    def __init__(self,p,c):
        super().__init__(p,c)
        # Opening settlement asset explicitly backed by household/firm deposit liabilities.
        # Outside equity investor transfers existing external settlement assets at t=0 only.
        self.opening_reserves=self.initial_deposits+self.equity0
        self.outside_investor_assets=-self.equity0
        self.credit_cash=np.zeros(N)
        self.opening_cash=self.firms.copy()
        self.operating_cash=np.zeros(N)
        self.last_firms=self.firms.copy()
        self.new_credit=np.zeros(N)
        self.own_paid=0.; self.refinanced=0.; self.max_provenance=0.
        self.max_refinance_failure=0.; self.max_debt_identity=0.
        self.refi_count=0; self.vintage_id=0; self.events=[]
        self.minimum_reserves=self.opening_reserves
        self.minimum_ratio=1.
    def sync(self):
        # Between hooks the inherited engine executes real wage, supplier and
        # retail transfers. Debits consume loan cash first, then opening cash,
        # then operating receipts. Positive net changes count as receipts.
        # Supplier invoice hooks isolate each transaction; wage and retail
        # transfers occur between hooks with no hidden netting of opposite signs.
        delta=self.firms-self.last_firms
        for j,x in enumerate(delta):
            if x>=0:self.operating_cash[j]+=x
            else:
                rem=-x
                for bucket in (self.credit_cash,self.opening_cash,self.operating_cash):
                    q=min(rem,bucket[j]);bucket[j]-=q;rem-=q
                assert rem<1e-8
        self.last_firms=self.firms.copy()
        self.check_tags()
    def check_tags(self):
        r=float(np.max(np.abs(self.firms-self.credit_cash-self.opening_cash-self.operating_cash)))
        self.max_provenance=max(self.max_provenance,r)
        assert r<1e-8 and min(self.credit_cash.min(),self.opening_cash.min(),self.operating_cash.min())>=-1e-8
    def bank_check(self):
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        deposits=float(self.firms.sum()+self.household+self.treasury+self.escrow.sum())
        # Settlement reserve assets held fixed: transfers within bank move deposit
        # liabilities; equity and credit creation/destruction reconcile assets.
        # Extra conservative funded-credit constraint retained from G2l.
        reserves=self.opening_reserves
        identity=abs(reserves+debt-deposits-self.equity())
        self.max_funding_residual=max(self.max_funding_residual,identity)
        self.minimum_reserves=min(self.minimum_reserves,reserves)
        self.minimum_ratio=min(self.minimum_ratio,self.equity()/max(debt,1e-12))
        assert identity<1e-8
        return debt,deposits
    def borrow(self,j,needed,restricted=False):
        self.sync()
        paid=super().borrow(j,needed,restricted)
        self.credit_cash[j]+=paid;self.new_credit[j]+=paid
        self.last_firms=self.firms.copy()
        if paid>1e-12:
            v=self.vintages[j][-1];self.vintage_id+=1;v.update(id=self.vintage_id,refinanced=False)
            self.events.append((self.period+int(self._prefunding),j,"draw",v["id"],paid))
        self.check_tags();self.bank_check()
        return paid
    def invoice(self,seller,buyer,ask):
        self.sync()
        result=super().invoice(seller,buyer,ask)
        self.sync();self.bank_check()
        return result
    def _post_sales_waterfall(self):
        self.sync()
        wage=self.wage0*(1.+(.35 if self.policy["wage_index"] else 0.)*max(float(self.price.mean())-1.,0.))
        reserve=(self.A.T@self.price+wage)*self.policy["reserve_ratio"]
        paid_month=0.;refi_month=0.
        for j in range(N):
            debt=self.loans[j]+self.invoice_loans[j]
            interest=min(max(self.firms[j]-reserve[j],0.),.003*debt,self.operating_cash[j])
            self.firms[j]-=interest;self.operating_cash[j]-=interest;self.bank+=interest;self.metrics["interest_paid"]+=interest
            for v in sorted(self.vintages[j],key=lambda x:x["due"]):
                age=max(0,self.period-v["month"])
                target=max(0.,v["amount"]-v["original"]*max(0.,1-age/24),v["amount"]*self.policy["surplus_repay_fraction"])
                floor=reserve[j]*(1-self.policy["reserve_release"] if v["due"]<=self.period else 1.)
                # Never repay from opening capital or unspent loan proceeds.
                # Conservative no-new-draw arm also excludes same-period borrowing.
                eligible=self.operating_cash[j] if (not self.policy["no_draw_month"] or self.new_credit[j]<1e-10) else 0.
                cash=min(v["amount"],target,max(self.firms[j]-floor,0.),eligible)
                self.firms[j]-=cash;self.operating_cash[j]-=cash;self.bank+=cash;v["amount"]-=cash
                (self.invoice_loans if v["restricted"] else self.loans)[j]-=cash
                self.metrics["loans_repaid"]+=cash;self.own_paid+=cash;paid_month+=cash
                if cash>1e-12:self.events.append((self.period,j,"operating_repay",v["id"],cash))
            replacement=[]
            for v in self.vintages[j]:
                if v["due"]>self.period or v["amount"]<=1e-9:continue
                # Explicit same-bank contractual refinance: no cash created or
                # principal payment claimed. At most once per original vintage,
                # limited by cumulative original-principal fraction and debt cap.
                amount=v["amount"]
                can=(self.policy["refi_fraction"]>0 and not v["refinanced"] and amount<=v["original"]*self.policy["refi_fraction"]+1e-10)
                if can:
                    self.vintage_id+=1
                    replacement.append(dict(month=self.period,due=self.period+24,amount=amount,original=amount,restricted=v["restricted"],id=self.vintage_id,refinanced=True))
                    self.events.append((self.period,j,"refinance_old",v["id"],amount))
                    self.events.append((self.period,j,"refinance_new",self.vintage_id,amount))
                    self.refinanced+=amount;refi_month+=amount;self.refi_count+=1;v["amount"]=0.
                else:self.max_due_failure=max(self.max_due_failure,amount)
            self.vintages[j]=[v for v in self.vintages[j] if v["amount"]>1e-10]+replacement
        self.last_firms=self.firms.copy();self.check_tags()
        debt,deposits=self.bank_check()
        overdue=sum(v["amount"] for vs in self.vintages for v in vs if v["due"]<=self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        diff=abs(debt-sum(v["amount"] for vs in self.vintages for v in vs))
        self.ledger_vintage_residual=max(self.ledger_vintage_residual,diff)
        debt_identity=abs(debt-self.gross_issued+self.own_paid)
        self.max_debt_identity=max(self.max_debt_identity,debt_identity)
        cash=abs(float(self.firms.sum()+self.household+self.treasury+self.escrow.sum()+self.bank-self.money0))
        assert diff<1e-8 and cash<1e-8 and debt_identity<1e-8
        if paid_month>0:self.debt_service_months+=1
        self.min_capital_ratio=self.minimum_ratio
        return dict(repayment_cash_actual=paid_month,protected_cash_reserve_total=float(reserve.sum()),debt_after_waterfall=debt,overdue_principal=overdue,loan_vintage_residual=diff,waterfall_ledger_residual=cash,refinance=refi_month,operating_cash=float(self.operating_cash.sum()),loan_cash=float(self.credit_cash.sum()),opening_cash=float(self.opening_cash.sum()),deposits=deposits,bank_reserves=self.opening_reserves,bank_equity=self.equity())
    def step(self):
        self.new_credit[:]=0
        return super().step()
def run(p,c):
    e=ProvenanceEconomy(p,c); rows=[e.step() for _ in range(240)];last=rows[-12:]
    z=dict(production_last12=float(np.mean([x["production"] for x in last])),real_consumption_last12=float(np.mean([x["real_final_consumption"] for x in last])),minimum_unit_margin_last12=min(x["min_nominal_margin"] for x in last),max_debt=e.metrics["max_debt"],final_debt=float(e.loans.sum()+e.invoice_loans.sum()),paid_principal=e.own_paid,supplier_cash_denied=e.metrics["cash_denied"],supplier_route_denied=e.metrics["route_denied"],max_cash_residual=e.metrics["max_ledger_residual"],max_goods_residual=e.metrics["max_material_residual"],max_seller_residual=e.metrics["max_seller_residual"],max_price=max(x["mean_price"] for x in rows),actual_debt_service_months=e.debt_service_months,matured_unpaid_debt_observed=e.highest_overdue,max_overdue_principal=e.highest_overdue,max_loan_vintage_residual=e.ledger_vintage_residual,prefinance_credit_actual=e.new_precredit,total_overdue_months=sum(x["overdue_principal"]>1e-9 for x in rows),gross_issued=e.gross_issued,bank_loss=e.loss,max_due_failure=e.max_due_failure,min_capital_ratio=e.minimum_ratio,max_funding_residual=e.max_funding_residual,max_provenance=e.max_provenance,max_debt_identity=e.max_debt_identity,refinanced=e.refinanced,refi_count=e.refi_count,months_below90=sum(x["production"]<.9 for x in rows))
    return z,rows,e.events
def judge(rs):
    a=aggregate(rs)
    for k in ("max_due_failure","max_funding_residual","max_provenance","max_debt_identity","bank_loss"):
        a[k]=max(r[k] for r in rs)
    a["min_capital_ratio"]=min(r["min_capital_ratio"] for r in rs)
    a["total_refinanced"]=sum(r["refinanced"] for r in rs)
    a["strict_pass"]=int(gate(a) and all(a[k]<1e-8 for k in ("max_due_failure","max_funding_residual","max_provenance","max_debt_identity","bank_loss")) and a["min_capital_ratio"]>=.1-1e-9)
    return a
def json_numpy(value):
    """Convert NumPy scalar/array receipts losslessly; reject unknown objects."""
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError("Unsupported JSON receipt type: "+type(value).__name__)

def receipt_json(value):
    return json.dumps(value,default=json_numpy,allow_nan=False,separators=(",",":"))

def serialization_selftest():
    example={"count":np.int64(240),"float":np.float64(.25),"flag":np.bool_(True),"arr":np.array([1,2],dtype=np.int64)}
    assert json.loads(receipt_json(example))=={"count":240,"float":.25,"flag":True,"arr":[1,2]}
    try:receipt_json({"bad":float("nan")})
    except ValueError:pass
    else:raise AssertionError("Nonfinite receipts accepted")

def main():
    serialization_selftest()
    root=Path("g2l_evidence/results_public/N6_G2L")
    with (root/"fresh_policies.csv").open(newline="") as f:raw=list(csv.DictReader(f))
    assert len(raw)==108
    # Default switch duplicates are immaterial for no-loss candidates; freeze 54.
    unique=[r for r in raw if r["resolve_default"]=="False"]
    assert len(unique)==54
    configs=[]
    for r,refi,no_draw in itertools.product(unique,(0.,.25,.5),(False,True)):
        p={k:float(r[k]) for k in ("credit_limit","reserve_ratio","surplus_repay_fraction","prefinance_fraction","capital","reserve_release")}
        p.update({k:r[k]=="True" for k in ("repay","bank_rail","instant","fiscal","invoice_credit","wage_index","wallet")})
        p.update(pricing=r["pricing"],resolve_default=False,refi_fraction=refi,no_draw_month=no_draw)
        configs.append((r["id"]+f"-r{refi}-n{int(no_draw)}",p))
    assert len(configs)==324
    records=[];errors=[];winners=[];receipt_counts={"development":0,"fresh":0}
    with gzip.open(OUT/"monthly_and_vintages.jsonl.gz","wt") as trace:
        for stage,contexts in (("development",HOLDOUT_CONTEXTS+CONTEXTS+FRESH),("fresh",NEW)):
            jobs=configs if stage=="development" else winners
            for ident,p in jobs:
                try:
                    rs=[]
                    for i,c in enumerate(contexts):
                        z,rows,events=run(p,c);rs.append(z)
                        trace.write(receipt_json(dict(stage=stage,id=ident,context=i,metrics=z,months=rows,events=events))+"\n")
                        receipt_counts[stage]+=1
                    a=judge(rs);records.append(dict(stage=stage,id=ident,**p,**a))
                    if stage=="development" and a["strict_pass"]:winners.append((ident,p))
                except Exception as ex:errors.append(dict(stage=stage,id=ident,error=repr(ex)))
                if (len(records)+len(errors))%18==0:print(stage,len(records),len(errors),flush=True)
    if records:
        with (OUT/"policies.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fresh=[r for r in records if r["stage"]=="fresh"]
    verdict=dict(expected=324,development=sum(r["stage"]=="development" for r in records),development_pass=len(winners),fresh_completed=len(fresh),fresh_pass=sum(r["strict_pass"] for r in fresh),fresh_no_refinance_pass=sum(r["strict_pass"] and r["total_refinanced"]<1e-8 for r in fresh),fresh_no_draw_month_pass=sum(r["strict_pass"] and r["no_draw_month"] for r in fresh),errors=errors,original_N6=False,promotion="requires independent audit")
    verdict["receipt_counts"]=receipt_counts
    verdict["engineering"]=verdict["development"]==324 and len(fresh)==len(winners) and not errors and receipt_counts=={"development":324*12,"fresh":len(winners)*4}
    (OUT/"verdict.json").write_text(json.dumps(verdict,indent=2,default=json_numpy,allow_nan=False));print(verdict,flush=True)
    if not verdict["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
