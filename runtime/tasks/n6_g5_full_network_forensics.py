"""G5a: complete public 104-sector mechanism factorial, NOT private source.
Each arm changes explicit mechanisms of the G3 common kernel, never A/P.
Record first binding constraint and sector paths; no synthetic four-sector tests.
"""
import argparse,csv,gzip,itertools,json,traceback,hashlib
from pathlib import Path
import numpy as np
from n6_g3_104sector_matched_pilot import Pilot,A,X,F,N,network,candidates,receipt_json
FACTORS=("gross_plan","equilibrium_scale","funded_income","stable_price","funded_demand")
class Forensic(Pilot):
    def __init__(self,p,P,shock,flags):
        super().__init__(p,P,shock,"forensic")
        self.flags=dict(zip(FACTORS,flags))
        self.ref=X.copy() if self.flags["equilibrium_scale"] else np.ones(N)
        self.plan=X.copy() if self.flags["gross_plan"] else F.copy()
        # Normalization intervention: equal aggregate starting cash and stocks
        # in both reference arms; only sector distribution differs.
        self.stock=A*self.ref[None,:]*1.5
        self.firms[:]=.35*self.ref
        self.tags[:N,0]=self.firms
        self.bank=-float(self.firms.sum()+self.household)
        self.initial_deposits=-self.bank
        self.reserves=self.initial_deposits+self.equity0
        self.opening_total=float(self.tags.sum())
        self.check()
        self.prev_price=np.ones(N)
        self.last_q=self.plan.copy()
        self.last_diag={}
    def prices_and_wages(self):
        # Stable G3 price mechanism or a bounded source-style pressure rule,
        # not an export of confidential private price equations.
        p,w=super().prices_and_wages()
        if self.flags["stable_price"]:return p,w
        planned_wage=.22*float(self.plan.sum())
        unit=planned_wage/max(float(self.last_q.sum()),1e-9)
        floor=self.inv@np.full(N,unit+.035)
        price=np.clip(np.maximum(self.prev_price,np.minimum(floor,2.5)),.5,2.5)
        return price,float(unit)
    def physical_step(self):
        self.period+=1
        self.price,wage=self.prices_and_wages()
        cap=np.divide(self.stock,A,out=np.full_like(A,np.inf),where=A>0)
        material=np.maximum(0.,np.minimum(self.plan,np.min(cap,axis=0)))
        if self.shock and 13<=self.period<=18:material[self.shock_sector]*=.6
        q=material.copy()
        opening=self.stock.copy()
        cash_before=self.firms.copy()
        # Declared payroll in the alternative is tied to planned, not actual,
        # output; no unpaid wage is credited to households.
        wages_due=q*wage if self.flags["funded_income"] else self.plan*.22
        paid=np.zeros(N)
        for a in range(N):
            due=float(wages_due[a])
            self.borrow(a,max(due-self.firms[a],0.))
            paid[a]=min(due,max(self.firms[a],0.))
            if self.flags["funded_income"] and wage>0:q[a]=min(q[a],paid[a]/wage)
            self.transfer(a,N,float(paid[a]),"wage")
            self.metrics["wages_paid"]+=float(paid[a])
        consumed=A*q[None,:]
        self.stock-=consumed
        needs=np.maximum(1.5*A*self.plan[None,:]-self.stock,0.)
        ships=np.zeros_like(A);remaining=q.copy()
        self._P=self.P0.copy()
        route0=self.metrics["route_denied"];cash0=self.metrics["cash_denied"]
        seller_short=0.
        for seller in range(N):
            total=float(needs[seller].sum())
            if total<=1e-12:continue
            allot=min(q[seller],total);seller_short+=total-allot
            for buyer in np.flatnonzero(needs[seller]>1e-12):
                got=self.invoice(seller,int(buyer),allot*needs[seller,buyer]/total)
                ships[seller,buyer]=got;remaining[seller]-=got
        self.stock+=ships
        demand=np.minimum(np.maximum(remaining,0.),F)
        # Both alternatives obey actual cash availability. The alternative
        # budget is a fixed nominal request independent of current income.
        requested=float(F@self.price) if self.flags["funded_demand"] else float(F.sum())
        budget=min(self.household,requested)
        final=demand*min(1.,budget/max(float(demand@self.price),1e-12))
        for seller,amount in enumerate(final*self.price):
            self.transfer(N,seller,float(amount),"retail")
        self.last_paid_sales=final*self.price
        self.metrics["final_paid_cash"]+=float(final@self.price)
        self.metrics["final_paid_units"]+=float(final.sum())
        cash=abs(float(self.firms.sum()+self.household+self.bank-self.money0))
        goods=float(np.max(abs(opening-consumed+ships-self.stock)))
        seller=float(np.max(np.maximum(ships.sum(axis=1)+final-q,0.)))
        assert max(cash,goods,seller)<1e-8 and min(self.stock.min(),self.firms.min(),self.household)>=-1e-9
        for key,val in (("max_ledger_residual",cash),("max_material_residual",goods),("max_seller_residual",seller)):self.metrics[key]=max(self.metrics[key],val)
        self.workforce=.75*self.workforce+.25*np.minimum(q/X,1.)
        sh=self.supplier_matrix/max(float(self.supplier_matrix.sum()),1e-30)
        margin=self.price-A.T@self.price-np.divide(paid,q,out=np.zeros(N),where=q>1e-12)
        self.last_q=q.copy()
        self.prev_price=np.clip(self.price*(1+.1*(F-final)/np.maximum(F,1e-12)),.5,2.5)
        diag=dict(plan_gap=float(np.maximum(X-self.plan,0.).sum()),material_gap=float(np.maximum(self.plan-material,0.).sum()),payroll_output_gap=float((material-q).sum()),unpaid_income=float((wages_due-paid).sum()),seller_shortage=float(seller_short),route_denial=float(self.metrics["route_denied"]-route0),invoice_cash_denial=float(self.metrics["cash_denied"]-cash0),unmet_nominal_spending=max(0.,requested-float(final@self.price)),input_limited=int(np.sum(material<self.plan-1e-9)),sector_material_cap=material.tolist(),sector_plan=self.plan.tolist(),sector_opening_cash=cash_before.tolist(),sector_payroll_due=wages_due.tolist(),sector_payroll_paid=paid.tolist(),sector_supplier_shortfall=(needs-ships).sum(axis=0).tolist(),sector_input_stock=self.stock.sum(axis=0).tolist())
        self.last_diag=diag
        return dict(month=self.period,production=float(q.sum()/X.sum()),real_final_consumption=float(final.sum()/F.sum()),nominal_paid_wages=float(paid.sum()),nominal_paid_final=float(final@self.price),mean_price=float(self.price.mean()),min_nominal_margin=float(margin.min()),employment=float(self.workforce.mean()),payment_hhi=float((sh**2).sum()),supplier_units=float(ships.sum()),cash_residual=cash,goods_residual=goods,seller_residual=seller,sector_output=q.tolist(),sector_consumption=final.tolist(),sector_cash=self.firms.tolist(),household_cash=self.household,physical_value_added=float(q.sum()-consumed.sum()),**diag)
    def step(self):
        # Preserve all positive vintage balances, including sub-1e-10
        # residuals. Repeated invoice-level rounding otherwise silently
        # deletes debt balances in the parent waterfall on dense networks.
        self.flow_by_kind={};self.supplier_matrix[:]=0.;self._inside_month=True
        p,w=self.prices_and_wages()
        cap=np.divide(self.stock,A,out=np.full_like(A,np.inf),where=A>0)
        q=np.maximum(0.,np.minimum(X,np.min(cap,axis=0)))
        if self.shock and 13<=self.period+1<=18:q[self.shock_sector]*=.6
        need=np.maximum(q*(w+A.T@p)-self.firms,0.)
        self._prefunding=True
        for a in range(N):self.new_precredit+=self.borrow(a,float(need[a]*self.policy["prefinance_fraction"]))
        self._prefunding=False
        row=self.physical_step()
        w=self.wage0*(1+(.35 if self.policy["wage_index"] else 0.)*max(float(self.price.mean())-1,0.))
        reserve=X*(A.T@self.price+w)*self.policy["reserve_ratio"]
        eligible=(1,2)
        origin=np.zeros(2)
        for a in range(N):
            debt=self.loans[a]+self.invoice_loans[a]
            available=lambda:float(sum(max(float(self.tags[a,z]),0.) for z in eligible))
            interest=min(max(self.firms[a]-reserve[a],0.),.003*debt,available())
            self.transfer(a,None,interest,"interest",eligible);self.metrics["interest_paid"]+=interest
            for vintage in sorted(self.vintages[a],key=lambda v:v["due"]):
                age=max(0,self.period-vintage["month"])
                target=max(0.,vintage["amount"]-vintage["original"]*max(0.,1-age/24),vintage["amount"]*self.policy["surplus_repay_fraction"])
                floor=reserve[a]*(1-self.policy["reserve_release"] if vintage["due"]<=self.period else 1.)
                amount=max(0.,min(vintage["amount"],target,max(self.firms[a]-floor,0.),available()))
                origin+=self.transfer(a,None,amount,"principal",eligible)
                vintage["amount"]-=amount
                (self.invoice_loans if vintage["restricted"] else self.loans)[a]-=amount
                self.metrics["loans_repaid"]+=amount
            self.vintages[a]=[v for v in self.vintages[a] if v["amount"]>0.]
        self.paid_origin+=origin
        overdue=sum(v["amount"] for vs in self.vintages for v in vs if v["due"]<=self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        vint=sum(v["amount"] for vs in self.vintages for v in vs)
        r1=abs(debt-vint);r2=abs(debt-self.gross_issued+self.metrics["loans_repaid"])
        assert max(r1,r2)<1e-8,("debt identity",self.period,r1,r2,debt,vint,self.gross_issued,self.metrics["loans_repaid"])
        self._inside_month=False;self.check();self.events.clear()
        row.update(debt=debt,overdue=overdue,bank_equity=self.equity(),bank_capital_ratio=self.min_ratio,opening_origin_repaid=float(origin[0]),credit_origin_repaid=float(origin[1]),origin_balances=self.tags.tolist(),retired_origins=self.retired.tolist(),origin_flow={k:v.tolist() for k,v in self.flow_by_kind.items()},tag_residual=self.max_tag_residual,origin_residual=self.max_origin_residual,funding_residual=self.max_funding_residual,debt_vintage_residual=r1,debt_flow_residual=r2,sector_cash=self.firms.tolist(),sector_debt=(self.loans+self.invoice_loans).tolist(),household_cash=self.household)
        return row
def main():
    pa=argparse.ArgumentParser();pa.add_argument("--network",required=True);pa.add_argument("--shock",type=int,required=True);pa.add_argument("--policy",type=int,required=True);args=pa.parse_args()
    P=network(args.network)
    chosen=candidates("v2_evidence/results_public/N6_G2LV2/policies.csv")
    ident,p=chosen[args.policy]
    out=Path("outputs/g5_forensics")/f"{args.network}_{args.shock}_{args.policy}";out.mkdir(parents=True,exist_ok=True)
    rows=[];errors=[]
    with gzip.open(out/"monthly.jsonl.gz","wt") as f:
        for flags in itertools.product((False,True),repeat=len(FACTORS)):
            arm="".join(str(int(x)) for x in flags)
            try:
                e=Forensic(p,P,bool(args.shock),flags)
                trace=[e.step() for _ in range(48)]
                tail=trace[-12:]
                first=next((r for r in trace if r["production"]<.9),None)
                gaps=("plan_gap","material_gap","payroll_output_gap","unpaid_income","seller_shortage","route_denial","invoice_cash_denial","unmet_nominal_spending")
                row=dict(arm=arm,policy=ident,network=args.network,shock=args.shock,**dict(zip(FACTORS,map(int,flags))),production=float(np.mean([r["production"] for r in tail])),consumption=float(np.mean([r["real_final_consumption"] for r in tail])),min_margin=min(r["min_nominal_margin"] for r in tail),max_overdue=max(r["overdue"] for r in trace),first_below90=first["month"] if first else 0,**{k:float(sum(r[k] for r in trace)) for k in gaps},**{"first_"+k:float(first[k]) if first else 0. for k in gaps})
                rows.append(row)
                f.write(receipt_json(dict(row=row,policy=p,months=trace))+"\n");f.flush()
                print(arm,row["production"],row["consumption"],flush=True)
            except Exception as ex:errors.append(dict(arm=arm,error=repr(ex),traceback=traceback.format_exc()))
    if rows:
        with (out/"summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    v=dict(expected=32,completed=len(rows),errors=errors,engineering=len(rows)==32 and not errors,source_original_certified=False,scope="authorized public 104-sector full-network forensic proxy, not actual private Test3",A_sha256=hashlib.sha256(A.tobytes()).hexdigest(),P_sha256=hashlib.sha256(P.tobytes()).hexdigest())
    (out/"verdict.json").write_text(receipt_json(v))
    if not v["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
