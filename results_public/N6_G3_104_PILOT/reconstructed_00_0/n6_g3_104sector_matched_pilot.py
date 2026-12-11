"""G3: public original 104-sector technology, matched mechanism pilot.
Existing public neutral kernel is not the private source Test3 engine.
All public inputs already authorized; no new private inputs.
"""
import csv,gzip,json,hashlib,itertools,traceback,argparse
from pathlib import Path
import numpy as np
import runtime.tasks.n5_clearing_engine as legacy
from runtime.tasks.n5_review_proofs import baseline6,simple10,metrics
import n6_g2i_joint_price_household_finance_factorial as i
import n6_g2j_joint_cashflow_waterfall_factorial as j
import n6_g2k_exante_procurement_vintage_factorial as k
import n6_g2l_funded_bank_amortization as l
import n6_g2lv3_correction54 as v3
from n6_g2lv2_provenance_refinance import receipt_json
N=104
for mod in (i,j,k,l,v3):mod.N=N
DATA=Path("public_bundle/n5_v1")
def read(name):return json.loads((DATA/name).read_text())
M=read("m001.json");T=read("t001.json")
A=np.array(M["M001"],float)
X,F=legacy.equilibrium(A)
# Common monetary/quantity units: average reference sector output equals one.
scale=N/float(X.sum());X*=scale;F*=scale
assert A.shape==(N,N) and np.all(X>0) and np.max(abs(X-A@X-F))<1e-9
BANDS=np.array([v["T"] for v in T["M201"]])
def network(arm):
    if arm=="inherited":return baseline6(A,M["I001"])
    P,D,_,_=simple10(A,M["V002"][int(arm.split("_")[1])])
    mm=np.asarray(metrics(P))
    assert np.all(mm>=BANDS[:,1]) and np.all(mm<=BANDS[:,2])
    assert np.allclose(D.sum(axis=0),A.sum(axis=0),atol=1e-10)
    return P
# Real A, not an artificial 104-sector matrix. Install public input hooks before
# superclass initialization so all cash tags and initial stocks match.
i.matrix=lambda seed,load:A.copy()
class Pilot(v3.NetworkEconomy):
    def __init__(self,p,P,shock,arm):
        i.graph=lambda name:P.copy()
        # same opening cash, initial inventory, wage, and external bank capital
        # in both common-kernel arms. Scale firm cash and bank capital by output.
        super().__init__(p,("public_original_A",61013,0.,.22,.35,shock))
        self.arm=arm;self.shock=shock;self.stock=A*X[None,:]*1.5
        self.firms[:]=.35*X
        self.household=2.3*.35*N/4.
        self.bank=-float(self.firms.sum()+self.household)
        self.initial_deposits=-self.bank;self.reserves=self.initial_deposits+self.equity0
        self.tags[:]=0.;self.tags[:N,0]=self.firms;self.tags[N,0]=self.household
        self.opening_total=float(self.tags.sum())
        self.events=[];self.flow_by_kind={};self.supplier_matrix=np.zeros_like(A)
        self.inv=np.linalg.inv(np.eye(N)-A.T)
        self.shock_sector=int(np.argmax(X))
        self.workforce=np.ones(N)
        self.check()
    def prices_and_wages(self):
        p=np.ones(N);idx=.35 if self.policy["wage_index"] else 0.
        for _ in range(10):
            w=self.wage0*(1+idx*max(float(p.mean())-1.,0.))
            cost=self.inv@np.full(N,w+.035)
            frac={"fixed":0.,"partial":.55,"cost_plus":1.}[self.policy["pricing"]]
            nxt=np.clip(1+frac*(cost-1),.5,2.5)
            delta=np.max(abs(nxt-p));p=nxt
            if delta<1e-10:break
        return p,self.wage0*(1+idx*max(float(p.mean())-1.,0.))
    def transfer(self,src,dst,amount,kind,eligible=None):
        origin=super().transfer(src,dst,amount,kind,eligible)
        if amount>0:
            a=self.flow_by_kind.setdefault(kind,np.zeros(2));a+=origin
            if kind=="supplier":self.supplier_matrix[dst,src]+=amount
            # Monthly origin and sector state preserved; avoid multi-GB event list.
            if self.events and self.events[-1][1]==kind:self.events.pop()
        return origin
    def check(self):
        # Keep all existing 1e-8 identities, but check at month boundaries
        # instead of after every invoice draw; record actual intra-month peak.
        if getattr(self,"_inside_month",False):
            debt=float(self.loans.sum()+self.invoice_loans.sum())
            self.max_intraday_debt=max(self.max_intraday_debt,debt)
            self.min_ratio=min(self.min_ratio,self.equity()/max(debt,1e-12))
            return
        return super().check()
    def physical_step(self):
        self.period+=1
        self.price,wage=self.prices_and_wages()
        cap=np.divide(self.stock,A,out=np.full_like(A,np.inf),where=A>0)
        q=np.maximum(0.,np.minimum(X,np.min(cap,axis=0)))
        if self.shock and 13<=self.period<=18:q[self.shock_sector]*=.6
        for a in range(N):
            self.borrow(a,max(q[a]*wage-self.firms[a],0.))
            q[a]=min(q[a],max(self.firms[a],0.)/wage)
            self.transfer(a,N,q[a]*wage,"wage")
            self.metrics["wages_paid"]+=q[a]*wage
        before=self.stock.copy();consumed=A*q[None,:];self.stock-=consumed
        needs=np.maximum(1.5*A*X[None,:]-self.stock,0.)
        shipments=np.zeros_like(A);remaining=q.copy();self._P=self.P0.copy()
        for seller in range(N):
            total=float(needs[seller].sum())
            if total<=1e-12:continue
            allot=min(q[seller],total)
            for buyer in np.flatnonzero(needs[seller]>1e-12):
                got=self.invoice(seller,int(buyer),allot*needs[seller,buyer]/total)
                shipments[seller,buyer]=got;remaining[seller]-=got
        self.stock+=shipments
        # Same final demand rule in both matched arms; no free household income.
        demand=np.minimum(np.maximum(remaining,0.),F)
        budget=self.household*(1. if self.policy["wallet"] else .55)
        final=demand*min(1.,budget/max(float(demand@self.price),1e-12))
        for seller,amount in enumerate(final*self.price):self.transfer(N,seller,float(amount),"retail")
        self.last_paid_sales=final*self.price
        self.metrics["final_paid_cash"]+=float(final@self.price)
        self.metrics["final_paid_units"]+=float(final.sum())
        cash=abs(float(self.firms.sum()+self.household+self.bank-self.money0))
        goods=float(np.max(abs(before-consumed+shipments-self.stock)))
        seller=float(np.max(np.maximum(shipments.sum(axis=1)+final-q,0.)))
        assert max(cash,goods,seller)<1e-8 and min(self.stock.min(),self.firms.min(),self.household)>=-1e-9,(self.period,cash,goods,seller)
        for key,val in (("max_ledger_residual",cash),("max_material_residual",goods),("max_seller_residual",seller)):self.metrics[key]=max(self.metrics[key],val)
        margin=self.price-A.T@self.price-wage
        self.workforce=.75*self.workforce+.25*q/X
        shares=self.supplier_matrix/max(float(self.supplier_matrix.sum()),1e-30)
        return dict(month=self.period,production=float(q.sum()/X.sum()),real_final_consumption=float(final.sum()/F.sum()),nominal_paid_wages=float(wage*q.sum()),nominal_paid_final=float(final@self.price),mean_price=float(self.price.mean()),min_nominal_margin=float(margin.min()),employment=float(self.workforce.mean()),payment_hhi=float((shares**2).sum()),supplier_units=float(shipments.sum()),cash_residual=cash,goods_residual=goods,seller_residual=seller,sector_output=q.tolist(),sector_consumption=final.tolist(),sector_cash=self.firms.tolist(),household_cash=self.household,physical_value_added=float((q-consumed.sum(axis=1)).sum()))
    def step(self):
        self.flow_by_kind={};self.supplier_matrix[:]=0.;self._inside_month=True
        # Existing v3 step assumes unit reference q and reserve; substitute
        # correct reference-scaled ex-ante costs and dated servicing below.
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
        paid=0.;origin=np.zeros(2)
        for a in range(N):
            debt=self.loans[a]+self.invoice_loans[a]
            available=lambda:float(sum(self.tags[a,z] for z in eligible))
            interest=min(max(self.firms[a]-reserve[a],0.),.003*debt,available())
            self.transfer(a,None,interest,"interest",eligible);self.metrics["interest_paid"]+=interest
            for vintage in sorted(self.vintages[a],key=lambda v:v["due"]):
                age=max(0,self.period-vintage["month"])
                target=max(0.,vintage["amount"]-vintage["original"]*max(0.,1-age/24),vintage["amount"]*self.policy["surplus_repay_fraction"])
                floor=reserve[a]*(1-self.policy["reserve_release"] if vintage["due"]<=self.period else 1.)
                amount=min(vintage["amount"],target,max(self.firms[a]-floor,0.),available())
                origin+=self.transfer(a,None,amount,"principal",eligible)
                vintage["amount"]-=amount
                (self.invoice_loans if vintage["restricted"] else self.loans)[a]-=amount
                self.metrics["loans_repaid"]+=amount;paid+=amount
            self.vintages[a]=[v for v in self.vintages[a] if v["amount"]>1e-10]
        self.paid_origin+=origin
        overdue=sum(v["amount"] for vs in self.vintages for v in vs if v["due"]<=self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        debt=float(self.loans.sum()+self.invoice_loans.sum())
        vint=sum(v["amount"] for vs in self.vintages for v in vs)
        assert abs(debt-vint)<1e-8 and abs(debt-self.gross_issued+self.metrics["loans_repaid"])<1e-8
        self._inside_month=False;self.check()
        self.events.clear()
        row.update(debt=debt,overdue=overdue,bank_equity=self.equity(),bank_capital_ratio=self.min_ratio,opening_origin_repaid=float(origin[0]),credit_origin_repaid=float(origin[1]),origin_balances=self.tags.tolist(),retired_origins=self.retired.tolist(),origin_flow={k:v.tolist() for k,v in self.flow_by_kind.items()},tag_residual=self.max_tag_residual,origin_residual=self.max_origin_residual,funding_residual=self.max_funding_residual,sector_cash=self.firms.tolist(),sector_debt=(self.loans+self.invoice_loans).tolist(),household_cash=self.household)
        return row
def candidates(path):
    with open(path,newline="") as f:rows=list(csv.DictReader(f))
    base=[r for r in rows if r["stage"]=="fresh" and r["strict_pass"]=="1" and float(r["refi_fraction"])==0]
    assert len(base)==54
    # Pre-specified stratified pilot: highest worst synthetic consumption within
    # each capital x amortization stratum, ties by ID. Not fitted to real A.
    chosen=[]
    for cap,rate in itertools.product((4.,8.,16.),(.08,.2,.4)):
        rr=[r for r in base if float(r["capital"])==cap and float(r["surplus_repay_fraction"])==rate]
        assert rr
        r=sorted(rr,key=lambda r:(-float(r["worst_real_consumption"]),r["id"]))[0]
        p={k:float(r[k]) for k in ("credit_limit","reserve_ratio","surplus_repay_fraction","prefinance_fraction","capital","reserve_release")}
        p.update({k:r[k]=="True" for k in ("repay","bank_rail","instant","fiscal","invoice_credit","wage_index","wallet")})
        p.update(pricing=r["pricing"],resolve_default=False,attribution="proportional",repayment_origin="received_any",pause=False)
        p["capital"]*=N/4. # explicit scale conversion; no estimated real bank capitalization
        chosen.append((r["id"],p))
    return chosen
def summarize(rows):
    tail=rows[-12:];mean=lambda key:float(np.mean([r[key] for r in tail]))
    return dict(production=mean("production"),consumption=mean("real_final_consumption"),employment=mean("employment"),payment_hhi=mean("payment_hhi"),supplier_units=mean("supplier_units"),min_margin=min(r["min_nominal_margin"] for r in tail),peak_debt=max(r["debt"] for r in rows),max_overdue=max(r["overdue"] for r in rows),min_capital_ratio=min(r["bank_capital_ratio"] for r in rows),max_accounting_residual=max(max(r["tag_residual"],r["origin_residual"],r["funding_residual"],r["cash_residual"],r["goods_residual"],r["seller_residual"]) for r in rows),opening_origin_repaid=sum(r["opening_origin_repaid"] for r in rows),credit_origin_repaid=sum(r["credit_origin_repaid"] for r in rows))
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--network",required=True);parser.add_argument("--shock",type=int,required=True);a=parser.parse_args()
    P=network(a.network);out=Path("outputs/g3_pilot")/f"{a.network}_{a.shock}";out.mkdir(parents=True,exist_ok=True)
    chosen=candidates("v2_evidence/results_public/N6_G2LV2/policies.csv")
    rows=[];errors=[]
    # Benchmark existing unmodified public neutral kernel, not claimed to be
    # matched on endogenous mechanism parameters; same A/P, shock and horizon.
    old=legacy.run(A,P,seed=61013,periods=48,shock_severity=.4 if a.shock else 0.,shock_source=int(np.argmax(X)),shock_start=12,shock_length=6,inventory_months=1.5,wage_fraction=.22,credit_fraction=3.,payment_capacity_policy="legacy_intensity")
    (out/"existing_public_engine_benchmark.json").write_text(receipt_json(old))
    with gzip.open(out/"monthly.jsonl.gz","wt") as f:
        for ident,p in chosen:
            for arm in ("matched_control","enhanced"):
                pol=dict(p)
                if arm=="matched_control":pol.update(pricing="fixed",bank_rail=False,prefinance_fraction=0.,wage_index=False,invoice_credit=False)
                try:
                    e=Pilot(pol,P,bool(a.shock),arm)
                    trace=[e.step() for _ in range(48)]
                    s=summarize(trace)
                    rows.append(dict(id=ident,arm=arm,network=a.network,shock=a.shock,**s))
                    f.write(receipt_json(dict(id=ident,arm=arm,policy=pol,months=trace))+"\n")
                    print(a.network,a.shock,ident,arm,s,flush=True)
                except Exception as ex:errors.append(dict(id=ident,arm=arm,error=repr(ex),traceback=traceback.format_exc()))
    if rows:
        with (out/"summary.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    pairs=[]
    for ident,_ in chosen:
        q={r["arm"]:r for r in rows if r["id"]==ident}
        if len(q)==2:pairs.append(dict(id=ident,**{k:q["enhanced"][k]-q["matched_control"][k] for k in ("production","consumption","employment","payment_hhi","supplier_units","max_overdue")}))
    verdict=dict(expected=18,completed=len(rows),pairs=len(pairs),errors=errors,engineering=len(rows)==18 and len(pairs)==9 and not errors,source_original_certified=False,scope="public frozen 104-sector A/P; common-kernel matched contrast plus distinct legacy public benchmark",A_sha256=hashlib.sha256((DATA/"m001.json").read_bytes()).hexdigest(),Q2_sha256=hashlib.sha256((DATA/"t001.json").read_bytes()).hexdigest(),network_sha256=hashlib.sha256(P.tobytes()).hexdigest(),comparisons=pairs)
    (out/"verdict.json").write_text(receipt_json(verdict))
    assert np.array_equal(A,np.array(M["M001"],float))
    if not verdict["engineering"]:raise SystemExit(2)
if __name__=="__main__":main()
