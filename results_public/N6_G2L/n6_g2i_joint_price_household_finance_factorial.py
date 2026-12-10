"""G2i: public-only exhaustive FINITE-grid joint price/production/income/finance study.

Design is not tuned to original Test3: its 104-sector A/P, household income,
historical calibration and Q1-Q4 decisions never leave the private repository.
This engine tests a stronger synthetic SFC closure with the original public
four-sector physical A held fixed in EACH matched intervention comparison.

One full policy grid = three price regimes x three ordinary credit limits x
all 2^7 configurations of: invoice earmarked loan, loan repayment, nominal
wage indexation, instant seller clearing, distinct bank supplier rail,
household payment access, tax-funded transfers => 1152 distinct policies.
Each policy first evaluated across 3 source-independent synthetic conditions.
The 24 best feasible training policies are rerun on 4 UNSAMPLED economic
conditions for 240 periods. No holdout-informed policy fitting or threshold
changes. All failed and negative controls remain in evidence.

Wage and retail purchase payments are real signed double-entry movements;
no household is gifted "declared income". Price increases reduce real
household goods affordable with current money. Ordinary loans and restricted
invoice credit are debt, repaid from ACTUAL firm money, and capped. Physical
input technology and Q2 payment P never quietly change.
"""
from __future__ import annotations
import csv,itertools,json,os,hashlib
from pathlib import Path
import numpy as np

RUN_SCHEMA="N6_G2I_PUBLIC_JOINT_PRICE_QUANTITY_WAGE_HOUSEHOLD_FINANCE_V1"
OUT=Path(os.environ.get("N6_G2I_OUTPUT","outputs/n6_g2i"))
OUT.mkdir(parents=True,exist_ok=True)
N=4
MONTHS=48
HOLDOUT_MONTHS=240
SEEDS={"train":(113,719,2026),"holdout":(4011,2207,9981,4567)}
# 3 trained economic contexts span the source-independent stress cases.
# Four separate holdouts use NEW independent seeds and IO/wage/cash regimes.
TRAIN_CONTEXTS=(
 ("isolated",113,.65,.51,.20,True),
 ("star",719,.65,.51,.35,False),
 ("complete",2026,.48,.51,.20,True),
)
HOLDOUT_CONTEXTS=(
 ("isolated",4011,.65,.51,.20,False),
 ("star",2207,.65,.51,.35,True),
 ("complete",9981,.48,.51,.20,False),
 ("isolated",4567,.48,.37,.35,True),
)
POLICY_BITS=("invoice_credit","repay","wage_index","instant",
             "bank_rail","wallet","fiscal")
PRICE_RULES=("fixed","partial","cost_plus")
CREDIT_LIMITS=(.75,1.75,3.0)
PRICE_CAP=2.5
MAX_PORTFOLIO_DEBT=24.
MAX_UNIT_PRICE=PRICE_CAP

def policy_space():
    for pricing,credit,bits in itertools.product(
        PRICE_RULES,CREDIT_LIMITS,itertools.product((False,True),repeat=7)
    ):
        p={"pricing":pricing,"credit_limit":credit,
           **dict(zip(POLICY_BITS,bits))}
        yield p

def policy_id(p):
    return f"{PRICE_RULES.index(p['pricing'])}{CREDIT_LIMITS.index(p['credit_limit'])}"+''.join(str(int(p[b])) for b in POLICY_BITS)

def matrix(seed,load):
    rng=np.random.default_rng(seed)
    A=np.full((N,N),.12)
    weights=rng.uniform(.75,1.25,N)
    A*=weights[:,None]
    A*=load/max(float(np.max(A.sum(axis=1))),1e-12)
    return A

def graph(name):
    P=np.eye(N)
    if name=="complete":P[:]=1.
    elif name=="star":
        P[0,:]=1.
        P[:,0]=1.
    elif name!="isolated":raise ValueError("Unknown graph")
    return P

class Economy:
    def __init__(self,policy,ctx):
        self.policy=policy
        self.network,seed,load,wage,cash,self.outage=ctx
        self.A=matrix(seed,load)
        self.P0=graph(self.network)
        self.stock=self.A*1.5
        self.wage0=float(wage)
        self.price=np.ones(N)
        self.firms=np.full(N,cash)
        self.household=2.3*cash
        self.treasury=0.
        self.escrow=np.zeros(N)
        self.bank=-float(self.firms.sum()+self.household)
        self.money0=0.
        self.loans=np.zeros(N)
        self.invoice_loans=np.zeros(N)
        self.last_paid_sales=np.zeros(N)
        self.metrics={"loans_issued":0.,"invoice_issued":0.,"loans_repaid":0.,
            "interest_paid":0.,"bank_fee_paid":0.,"cash_denied":0.,
            "route_denied":0.,"final_paid_cash":0.,"final_paid_units":0.,
            "wages_paid":0.,"taxes_paid":0.,"transfers_paid":0.,
            "supplier_paid_cash":0.,"supplier_paid_units":0.,
            "first_negative_margin_month":0,
            "max_ledger_residual":0.,"max_material_residual":0.,
            "max_seller_residual":0.,"max_debt":0.}
        self.period=0
        self._P=self.P0.copy()
        self.price_wage_ledger=[]

    def prices_and_wages(self):
        w0=self.wage0
        idx=.35 if self.policy["wage_index"] else 0.
        # Iterated nominal price unit cost with real P, no fabricated revenue.
        # Indexation feeds price changes into nominal payroll; no wage cuts.
        p=np.ones(N)
        for _ in range(10):
            w=w0*(1.+idx*max(float(p.mean())-1.,0.))
            try:
                cost=np.linalg.solve(np.eye(N)-self.A.T,np.full(N,w+.035))
            except np.linalg.LinAlgError:
                raise AssertionError("Unstable Leontief price fixed point")
            frac={"fixed":0.,"partial":.55,"cost_plus":1.}[self.policy["pricing"]]
            nextp=np.clip(1.+frac*(cost-1.),.5,MAX_UNIT_PRICE)
            if np.max(np.abs(nextp-p))<1e-10:
                p=nextp
                break
            p=nextp
        w=w0*(1.+idx*max(float(p.mean())-1.,0.))
        return p,w

    def borrow(self,j,needed,restricted=False):
        if needed<=1e-12:return 0.
        if restricted and not self.policy["invoice_credit"]:return 0.
        balance=self.invoice_loans if restricted else self.loans
        lim=(1.35 if restricted else self.policy["credit_limit"])
        new=min(float(needed),max(lim-balance[j],0.))
        if new>0:
            self.firms[j]+=new
            self.bank-=new
            balance[j]+=new
            self.metrics["invoice_issued" if restricted else "loans_issued"]+=new
        return new

    def repay(self):
        if not self.policy["repay"]:return
        for j in range(N):
            total=self.loans[j]+self.invoice_loans[j]
            if total<=1e-12:continue
            free=max(self.firms[j]-.12,0.)
            # Charge interest on genuine existing debt only, from cash only.
            interest=min(free,.003*total)
            self.firms[j]-=interest
            self.bank+=interest
            self.metrics["interest_paid"]+=interest
            free=max(self.firms[j]-.12,0.)
            principal=min(free,.18*total)
            if principal>0:
                regular=min(self.loans[j],principal)
                self.loans[j]-=regular
                self.invoice_loans[j]-=principal-regular
                self.firms[j]-=principal
                self.bank+=principal
                self.metrics["loans_repaid"]+=principal

    def route(self,seller,buyer):
        if self._P[seller,buyer]>0:return "direct"
        if self.policy["bank_rail"]:return "bank_rail"
        return "blocked"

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
        self.firms[buyer]-=payment+bank_fee
        if path=="bank_rail":
            self.bank+=bank_fee
            self.metrics["bank_fee_paid"]+=bank_fee
        if self.policy["instant"]:
            self.firms[seller]+=payment
        else:self.escrow[seller]+=payment
        self.metrics["supplier_paid_cash"]+=payment
        self.metrics["supplier_paid_units"]+=got
        return got

    def step(self):
        self.period+=1
        # Funded escrow settlement; no new money on arrival.
        self.firms+=self.escrow
        self.escrow[:]=0.
        self.repay()
        if self.policy["fiscal"]:
            paid=min(self.treasury,.10)
            self.treasury-=paid
            self.household+=paid
            self.metrics["transfers_paid"]+=paid
        self.price,wage=self.prices_and_wages()
        cap=np.divide(self.stock,self.A,out=np.full_like(self.A,np.inf),where=self.A>0)
        q=np.minimum(1.,np.min(cap,axis=0))
        # Same source-physical A across all policy modes on the matched seed.
        for j in range(N):
            obligation=q[j]*wage
            self.borrow(j,max(obligation-self.firms[j],0.))
            if wage>0:q[j]=min(q[j],max(self.firms[j],0.)/wage)
            actual=q[j]*wage
            self.firms[j]-=actual
            self.household+=actual
            self.metrics["wages_paid"]+=actual
        before=self.stock.copy()
        consumed=self.A*q[None,:]
        assert np.all(self.stock-consumed>=-1e-9)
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
            self.household-=expense
            revenue=final*self.price
            if self.policy["instant"]:self.firms+=revenue
            else:self.escrow+=revenue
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
        assert residual<1e-8 and goods_res<1e-9 and seller_res<1e-9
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

def scenario(p,ctx,months=MONTHS):
    e=Economy(p,ctx)
    rows=[e.step() for _ in range(months)]
    tail=rows[-12:]
    return {
      "production_last12":float(np.mean([r["production"] for r in tail])),
      "real_consumption_last12":float(np.mean([r["real_final_consumption"] for r in tail])),
      "minimum_unit_margin_last12":float(min(r["min_nominal_margin"] for r in tail)),
      "max_debt":e.metrics["max_debt"],
      "final_debt":float(e.loans.sum()+e.invoice_loans.sum()),
      "paid_principal":e.metrics["loans_repaid"],
      "supplier_cash_denied":e.metrics["cash_denied"],
      "supplier_route_denied":e.metrics["route_denied"],
      "final_paid_cash":e.metrics["final_paid_cash"],
      "final_paid_goods":e.metrics["final_paid_units"],
      "max_cash_residual":e.metrics["max_ledger_residual"],
      "max_goods_residual":e.metrics["max_material_residual"],
      "max_seller_residual":e.metrics["max_seller_residual"],
      "max_price":float(max(r["mean_price"] for r in rows)),
      "month_negative_operating_margin":e.metrics["first_negative_margin_month"],
      "months_below90":sum(r["production"]<.9 for r in rows),
      "initial_household_cash":2.3*ctx[4],
      "trace":rows,
    }

def write(name,data):
    if not data:return
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)

def summarize(x):
    return {k:v for k,v in x.items() if k!="trace"}

def aggregate(results):
    return {
      "worst_production":min(r["production_last12"] for r in results),
      "mean_production":float(np.mean([r["production_last12"] for r in results])),
      "worst_real_consumption":min(r["real_consumption_last12"] for r in results),
      "mean_real_consumption":float(np.mean([r["real_consumption_last12"] for r in results])),
      "minimum_unit_margin":min(r["minimum_unit_margin_last12"] for r in results),
      "max_debt":max(r["max_debt"] for r in results),
      "max_final_debt":max(r["final_debt"] for r in results),
      "max_price":max(r["max_price"] for r in results),
      "max_cash_residual":max(r["max_cash_residual"] for r in results),
      "max_goods_residual":max(r["max_goods_residual"] for r in results),
      "max_seller_residual":max(r["max_seller_residual"] for r in results),
      "total_supplier_cash_denied":sum(r["supplier_cash_denied"] for r in results),
      "total_supplier_route_denied":sum(r["supplier_route_denied"] for r in results),
      "total_principal_paid":sum(r["paid_principal"] for r in results),
    }

def feasible(a,extended=False):
    # No ad hoc post-run revisions. Predeclared producer/consumer/loan gates.
    return (a["worst_production"]>=.90
        and a["worst_real_consumption"]>=.25
        and a["minimum_unit_margin"]>=-1e-8
        and a["max_debt"]<=MAX_PORTFOLIO_DEBT
        and a["max_price"]<=MAX_UNIT_PRICE
        and a["max_cash_residual"]<1e-8 and a["max_goods_residual"]<1e-9
        and a["max_seller_residual"]<1e-9
        and (not extended or a["total_principal_paid"]>0))

def main():
    policies=list(policy_space())
    assert len(policies)==1152
    records=[];failed=[]
    for i,p in enumerate(policies):
        try:
            rr=[scenario(p,c) for c in TRAIN_CONTEXTS]
            a=aggregate(rr)
            row={"id":policy_id(p),**p,**a,"train_feasible":int(feasible(a))}
            records.append(row)
        except Exception as exc:
            failed.append({"id":policy_id(p),"type":type(exc).__name__,"error":str(exc)})
        if (i+1)%192==0:
            print(f"G2i public joint grid: {i+1}/{len(policies)} policies",flush=True)
    write("G2I_ALL_1152_JOINT_POLICIES.csv",records)
    write("G2I_ERRORS.csv",failed)
    eligible=[r for r in records if r["train_feasible"]]
    # Preserve original outcome metrics before holdout. No holdout tuning.
    eligible.sort(key=lambda r:(-r["worst_production"],
        -r["worst_real_consumption"],-r["minimum_unit_margin"],
        r["max_debt"],r["max_price"]))
    selected=eligible[:24]
    holdout=[]; monthly=[];holdout_errors=[]
    for rank,record in enumerate(selected):
        policy={k:record[k] for k in ("pricing","credit_limit",*POLICY_BITS)}
        for j,c in enumerate(HOLDOUT_CONTEXTS):
            try:
                e=scenario(policy,c,months=HOLDOUT_MONTHS)
                holdout.append({"id":record["id"],"rank":rank,"context":j,
                   "network":c[0],"seed":c[1],
                   "io_load":c[2],"wage":c[3],"cash":c[4],
                   "outage":int(c[5]),**summarize(e)})
                for t in e["trace"]:
                    monthly.append({"id":record["id"],"context":j,**t})
            except Exception as exc:
                holdout_errors.append({"id":record["id"],"context":j,
                    "type":type(exc).__name__,"error":str(exc)})
    write("G2I_HOLDOUT_240_MONTHS_EVERY_POLICY_CONTEXT.csv",holdout)
    write("G2I_HOLDOUT_ALL_MONTHS.csv",monthly)
    write("G2I_HOLDOUT_ERRORS.csv",holdout_errors)
    policy_verdicts=[]
    for r in selected:
        q=[h for h in holdout if h["id"]==r["id"]]
        if len(q)!=len(HOLDOUT_CONTEXTS):continue
        a=aggregate(q)
        policy_verdicts.append({"id":r["id"],"rank":selected.index(r),
            **{k:r[k] for k in ("pricing","credit_limit",*POLICY_BITS)},
            **a,"holdout_full_feasible":int(feasible(a,extended=True))})
    write("G2I_HOLDOUT_JOINT_POLICY_RANKING.csv",policy_verdicts)
    winners=[r for r in policy_verdicts if r["holdout_full_feasible"]]
    winners.sort(key=lambda r:(-r["worst_production"],
             -r["worst_real_consumption"],-r["minimum_unit_margin"],
             r["max_debt"],r["max_price"]))
    gate={
      "schema":RUN_SCHEMA,
      "scope":"PUBLIC SYNTHETIC 4 SECTORS ONLY; original Test3 N6 remains NO",
      "policy_count":len(policies),
      "train_contexts":len(TRAIN_CONTEXTS),
      "training_trajectories":len(records)*len(TRAIN_CONTEXTS),
      "training_months":len(records)*len(TRAIN_CONTEXTS)*MONTHS,
      "execution_errors":len(failed),
      "training_feasible_policies":len(eligible),
      "holdout_candidate_count":len(selected),
      "holdout_240_month_cases":len(holdout),
      "holdout_monthly_receipts":len(monthly),
      "holdout_execution_errors":len(holdout_errors),
      "holdout_policies_pass_all_four_contexts":len(winners),
      "chosen_winner":winners[0] if winners else None,
      "engineering_gate":len(records)==1152 and not failed and not holdout_errors
         and len(holdout)==4*len(selected) and len(monthly)==240*len(holdout),
      "scientific_gate_original_test3":False,
      "frozen_thresholds":{
          "min_worst_last12_production":.9,
          "min_worst_last12_real_household_goods_per_month":.25,
          "min_nominal_unit_margin":0.,
          "maximum_peak_debt":24.,"max_price":2.5,
          "cash_residual_tolerance":1e-8,
          "goods_and_seller_residual_tolerance":1e-9,
          "long_run_requires_actual_loan_principal_repayment":True,
      },
      "limitations":[
          "Grid enumerates all 1152 predeclared combinations, not all mathematical combinations of continuous parameter values",
          "Fixed four-sector synthetic A; no original 104-sector source private A/P or original country panel",
          "No actual bank capital, default bankruptcy or labor productivity estimate",
          "Cost-plus prices are explicitly constrained and change the household REAL goods affordable",
          "Household demand and wages are actually paid, not copied from exogenous original economic model",
          "Long-run original N6 and Q1/Q2/Q3/Q4 scientific claims unchanged",
      ],
    }
    (OUT/"G2I_JOINT_FACTORIAL_VERDICT.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(gate,indent=2),flush=True)
    if not gate["engineering_gate"]:raise SystemExit(2)

if __name__=="__main__":main()
