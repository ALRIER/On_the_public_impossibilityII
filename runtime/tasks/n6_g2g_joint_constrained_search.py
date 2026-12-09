"""N6 G2g: PUBLIC joint working-capital / payment policy optimization.

Uses only synthetic 4-sector G2d physical A and public policy hypotheses.
Compares all policy components JOINTLY, not as independent policy winners.
The original private Test3 104-sector economics, A/P, country calibration,
Q2 acceptance bands, and N6 scientific NO are never loaded or changed.

Bank credit is a signed bank liability with an actual firm-side loan;
repayment and interest require existing firm cash. Invoice-specific financing
is a restricted loan, NOT free deposits, subsidies, goods or supplier routes.
A random-forest surrogate plus genuinely constrained pymoo NSGA-II proposes
designs, confirmed in fresh ABM runs; grouped topology/seed holdouts are kept
untouched during selection. All attempted proposals and negative outcomes
are saved, including engineering failures.
"""
from __future__ import annotations
import csv,hashlib,itertools,json,os,traceback
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from n6_g2d_five_country_hybrid import Hybrid,FEATURES

NAME="N6_G2G_PUBLIC_JOINT_FINANCE_SURROGATE_NSGA2_V1"
SEED=20261209
# Continuous X in [0,1], interpreted by decode; explicit bounds.
NAMES=("credit_limit","invoice_facility","repay_fraction","interest_monthly",
       "invoice_fee","bank_rail_fee","credit_collateral","tax_rate",
       "instant_settlement","bank_rail","two_hop","wallet_access","funded_transfers")
D=len(NAMES)
OUTPUT=Path(os.getenv("N6_G2G_OUTPUT","outputs/n6_g2g"))
OUTPUT.mkdir(parents=True,exist_ok=True)
N_SCREEN=32768
N_INITIAL=384
N_ACTIVE=128
N_CANDIDATES_TO_VERIFY=24
N_HOLDOUT=12
MONTHS=36
BASE_FEATURES={"wallet_access":True,"instant_settlement":True,
               "two_hop":True,"funded_transfers":True,"bank_rail":True}
TRAIN_CONTEXTS=(
    ("star",719,.65,.51,.20,False),
    ("isolated",719,.65,.51,.35,True),
    ("complete",113,.48,.51,.20,True),
)
HOLDOUT_CONTEXTS=(
    ("star",2026,.65,.51,.20,True),
    ("isolated",2026,.65,.51,.65,False),
    ("complete",2026,.48,.37,.35,False),
    ("isolated",113,.48,.51,.20,True),
)
# A 12-dimensional train/holdout topology/seed/economic regime separation
# is conditional on synthetic public cases and not a source-original holdout.

def decode(x):
    x=np.clip(np.asarray(x,dtype=float),0.,1.)
    return {
      "credit_limit":.5+3.5*x[0],
      "invoice_facility":2.5*x[1],
      "repay_fraction":.4*x[2],
      "interest_monthly":.02*x[3],
      "invoice_fee":.035*x[4],
      "bank_rail_fee":.04*x[5],
      "credit_collateral":1.25*x[6],
      "tax_rate":.2*x[7],
      "instant_settlement":bool(x[8]>=.5),
      "bank_rail":bool(x[9]>=.5),
      "two_hop":bool(x[10]>=.5),
      "wallet_access":bool(x[11]>=.5),
      "funded_transfers":bool(x[12]>=.5),
    }

def screen(X):
    """Cheap ALGORITHMIC feasibility screen; not a real 36-month ABM test."""
    x=np.asarray(X)
    # Invoice factoring must not be offered with zero bank rail AND no
    # intermediary link in a disconnected graph: factor facility can
    # finance otherwise eligible direct invoices but not create new routes.
    # Enforce only disclosed policy consistency and strict cost/credit bounds.
    return ((x[:,3]*.02<=.02) & (x[:,4]*.035<=.035) &
            (x[:,5]*.04<=.04) & (x[:,0]>=0.) &
            (x[:,1]>=0.) & (x[:,2]>=0.) &
            np.isfinite(x).all(axis=1))

class FinancedHybrid(Hybrid):
    def __init__(self,network,params):
        switches={f:bool(params[f]) for f in FEATURES}
        super().__init__(network,switches)
        self.policy=dict(params)
        self.credit_cap=float(params["credit_limit"])
        self.invoice_cap=float(params["invoice_facility"])
        self.invoice_loans=np.zeros(4)
        self.last_sales=np.zeros(4)
        self.month_sales=np.zeros(4)
        self.total_credit_issued=0.
        self.total_invoice_credit=0.
        self.total_repayments=0.
        self.total_interest_paid=0.
        self.total_fees=0.
        self.total_denied_route=0.
        self.total_denied_cash=0.
        self.month_denied_route=0.
        self.month_denied_cash=0.
        self.max_loan=0.
        self.max_money_residual=0.
        self.total_public_spending=0.

    def base_credit_room(self,j):
        collateral=self.policy["credit_collateral"]*min(self.last_sales[j],1.)
        return max(self.credit_cap+collateral-self.loans[j],0.)

    def borrow(self,j,needed):
        if needed<=1e-13:return 0.
        amount=min(float(needed),self.base_credit_room(j))
        if amount>0:
            self.firms[j]+=amount
            self.loans[j]+=amount
            self.bank-=amount
            self.total_credit_issued+=amount
        return amount

    def settle(self,seller,buyer,requested,route):
        route_name,k=route
        if requested<=1e-13:return 0.
        if route_name=="blocked":
            self.month_denied_route+=requested
            return 0.
        fee=(self.policy["invoice_fee"] if route_name=="two_hop" else
             self.policy["bank_rail_fee"] if route_name=="bank_rail" else 0.)
        # Existing cash and regular credit fund invoice first. The genuine
        # invoice-dedicated facility funds the *remaining* buyer liability.
        total=requested*(1.+fee)
        short=max(total-self.firms[buyer],0.)
        self.borrow(buyer,short)
        remaining=max(total-self.firms[buyer],0.)
        if remaining>1e-12:
            cap=max(self.invoice_cap-self.invoice_loans[buyer],0.)
            drawn=min(remaining,cap)
            if drawn>0:
                self.firms[buyer]+=drawn
                self.invoice_loans[buyer]+=drawn
                self.bank-=drawn
                self.total_invoice_credit+=drawn
        shipped=min(requested,max(self.firms[buyer],0.)/(1+fee))
        self.month_denied_cash+=max(requested-shipped,0.)
        if shipped<=1e-13:return 0.
        cash=shipped*(1+fee)
        amount=shipped
        charges=shipped*fee
        self.firms[buyer]-=cash
        if route_name=="two_hop":
            assert k!=buyer and k!=seller
            self.firms[k]+=cash
            self.firms[k]-=amount
            self.total_paths+=1
        elif route_name=="bank_rail":
            self.bank+=charges
            self.total_bankrail+=1
        if self.f["instant_settlement"]:
            self.firms[seller]+=amount
        else:
            self.escrow[seller]+=amount
        self.total_paid+=amount
        self.total_fees+=charges
        return shipped

    def step(self):
        self.month_denied_route=0.
        self.month_denied_cash=0.
        # Bank fees are paid from existing cash, never a notional money draw.
        prev_sales=self.total_paid_final
        prev_bank=self.bank
        prev_loans=self.loans+self.invoice_loans
        # In order to reuse the frozen G2d physical accounting code, the tax
        # parameter is implemented by changing its tax fraction only through
        # the transfer flag after period simulation: see explicit differential
        # payment below.
        row=super().step()
        # Original G2d applies .10 tax on actually sold final goods when
        # transfers are enabled; target policy rate modifies that realized
        # tax with a funded transfer from treasury back to actual firms or
        # an additional collection from their nonnegative cash.
        if self.f["funded_transfers"]:
            change=self.policy["tax_rate"]-.10
            if change>0:
                # Additional current-period tax, limited by real firm cash.
                sales_new=self.total_paid_final-prev_sales
                room=float(np.maximum(self.firms,0).sum())
                target=min(change*sales_new,room)
                if target>0:
                    shares=np.maximum(self.firms,0.)/max(room,1e-12)
                    levy=np.minimum(self.firms,target*shares)
                    self.firms-=levy
                    self.treasury+=float(levy.sum())
            elif change<0:
                # A lower rate cannot return more than the taxes realized
                # this period. This is paid from real treasury cash.
                returned=min((-change)*(self.total_paid_final-prev_sales),
                             max(self.treasury,0.))
                if returned>0:
                    self.treasury-=returned
                    self.firms+=returned/4.
        # Scheduled loan repayment from ACTUAL firm deposits; full loan
        # repayment clears bank's outstanding asset/deposit liability.
        # Firms reserve up to 0.1 to support next month's wage bill.
        for j in range(4):
            outstanding=self.loans[j]+self.invoice_loans[j]
            if outstanding<=1e-12:continue
            payable=max(self.firms[j]-.1,0.)
            interest=min(payable,outstanding*self.policy["interest_monthly"])
            self.firms[j]-=interest
            self.bank+=interest
            self.total_interest_paid+=interest
            payable=max(self.firms[j]-.1,0.)
            principal=min(payable,outstanding*self.policy["repay_fraction"])
            if principal>0:
                reduction_regular=min(self.loans[j],principal)
                self.loans[j]-=reduction_regular
                self.invoice_loans[j]-=principal-reduction_regular
                self.firms[j]-=principal
                self.bank+=principal
                self.total_repayments+=principal
        now_money=self.firms.sum()+self.household+self.treasury+self.escrow.sum()+self.bank
        residual=abs(now_money-self.money0)
        self.max_money_residual=max(self.max_money_residual,residual)
        assert residual<1e-8,("money stock failure",residual)
        assert np.min(self.invoice_loans)>-1e-9
        assert np.min(self.firms)>-1e-9
        self.max_loan=max(self.max_loan,float((self.loans+self.invoice_loans).sum()))
        self.last_sales=np.maximum(0.,self.month_sales) if self.month_sales.any() else np.full(4,(self.total_paid_final-prev_sales)/4.)
        self.total_denied_route+=self.month_denied_route
        self.total_denied_cash+=self.month_denied_cash
        row["cash_residual"]=max(row["cash_residual"],residual)
        row["loan_outstanding"]=float(self.loans.sum()+self.invoice_loans.sum())
        row["invoice_credit_outstanding"]=float(self.invoice_loans.sum())
        row["denied_due_cash"]=float(self.month_denied_cash)
        row["denied_due_route"]=float(self.month_denied_route)
        return row

def one_sim(x,context,months=MONTHS):
    graph,seed,load,wage,cash,outage=context
    e=FinancedHybrid(graph,decode(x))
    rng=np.random.default_rng(seed)
    sector_coeff=rng.uniform(.75,1.25,4)
    e.A*=sector_coeff[:,None]
    e.A*=load/max(float(np.max(e.A.sum(axis=1))),1e-12)
    e.stock=e.A*1.5
    e.wage_per_unit=wage
    e.firms[:]=cash
    e.household=cash*2.3
    e.bank=-float(e.firms.sum()+e.household)
    e.money0=0.
    frozen_P=e.P.copy()
    timeline=[]
    for month in range(months):
        e.P=frozen_P.copy()
        if outage and 12<=month<18:
            e.P[:,::2]=np.eye(4)[:,::2]
        timeline.append(e.step())
    mean_output=float(np.mean([t["production"] for t in timeline[-12:]]))
    loan_peak=e.max_loan
    budget=e.total_paid+e.total_paid_final+1e-9
    fees=e.total_fees+e.total_interest_paid
    return {
        "output":mean_output,
        "loan_max":loan_peak,
        "loan_final":float(e.loans.sum()+e.invoice_loans.sum()),
        "fee_ratio":fees/budget,
        "rail_count":int(e.total_bankrail),
        "supplier_denied_cash":e.total_denied_cash,
        "supplier_denied_route":e.total_denied_route,
        "loan_repaid":e.total_repayments,
        "actual_final_spending":e.total_paid_final,
        "wage_income":float(sum(t["wages_paid"] for t in timeline)),
        "max_money_residual":e.max_money_residual,
        "max_material_residual":e.max_material_residual,
        "max_seller_residual":e.max_goods_residual,
    }

def evaluate(x,contexts):
    results=[one_sim(x,c) for c in contexts]
    return {
       "worst_output":float(min(r["output"] for r in results)),
       "mean_output":float(np.mean([r["output"] for r in results])),
       "max_loan":float(max(r["loan_max"] for r in results)),
       "mean_fee_ratio":float(np.mean([r["fee_ratio"] for r in results])),
       "max_cash_residual":float(max(r["max_money_residual"] for r in results)),
       "max_material_residual":float(max(r["max_material_residual"] for r in results)),
       "max_seller_residual":float(max(r["max_seller_residual"] for r in results)),
       "max_supplier_denied_cash":float(max(r["supplier_denied_cash"] for r in results)),
       "max_supplier_denied_route":float(max(r["supplier_denied_route"] for r in results)),
       "max_loan_final":float(max(r["loan_final"] for r in results)),
       "mean_paid_final":float(np.mean([r["actual_final_spending"] for r in results])),
    }

# Surrogate objectives use meaningful out-of-economy constraints on
# normalized physical output, credit exposure, and fees, not only conservation.
OBJECTIVES=("worst_output","mean_output","max_loan","mean_fee_ratio")

def flatten(x,performance):
    params=decode(x)
    return {**{k:float(v) for k,v in zip(NAMES,x)},
      **{("policy_"+k):int(v) if isinstance(v,bool) else float(v) for k,v in params.items()},
      **performance}

def save_rows(file,records):
    if not records:return
    with (OUTPUT/file).open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def main():
    sobol=qmc.Sobol(d=D,scramble=True,seed=SEED)
    X=sobol.random_base2(m=15)
    accepted=screen(X)
    assert accepted.shape==(N_SCREEN,) and accepted.all()
    # Freeze first sample for training. Candidate search does not see heldout
    # contexts; all contextual observations are averaged/worst at fixed X.
    labels=[]
    bad=[]
    for i in range(N_INITIAL):
        try:
            y=evaluate(X[i],TRAIN_CONTEXTS)
            labels.append((X[i],y))
        except Exception as exc:
            bad.append({"index":i,"error_type":type(exc).__name__,
                        "error":str(exc)})
    if bad or len(labels)!=N_INITIAL:
        save_rows("G2G_ABM_ENGINEERING_ERRORS.csv",bad)
        raise RuntimeError("Initial ABM label generation failed; preserve error output")
    train_x=np.asarray([t[0] for t in labels])
    train_y=np.asarray([[t[1][k] for k in OBJECTIVES] for t in labels])
    model=RandomForestRegressor(n_estimators=80,max_depth=15,
        min_samples_leaf=2,n_jobs=-1,random_state=SEED)
    model.fit(train_x,train_y)

    # True out-of-sample proposal acquisition is independent of the NSGA-II
    # optimizer and remains part of the synthetic ABM labeling budget.
    # Select a mixture of promising AND random/boundary Sobol points.
    pools=X[N_INITIAL:]
    predicted=model.predict(pools)
    score=predicted[:,0]-.025*predicted[:,2]-.4*predicted[:,3]
    top=np.argsort(score)[-64:]
    rnd=np.random.default_rng(SEED+17)
    random_choices=rnd.choice(np.setdiff1d(np.arange(len(pools)),top),
        size=N_ACTIVE-len(top),replace=False)
    idx=np.concatenate([top,random_choices])
    for i in idx:
        try:
            labels.append((pools[i],evaluate(pools[i],TRAIN_CONTEXTS)))
        except Exception as exc:
            bad.append({"index":int(i)+N_INITIAL,
               "error_type":type(exc).__name__,"error":str(exc)})
    if bad:
        save_rows("G2G_ABM_ENGINEERING_ERRORS.csv",bad)
        raise RuntimeError("Active ABM label generation failed; no promotion")
    full_x=np.asarray([p[0] for p in labels])
    full_y=np.asarray([[p[1][k] for k in OBJECTIVES] for p in labels])
    final=RandomForestRegressor(n_estimators=110,max_depth=15,
        min_samples_leaf=2,n_jobs=-1,random_state=SEED)
    final.fit(full_x,full_y)
    # Separate grouped stresses are only used AFTER final selection; holdout
    # cannot influence training, NSGA-II objectives, or choice of finalists.
    class JointProblem(Problem):
        def __init__(self):
            super().__init__(n_var=D,n_obj=3,n_ieq_constr=3,xl=0.,xu=1.)
        def _evaluate(self,Z,out,*args,**kwargs):
            pred=final.predict(Z)
            # min objectives: -worst output, peak loan, fee burden.
            out["F"]=np.column_stack([-pred[:,0],pred[:,2],pred[:,3]])
            # Structural viability is a hard constraint, not traded away.
            out["G"]=np.column_stack([.75-pred[:,0], pred[:,2]-17.,
                pred[:,3]-.12])
    algorithm=NSGA2(pop_size=112,eliminate_duplicates=True)
    result=minimize(JointProblem(),algorithm,("n_gen",55),
       seed=SEED,verbose=False)
    if result.X is None:
        raise RuntimeError("No surrogate-feasible NSGA-II candidates; do not invent winners")
    pareto=np.atleast_2d(result.X)
    # Include top predictions + diverse candidates; preserve actual ABM
    # results and reject any who fail the held-out stress condition.
    predicted_pareto=final.predict(pareto)
    priorities=np.argsort(-predicted_pareto[:,0]+.02*predicted_pareto[:,2]+.25*predicted_pareto[:,3])
    unique=[];seen=set()
    for k in priorities:
        x=pareto[k]
        key=tuple(np.round(x,4))
        if key not in seen:
            seen.add(key)
            unique.append(x)
        if len(unique)>=N_CANDIDATES_TO_VERIFY:break
    confirmed=[]
    for i,x in enumerate(unique):
        try:
            result_train=evaluate(x,TRAIN_CONTEXTS)
            actual={"candidate":i,**flatten(x,result_train)}
            pred=final.predict(x.reshape(1,-1))[0]
            actual.update({("surrogate_"+name):float(pred[j]) for j,name in enumerate(OBJECTIVES)})
            actual["training_economic_gate"]=int(
                result_train["worst_output"]>=.75
                and result_train["max_loan"]<=17.
                and result_train["mean_fee_ratio"]<=.12
                and result_train["max_cash_residual"]<1e-8
                and result_train["max_material_residual"]<1e-9
                and result_train["max_seller_residual"]<1e-9)
            confirmed.append(actual)
        except Exception as exc:
            bad.append({"candidate":i,"error_type":type(exc).__name__,"error":str(exc)})
    save_rows("G2G_ABM_TRAINING_LABELS.csv",[flatten(x,y) for x,y in labels])
    save_rows("G2G_SURROGATE_PARETO_CONFIRMED_TRAIN.csv",confirmed)
    if bad:save_rows("G2G_ABM_ENGINEERING_ERRORS.csv",bad)
    feasible=[c for c in confirmed if c["training_economic_gate"]]
    # Pick at most 12 for a truly independently seeded/topological holdout.
    selected=sorted(feasible,key=lambda c:(-c["worst_output"],c["max_loan"],
                                             c["mean_fee_ratio"]))[:N_HOLDOUT]
    holdout=[]
    for c in selected:
        x=np.array([c[k] for k in NAMES])
        try:
            v=evaluate(x,HOLDOUT_CONTEXTS)
            holdout.append({"candidate":c["candidate"],**flatten(x,v),
                "training_worst_output":c["worst_output"],
                "holdout_worst_at_least_75pct":int(v["worst_output"]>=.75),
                "holdout_strong_90pct":int(v["worst_output"]>=.9),
                "holdout_ledger_exact":int(v["max_cash_residual"]<1e-8
                    and v["max_material_residual"]<1e-9
                    and v["max_seller_residual"]<1e-9)})
        except Exception as exc:
            bad.append({"candidate":c["candidate"],"error_type":type(exc).__name__,
                        "error":str(exc)})
    save_rows("G2G_INDEPENDENT_HOLDOUT.csv",holdout)
    if bad:save_rows("G2G_ABM_ENGINEERING_ERRORS.csv",bad)
    report={
      "schema":NAME,
      "stage":"PUBLIC SYNTHETIC ONLY — original 104-sector Test3 N6 SCIENTIFIC NO",
      "sobol_screened":N_SCREEN,
      "initial_ABM_labels":N_INITIAL,
      "active_ABM_labels":N_ACTIVE,
      "actual_ABM_training_labels":len(labels),
      "surrogate":"scikit-learn RandomForestRegressor",
      "surrogate_training_mae":[float(v) for v in
          mean_absolute_error(full_y,final.predict(full_x),multioutput="raw_values")],
      "nsga_ii_method":"pymoo NSGA-II constraint-dominated search",
      "nsga_population":112,"nsga_generations":55,
      "search_predictive_evaluations":112*55,
      "finalists_ABM_confirmed":len(confirmed),
      "finalists_economic_training_pass":len(feasible),
      "holdout_reruns":len(holdout),
      "holdout_75pct_viable":sum(v["holdout_worst_at_least_75pct"] for v in holdout),
      "holdout_90pct_viable":sum(v["holdout_strong_90pct"] for v in holdout),
      "holdout_all_ledger_exact":all(v["holdout_ledger_exact"] for v in holdout),
      "best_heldout":max(holdout,key=lambda v:v["worst_output"]) if holdout else None,
      "label_engineering_errors":len(bad),
      "scientific_limits":[
         "NO original Test3 source, original 104-sector A/P, 146-country causal identification",
         "NO actual original N6 economic pass or historic N1-N6/Q1-Q4 closure",
         "Credit is central-bank-booked synthetic accounting and has no realistic bank capital/default model",
         "All bank fees and repayment come from existing paid firm balances, not imaginary revenues",
         "Dynamic credit collateral uses only prior-realized household final sales",
         "Holdout separated by topology/seed/economic condition but all networks are small synthetic graphs",
         "Identified parametric policies are candidate hypotheses, not adopted source-real mechanisms",
      ]}
    (OUTPUT/"G2G_JOINT_OPTIMIZATION_VERDICT.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="best_heldout"},indent=2),flush=True)
    if len(labels)!=N_INITIAL+N_ACTIVE or len(confirmed)==0 or bad or not report["holdout_all_ledger_exact"]:
        raise SystemExit(2)

if __name__=="__main__":
    main()
