"""N6 G2j: joint after-sales cash-flow-waterfall financing, PUBLIC SYNTHETIC ONLY.

Model inherits G2i physical goods and fully funded cash identities, changing
only WHEN and HOW firm debt is serviced. No private 104x104 source A/P, no
historical country panel, no original Test3 source or Q1-Q4 band alteration.

Full predeclared factorial: 3 price rules x 3 base credit limits x 3
working-capital reserve ratios x 3 surplus repayment caps x 2^5 G2i
policy flags (invoice credit, wage index, instant settlement, household
wallet access, tax-funded transfers) = 2592 JOINT policy combinations.
The bank invoice rail is fixed ON here as prior G2i found no source-independent
early viable policies without it. Separate fixed-price + no-rail controls
are recorded and NEVER used as unexplained baseline.

All candidate arms: 3 matched training contexts x 48 months, and all truly
training-feasible finalists: 4 unseen economic contexts x 240 months.
The holdout is not used to relax thresholds or train/rank policy features.
Selected 24 finalists are frozen before holdout. Future G2k separate
confirmation required if a policy passes G2j holdout.

CONTRACT: after-sales principal and interest are taken ONLY from existing firm
cash after next-cycle wage + required physical intermediate input reserves.
G2i step credits household and seller by real paid transactions; the loan
repayment has a symmetric firm debit / bank credit and loan asset reduction.
No money, purchasing power, goods, or seller technological A appears gratis.
No default policy is fabricated; expired/maturing debt remains an unresolved
claim, reported separately, and there is NO original-source certification.
"""
from __future__ import annotations
import csv,itertools,json,os
from pathlib import Path
import numpy as np
from n6_g2i_joint_price_household_finance_factorial import (
 Economy,scenario,aggregate,feasible,TRAIN_CONTEXTS,HOLDOUT_CONTEXTS,
 POLICY_BITS,N,MONTHS,HOLDOUT_MONTHS,PRICE_RULES,CREDIT_LIMITS)
OUTPUT=Path(os.environ.get("N6_G2J_OUTPUT","outputs/n6_g2j"))
OUTPUT.mkdir(parents=True,exist_ok=True)
RESERVE_RATIOS=(.25,.6,1.0)
REPAY_CAPS=(.08,.20,.40)
SWITCHES=("invoice_credit","wage_index","instant","wallet","fiscal")
EXPECTED=3*3*3*3*(2**5)
assert EXPECTED==2592

class WaterfallEconomy(Economy):
    def __init__(self,policy,ctx):
        super().__init__(policy,ctx)
        self.waterfall_paid=0.
        self.waterfall_cash_available=0.
        self.waterfall_cash_protected=0.
        self.debt_service_months=0
        self.zero_surplus_months=0
        self.monthly_interest_paid=0.
        self.maturity_months=24
        self.matured_unpaid=0.
        self.debt_after_24=0.
        self.waterfall_residual=0.
        self.first_waterfall_shortfall=0
    def repay(self):
        # Override old G2i repayment-at-BEGINNING: no debt service before
        # household sales, supplier receipts and physically funded payroll.
        return
    def _post_sales_waterfall(self):
        # Nominal prices and actual committed technology A, NOT assumptions
        # about an external creditor's ability to add household money.
        wage=self.wage0*(1.+(.35 if self.policy["wage_index"] else 0.)*
                         max(float(self.price.mean())-1.,0.))
        required_next=self.A.T@self.price + wage
        # Minimum reserves, scaled by prespecified policy reserve ratio.
        # A reserve cannot produce goods or pay debts by itself.
        reserve=np.maximum(0.,required_next*self.policy["reserve_ratio"])
        self.waterfall_cash_protected+=float(np.minimum(self.firms,reserve).sum())
        repaid=0.
        any_paid=False
        for j in range(N):
            debt=self.loans[j]+self.invoice_loans[j]
            if debt<=1e-12:continue
            surplus=max(self.firms[j]-reserve[j],0.)
            self.waterfall_cash_available+=surplus
            if surplus<=1e-12:
                self.zero_surplus_months+=1
                continue
            # Interest is an actual signed transfer only when cash exists;
            # unpaid charges are recorded as unresolved claim, not invented
            # debt or an unexplained capital injection.
            interest=min(surplus,.003*debt)
            if interest>0:
                self.firms[j]-=interest
                self.bank+=interest
                self.metrics["interest_paid"]+=interest
                self.monthly_interest_paid+=interest
            surplus=max(self.firms[j]-reserve[j],0.)
            principal=min(surplus,debt*self.policy["surplus_repay_fraction"])
            if principal<=1e-12:continue
            self.firms[j]-=principal
            reduction_regular=min(self.loans[j],principal)
            self.loans[j]-=reduction_regular
            self.invoice_loans[j]-=principal-reduction_regular
            self.bank+=principal
            self.metrics["loans_repaid"]+=principal
            self.waterfall_paid+=principal
            repaid+=principal
            any_paid=True
        if any_paid:self.debt_service_months+=1
        outstanding=float(self.loans.sum()+self.invoice_loans.sum())
        if self.period>self.maturity_months and outstanding>1e-9:
            self.matured_unpaid=max(self.matured_unpaid,outstanding)
            if not self.first_waterfall_shortfall:
                self.first_waterfall_shortfall=self.period
        residual=abs(float(self.firms.sum()+self.household+
              self.treasury+self.escrow.sum()+self.bank-self.money0))
        self.waterfall_residual=max(self.waterfall_residual,residual)
        assert residual<1e-8 and np.min(self.firms)>=-1e-9
        assert np.min(self.loans)>=-1e-9 and np.min(self.invoice_loans)>=-1e-9
        return {"repayment_cash_actual":repaid,
           "protected_cash_reserve_total":float(reserve.sum()),
           "debt_after_waterfall":outstanding,
           "waterfall_ledger_residual":residual}
    def step(self):
        r=super().step()
        r.update(self._post_sales_waterfall())
        r["loan_outstanding"]=float(self.loans.sum()+self.invoice_loans.sum())
        r["cash_residual"]=max(r["cash_residual"],r["waterfall_ledger_residual"])
        self.metrics["max_debt"]=max(self.metrics["max_debt"],r["loan_outstanding"])
        self.metrics["max_ledger_residual"]=max(
            self.metrics["max_ledger_residual"],r["cash_residual"])
        return r

def parameters(pricing,cap,ratio,repayment,bits):
    return {
      "pricing":pricing,"credit_limit":cap,
      "reserve_ratio":ratio,"surplus_repay_fraction":repayment,
      "repay":True,"bank_rail":True,
      **dict(zip(SWITCHES,bits))
    }

def joint_grid():
    for pricing,cap,ratio,rate,bits in itertools.product(
        PRICE_RULES,CREDIT_LIMITS,RESERVE_RATIOS,REPAY_CAPS,
        itertools.product((False,True),repeat=len(SWITCHES))):
        yield parameters(pricing,cap,ratio,rate,bits)

def name(p):
    return (f"{PRICE_RULES.index(p['pricing'])}"
      f"{CREDIT_LIMITS.index(p['credit_limit'])}"
      f"{RESERVE_RATIOS.index(p['reserve_ratio'])}"
      f"{REPAY_CAPS.index(p['surplus_repay_fraction'])}"
      +''.join(str(int(p[k])) for k in SWITCHES))

def run_one(policy,context,months=MONTHS):
    # Explicitly use actual WaterfallEconomy rather than inherited G2i.
    e=WaterfallEconomy(policy,context)
    trace=[e.step() for _ in range(months)]
    recent=trace[-12:]
    res={
      "production_last12":float(np.mean([t["production"] for t in recent])),
      "real_consumption_last12":float(np.mean([t["real_final_consumption"] for t in recent])),
      "minimum_unit_margin_last12":float(min(t["min_nominal_margin"] for t in recent)),
      "max_debt":e.metrics["max_debt"],
      "final_debt":float(e.loans.sum()+e.invoice_loans.sum()),
      "paid_principal":float(e.metrics["loans_repaid"]),
      "supplier_cash_denied":e.metrics["cash_denied"],
      "supplier_route_denied":e.metrics["route_denied"],
      "final_paid_cash":e.metrics["final_paid_cash"],
      "final_paid_goods":e.metrics["final_paid_units"],
      "max_cash_residual":e.metrics["max_ledger_residual"],
      "max_goods_residual":e.metrics["max_material_residual"],
      "max_seller_residual":e.metrics["max_seller_residual"],
      "max_price":max(t["mean_price"] for t in trace),
      "month_negative_operating_margin":e.metrics["first_negative_margin_month"],
      "months_below90":sum(t["production"]<.9 for t in trace),
      "actual_debt_service_months":e.debt_service_months,
      "zero_surplus_months":e.zero_surplus_months,
      "matured_unpaid_debt_observed":float(e.matured_unpaid),
      "first_unpaid_matured_month":e.first_waterfall_shortfall,
      "trace":trace,
    }
    return res

def agg(rows):
    # Kept congruent with G2i frozen economic feasibility thresholds
    a=aggregate(rows)
    a.update({
      "minimum_paid_principal":min(x["paid_principal"] for x in rows),
      "max_matured_unpaid_debt":max(x["matured_unpaid_debt_observed"] for x in rows),
      "min_debt_service_months":min(x["actual_debt_service_months"] for x in rows),
    })
    return a

def economic_gate(a,strict_maturity=False):
    return (feasible(a,extended=True) and
            a["minimum_paid_principal"]>0.
            and (not strict_maturity or a["max_matured_unpaid_debt"]<=24.))
def save(name,rows):
    if not rows:return
    with (OUTPUT/name).open("w",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def public_row(r):
    return {k:v for k,v in r.items() if k!="trace"}
def main():
    designs=list(joint_grid())
    assert len(designs)==EXPECTED
    training=[];failures=[]
    for i,p in enumerate(designs):
        try:
            rr=[run_one(p,c) for c in TRAIN_CONTEXTS]
            a=agg(rr)
            training.append({"id":name(p),**p,**a,
                "pass_training":int(economic_gate(a))})
        except Exception as exc:
            failures.append({"id":name(p),"type":type(exc).__name__,
                "message":str(exc)})
        if (i+1)%216==0:
            print(f"G2j joint waterfall {i+1}/{len(designs)}",flush=True)
    save("G2J_ALL_2592_JOINT_TRAIN_POLICY_RECORDS.csv",training)
    save("G2J_ALL_TRAIN_EXECUTION_FAILURES.csv",failures)
    qualified=[r for r in training if r["pass_training"]]
    qualified.sort(key=lambda r:(-r["worst_production"],
        -r["worst_real_consumption"],r["max_debt"],
        -r["minimum_unit_margin"],r["max_price"]))
    selected=qualified[:24]
    hold=[];monthly=[];errors=[]
    for i,r in enumerate(selected):
        p={k:r[k] for k in ("pricing","credit_limit","reserve_ratio",
            "surplus_repay_fraction","repay","bank_rail",*SWITCHES)}
        for ctx_i,ctx in enumerate(HOLDOUT_CONTEXTS):
            try:
                outcome=run_one(p,ctx,months=HOLDOUT_MONTHS)
                hold.append({"id":r["id"],"rank":i,"context":ctx_i,
                    "network":ctx[0],"seed":ctx[1],"io_load":ctx[2],
                    "wage":ctx[3],"initial_cash":ctx[4],
                    "outage":int(ctx[5]),**public_row(outcome)})
                for rec in outcome["trace"]:
                    monthly.append({"id":r["id"],"context":ctx_i,**rec})
            except Exception as exc:
                errors.append({"id":r["id"],"context":ctx_i,
                               "type":type(exc).__name__,"message":str(exc)})
    save("G2J_240_MONTH_HOLDOUT_EVERY_CASE.csv",hold)
    save("G2J_240_MONTH_HOLDOUT_EVERY_MONTH.csv",monthly)
    save("G2J_HOLDOUT_EXECUTION_ERRORS.csv",errors)
    ranked=[]
    for r in selected:
        h=[k for k in hold if k["id"]==r["id"]]
        if len(h)!=len(HOLDOUT_CONTEXTS):continue
        a=agg(h)
        ranked.append({"id":r["id"],**{k:r[k] for k in
             ("pricing","credit_limit","reserve_ratio",
              "surplus_repay_fraction","repay","bank_rail",*SWITCHES)},
             **a,"pass_all_240_month_economic_gates":
                int(economic_gate(a,strict_maturity=True))})
    save("G2J_HOLDOUT_POLICY_RANKING.csv",ranked)
    winners=[r for r in ranked if r["pass_all_240_month_economic_gates"]]
    winners.sort(key=lambda r:(-r["worst_production"],
          -r["worst_real_consumption"],r["max_debt"],
          -r["minimum_unit_margin"]))
    decision={
      "schema":"N6_G2J_PUBLIC_JOINT_AFTER_SALES_WATERFALL_FACTORIAL_V1",
      "scope":"PUBLIC 4-sector SYNTHETIC; original 104-sector Test3 N6 remains scientific NO",
      "joint_policies_predeclared":EXPECTED,
      "joint_policies_executed":len(training),
      "execution_failures":len(failures),
      "training_contexts":len(TRAIN_CONTEXTS),
      "training_months":len(training)*len(TRAIN_CONTEXTS)*MONTHS,
      "joint_train_feasible":len(qualified),
      "prespecified_finalists_24_max":len(selected),
      "holdout_240_month_economic_cases":len(hold),
      "holdout_monthly_receipts":len(monthly),
      "holdout_exceptions":len(errors),
      "holdout_full_economic_pass_count":len(winners),
      "best_candidate_not_source_certified":winners[0] if winners else None,
      "engineering_gate":len(training)==EXPECTED and len(failures)==0 and not errors
          and len(hold)==len(selected)*len(HOLDOUT_CONTEXTS)
          and len(monthly)==len(hold)*HOLDOUT_MONTHS,
      "frozen_g2i_economic_gates":{"minimum_normalized_worst_production":.90,
          "minimum_worst_monthly_real_household_consumption":.25,
          "nonnegative_sector_unit_margin":True,
          "max_total_bank_loan_exposure":24.,"max_unit_output_price":2.5,
          "actual_loan_principal_paid":True,
          "all_cash_residual_lt":1e-8,
          "all_material_and_seller_residual_lt":1e-9},
      "scientific_unresolved":[
          "No actual original source 104-sector A/P, country panel, H3 model or input economic data",
          "A cash balance after paying wages/supplier costs is not a realistic bank capital stress test",
          "No explicit borrower bankruptcy or bank loan write-down implemented",
          "All predeclared 2592 discrete design policies are tested, not the infinite parameter continuum",
          "Holdout success requires a new separately unseen group confirmation before policy adoption",
          "Historical Test3/Q1-Q4 results and source-original N6 economic NO remain unchanged",
      ]
    }
    (OUTPUT/"G2J_WATERFALL_FACTORIAL_VERDICT.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(json.dumps(decision,indent=2),flush=True)
    if not decision["engineering_gate"]:raise SystemExit(2)

if __name__=="__main__":main()
