"""G2k: public four-sector source-independent ex-ante procurement finance + dated loans.

Joint factorial over real pre-production input/wage cash commitments, credit
availability, post-sales reserve/repayment, household payment access and wages.
Physical technological A is fixed per matched seed. Old G2j cash/physical gates
are unchanged; source-original 104-sector Test3 N6 scientific gate remains NO.

This is a targeted SYNTHETIC rule-based procurement coordinator, not a generic
linear-program proof of optimality. Supplier shipments remain paid actual goods,
never substitutes for A or the original Q2 payment network. The invoice rail
is a distinct counterfactual. Loans are dated individually (principal FIFO,
actual payments), and past-due vintages are tracked without inventing bank
capital, insolvency or write-offs. No private source A/P or country data is used.
"""
from __future__ import annotations
import csv,itertools,json,os
from pathlib import Path
import numpy as np
from n6_g2j_joint_cashflow_waterfall_factorial import (
 WaterfallEconomy,agg,economic_gate,TRAIN_CONTEXTS,HOLDOUT_CONTEXTS,
 RESERVE_RATIOS,REPAY_CAPS)
from n6_g2i_joint_price_household_finance_factorial import N,PRICE_RULES,CREDIT_LIMITS

OUT=Path(os.getenv("N6_G2K_OUT","outputs/n6_g2k"))
OUT.mkdir(parents=True,exist_ok=True)
PREFINANCE=(0.,.5,1.)
RESERVES=(.6,1.,1.3)
REPAY=(.08,.2,.4)
CREDIT=(.75,1.75,3.)
SWITCHES=("invoice_credit","wage_index","wallet")
POLICY_COUNT=3*3*3*3*(2**3)   # 648
TRAIN_MONTHS=48
TEST_MONTHS=240
MAX_FINALISTS=24
LOAN_MATURITY=24
# Cost-plus price and bank rail are preregistered carryovers: every early G2i
# joint pass used them. For transparency, strict original G2j price/rail
# settings remain accessible, but no price-rule factor is silently claimed.
def designs():
    for credit,pre,reserve,repay,bits in itertools.product(
      CREDIT,PREFINANCE,RESERVES,REPAY,
      itertools.product((False,True),repeat=len(SWITCHES))):
        yield {"pricing":"cost_plus","credit_limit":credit,
          "reserve_ratio":reserve,"surplus_repay_fraction":repay,
          "prefinance_fraction":pre,"repay":True,"bank_rail":True,
          "instant":True,"fiscal":False,
          **dict(zip(SWITCHES,bits))}
def key(p):
    return (f"{CREDIT.index(p['credit_limit'])}"
      f"{PREFINANCE.index(p['prefinance_fraction'])}"
      f"{RESERVES.index(p['reserve_ratio'])}"
      f"{REPAY.index(p['surplus_repay_fraction'])}"
      +''.join(str(int(p[k])) for k in SWITCHES))

class DatedProcurementEconomy(WaterfallEconomy):
    def __init__(self,p,ctx):
        super().__init__(p,ctx)
        self.vintages=[[] for _ in range(N)]
        self.highest_overdue=0.
        self.overdue_months=0
        self.principal_by_maturity=0.
        self.new_precredit=0.
        self.precommit_shortfall=0.
        self.first_overdue=0
        self.ledger_vintage_residual=0.
        self.procurement_booked=0.
        self.procurement_financed=0.
        self.gross_issued=0.
        self._prefunding=False

    def borrow(self,j,needed,restricted=False):
        paid=super().borrow(j,needed,restricted=restricted)
        if paid>1e-12:
            # One vintage per actual draw, not a fictional annual aggregate.
            self.vintages[j].append({
              "month":self.period+int(self._prefunding),
              "due":self.period+int(self._prefunding)+LOAN_MATURITY,
              "amount":float(paid),
              "restricted":bool(restricted)})
            self.gross_issued+=float(paid)
        return paid

    def _vintage_repayment(self,j,regular_amount,invoice_amount):
        for restricted,principal in ((False,regular_amount),(True,invoice_amount)):
            remaining=float(principal)
            for entry in self.vintages[j]:
                if remaining<=1e-12:break
                if entry["restricted"]!=restricted:continue
                repaid=min(entry["amount"],remaining)
                if entry["due"]<=self.period:self.principal_by_maturity+=repaid
                entry["amount"]-=repaid
                remaining-=repaid
            if remaining>1e-8:
                raise AssertionError("Principal repaid without correct dated loan class")
        self.vintages[j]=[v for v in self.vintages[j] if v["amount"]>1e-10]

    def _post_sales_waterfall(self):
        wage=self.wage0*(1.+(.35 if self.policy["wage_index"] else 0.)*
                          max(float(self.price.mean())-1.,0.))
        nominal_next=(self.A.T@self.price)+wage
        # Reserve actual future wage/input invoice cost, not a nominal gift.
        reserved=np.maximum(nominal_next*self.policy["reserve_ratio"],0.)
        self.waterfall_cash_protected+=float(np.minimum(self.firms,reserved).sum())
        repaid=0.;any_paid=False
        for j in range(N):
            total=self.loans[j]+self.invoice_loans[j]
            if total<1e-12:continue
            surplus=max(self.firms[j]-reserved[j],0.)
            if surplus<=1e-12:
                self.zero_surplus_months+=1
                continue
            interest=min(surplus,.003*total)
            self.firms[j]-=interest
            self.bank+=interest
            self.metrics["interest_paid"]+=interest
            surplus=max(self.firms[j]-reserved[j],0.)
            principal=min(surplus,total*self.policy["surplus_repay_fraction"])
            if principal<=1e-12:continue
            self.firms[j]-=principal
            portion=min(self.loans[j],principal)
            self.loans[j]-=portion
            self.invoice_loans[j]-=principal-portion
            self.bank+=principal
            self._vintage_repayment(j,portion,principal-portion)
            self.metrics["loans_repaid"]+=principal
            self.waterfall_paid+=principal
            repaid+=principal
            any_paid=True
        if any_paid:self.debt_service_months+=1
        overdue=sum(v["amount"] for vs in self.vintages
                       for v in vs if v["due"]<self.period)
        self.highest_overdue=max(self.highest_overdue,overdue)
        if overdue>1e-9:
            self.overdue_months+=1
            if self.first_overdue==0:self.first_overdue=self.period
        vintage_claim=sum(v["amount"] for vs in self.vintages for v in vs)
        loan_claim=float(self.loans.sum()+self.invoice_loans.sum())
        difference=abs(vintage_claim-loan_claim)
        self.ledger_vintage_residual=max(self.ledger_vintage_residual,difference)
        assert difference<1e-8,("loan vintage reconciliation",difference)
        money=abs(float(self.firms.sum()+self.household+
              self.treasury+self.escrow.sum()+self.bank-self.money0))
        assert money<1e-8
        assert min(float(self.firms.min()),float(self.loans.min()),
                   float(self.invoice_loans.min()))>=-1e-9
        return {"repayment_cash_actual":repaid,
             "protected_cash_reserve_total":float(reserved.sum()),
             "debt_after_waterfall":loan_claim,
             "overdue_principal":overdue,
             "loan_vintage_residual":difference,
             "waterfall_ledger_residual":money}

    def step(self):
        # Before wages, estimate one-month realizable physical production
        # from current A-dependent stock. Reserve financing to buy mandatory
        # inputs as well as legally actually payable wages.
        p,w=self.prices_and_wages()
        caps=np.divide(self.stock,self.A,out=np.full_like(self.A,np.inf),
                       where=self.A>0)
        q=np.minimum(1.,np.min(caps,axis=0))
        cost=q*(w+(self.A.T@p))
        need=np.maximum(cost-self.firms,0.)
        self.precommit_shortfall+=float(need.sum())
        target=need*self.policy["prefinance_fraction"]
        self._prefunding=True
        for j in range(N):
            new=self.borrow(j,float(target[j]),restricted=False)
            self.new_precredit+=new
            self.procurement_financed+=new
            self.procurement_booked+=float(cost[j])
        self._prefunding=False
        row=super().step()
        row["precommit_cash_gap"]=float(need.sum())
        row["prefinance_credit_total"]=float(self.new_precredit)
        row["dated_loan_overdue"]=row["overdue_principal"]
        return row

def run_one(p,context,months):
    e=DatedProcurementEconomy(p,context)
    rows=[e.step() for _ in range(months)]
    last=rows[-12:]
    return {
      "production_last12":float(np.mean([r["production"] for r in last])),
      "real_consumption_last12":float(np.mean([r["real_final_consumption"] for r in last])),
      "minimum_unit_margin_last12":float(min(r["min_nominal_margin"] for r in last)),
      "max_debt":e.metrics["max_debt"],
      "final_debt":float(e.loans.sum()+e.invoice_loans.sum()),
      "paid_principal":float(e.metrics["loans_repaid"]),
      "supplier_cash_denied":float(e.metrics["cash_denied"]),
      "supplier_route_denied":float(e.metrics["route_denied"]),
      "final_paid_cash":float(e.metrics["final_paid_cash"]),
      "final_paid_goods":float(e.metrics["final_paid_units"]),
      "max_cash_residual":e.metrics["max_ledger_residual"],
      "max_goods_residual":e.metrics["max_material_residual"],
      "max_seller_residual":e.metrics["max_seller_residual"],
      "max_price":float(max(r["mean_price"] for r in rows)),
      "month_negative_operating_margin":int(e.metrics["first_negative_margin_month"]),
      "months_below90":sum(r["production"]<.9 for r in rows),
      "actual_debt_service_months":e.debt_service_months,
      "zero_surplus_months":e.zero_surplus_months,
      "matured_unpaid_debt_observed":e.highest_overdue,
      "max_overdue_principal":e.highest_overdue,
      "total_overdue_months":e.overdue_months,
      "first_unpaid_matured_month":e.first_overdue,
      "minimum_paid_principal":float(e.metrics["loans_repaid"]),
      "max_loan_vintage_residual":e.ledger_vintage_residual,
      "prefinance_credit_actual":e.new_precredit,
      "prefinance_nominal_need":e.precommit_shortfall,
      "gross_issued":e.gross_issued,
      "trace":rows,
    }

def aggregate(rs):
    a=agg(rs)
    a["max_overdue_principal"]=max(x["max_overdue_principal"] for x in rs)
    a["max_loan_vintage_residual"]=max(x["max_loan_vintage_residual"] for x in rs)
    a["max_prefinance_credit"]=max(x["prefinance_credit_actual"] for x in rs)
    a["all_overdue_months"]=sum(x["total_overdue_months"] for x in rs)
    a["total_credit_issued"]=sum(x["gross_issued"] for x in rs)
    return a
def gate(a):
    # Preserve G2i/G2j economic criteria unchanged. Genuine old loan
    # maturity/overdue is a separate (stricter) report, never silently
    # substituted for the historical 90%-production criterion.
    return economic_gate(a) and a["max_loan_vintage_residual"]<1e-8
def save(path,rows):
    if not rows:return
    with (OUT/path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def plain(r):return {k:v for k,v in r.items() if k!="trace"}
def main():
    jobs=list(designs())
    assert len(jobs)==POLICY_COUNT
    records=[];errors=[]
    for i,p in enumerate(jobs):
        try:
            results=[run_one(p,c,TRAIN_MONTHS) for c in TRAIN_CONTEXTS]
            a=aggregate(results)
            records.append({"id":key(p),**p,**a,
              "train_economic_pass":int(gate(a))})
        except Exception as e:
            errors.append({"id":key(p),"type":type(e).__name__,"message":str(e)})
        if (i+1)%81==0:print(f"G2k {i+1}/{len(jobs)}",flush=True)
    save("G2K_ALL_648_TRAIN_POLICIES.csv",records)
    save("G2K_TRAIN_ERRORS.csv",errors)
    acceptable=[x for x in records if x["train_economic_pass"]]
    acceptable.sort(key=lambda x:(-x["worst_production"],
       -x["worst_real_consumption"],x["max_debt"],x["max_overdue_principal"]))
    finalists=acceptable[:MAX_FINALISTS]
    held=[];periods=[];hold_errors=[]
    for rank,r in enumerate(finalists):
        p={k:r[k] for k in ("pricing","credit_limit","reserve_ratio",
             "surplus_repay_fraction","prefinance_fraction","repay","bank_rail",
             "instant","fiscal",*SWITCHES)}
        for context_index,ctx in enumerate(HOLDOUT_CONTEXTS):
            try:
                z=run_one(p,ctx,TEST_MONTHS)
                held.append({"id":r["id"],"context":context_index,
                   "rank":rank,**plain(z)})
                for month in z["trace"]:
                    periods.append({"id":r["id"],"context":context_index,**month})
            except Exception as e:
                hold_errors.append({"id":r["id"],"context":context_index,
                   "type":type(e).__name__,"message":str(e)})
    save("G2K_HOLDOUT_ALL_240_MONTH_CASES.csv",held)
    save("G2K_HOLDOUT_ALL_MONTHLY_RECEIPTS.csv",periods)
    save("G2K_HOLDOUT_ERRORS.csv",hold_errors)
    judged=[]
    for r in finalists:
        q=[z for z in held if z["id"]==r["id"]]
        if len(q)!=len(HOLDOUT_CONTEXTS):continue
        a=aggregate(q)
        judged.append({"id":r["id"],**a,"holdout_old_unchanged_gate":int(gate(a)),
            "holdout_overdue_free":int(a["max_overdue_principal"]<1e-8)})
    save("G2K_HOLDOUT_RANKING.csv",judged)
    wins=[x for x in judged if x["holdout_old_unchanged_gate"]]
    wins.sort(key=lambda r:(-r["worst_production"],-r["worst_real_consumption"],
                            r["max_overdue_principal"],r["max_debt"]))
    verdict={
      "schema":"N6_G2K_PUBLIC_EXANTE_FINANCE_DATED_LOANS_V1",
      "scope":"PUBLIC SYNTHETIC four-sector only, original Test3 N6 NO",
      "predeclared_joint_policies":POLICY_COUNT,
      "completed_train_policy_cases":len(records),
      "train_errors":errors,
      "training_economic_pass_count":len(acceptable),
      "holdout_finalists":len(finalists),
      "holdout_240month_cases":len(held),
      "holdout_monthly_receipts":len(periods),
      "holdout_errors":hold_errors,
      "holdout_g2j_unchanged_gate_pass_count":len(wins),
      "holdout_overdue_free_winners":sum(x["holdout_overdue_free"] for x in wins),
      "best_policy_only_candidate_not_original_certification":wins[0] if wins else None,
      "engineering_gate":len(records)==POLICY_COUNT and not errors
          and not hold_errors and len(held)==len(finalists)*len(HOLDOUT_CONTEXTS)
          and len(periods)==len(held)*TEST_MONTHS,
      "historical_acceptance_gates":"G2i/G2j 0.90 production, 0.25 real goods, nonnegative margins, debt<=24, price<=2.5, principal repaid, strict double entry",
      "new_unrevised_loan_age_diagnostic":"Per-issued dated loan outstanding after 24 periods, never aggregate outstanding mislabeled as default",
      "not_claimed":[
         "No original private 104-sector technological A/P or Test3 economics",
         "No regulator-calibrated bank capital/default loss model",
         "This ex ante prefunding rule is a finite-credit planning proxy, not a production-scheduling LP optimum",
         "Cost-plus and bank fallback are explicitly fixed ON as earlier viable preconditions; not all finance systems tested",
         "Holdout policy cannot be promoted to original 104-sector model without new independent replication",
      ]
    }
    (OUT/"G2K_GATE.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(json.dumps(verdict,indent=2),flush=True)
    if not verdict["engineering_gate"]:raise SystemExit(2)
if __name__=="__main__":main()
