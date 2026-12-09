"""N6 G2c public: explicitly funded benefits vs imagined income obligations.

This is a SYNTHETIC source-style income-accounting falsification only.
Original private household, labor, sector A/P and Test3 source are NOT
imported. Exogenous *income claims* are measured separately from bank
and employer-funded household inflows. Do NOT mark claims as paid income.
"""
from __future__ import annotations
from pathlib import Path
import csv,json,os
import numpy as np
from n6_g2b_bank_rail_and_income_falsification import BankRailEconomy,graph


class FundedIncomeEconomy(BankRailEconomy):
    def __init__(self,*args,transfer_target=0.,tax_on_sales=0.,**kwargs):
        super().__init__(*args,**kwargs)
        self.transfer_target=float(transfer_target)
        self.tax_on_sales=float(tax_on_sales)
        assert self.transfer_target>=0 and 0<=self.tax_on_sales<=1
        # The treasury cash claim is a SUBACCOUNT of the bank's current
        # compensating balance. It is never assumed spendable when absent.
        self.treasury=0.
        self.paid_transfers=0.
        self.claim_shortfalls=0.

    def step(self):
        # Source-like households claim a target benefit before spending.
        # The government may pay from genuine PAST tax receipts ONLY.
        funded=min(self.transfer_target,self.treasury)
        self.treasury-=funded
        self.bank-=funded
        self.household+=funded
        self.paid_transfers+=funded
        step=super().step()
        # Tax a stated fraction of ACTUAL cash-funded final sector sales.
        # Debit firms proportional to their existing cash; no overdraft.
        tax_target=step["final_sales"]*self.tax_on_sales
        tax=min(tax_target,float(self.firms.sum()))
        if tax>0:
            balance=np.maximum(self.firms,0.)
            shares=balance/max(float(balance.sum()),1e-12)
            tax_by_firm=np.minimum(balance,tax*shares)
            collected=float(tax_by_firm.sum())
            self.firms-=tax_by_firm
            self.bank+=collected
            self.treasury+=collected
        # This source-style expectation has no magical balance-sheet entry.
        funded_income=step["wages"]+funded
        claim=step["wages"]+self.transfer_target
        gap=max(claim-funded_income,0.)
        self.claim_shortfalls+=gap
        residual=abs(float(self.firms.sum())+self.household+self.bank-self.money0)
        assert residual<1e-8
        assert self.treasury>=-1e-9
        assert np.min(self.firms)>=-1e-9
        step.update({
          "nominal_income_claim":claim,
          "actually_funded_household_income":funded_income,
          "unfunded_claimed_income":gap,
          "benefit_paid":funded,
          "tax_receipts_this_month":tax,
          "treasury_cash_after":self.treasury,
          "consolidated_residual_after_tax":residual,
        })
        return step


def run(policy,with_sales,with_taxes,initial_cash=4.,transfer_target=.15):
    A,P=graph(4,"full")
    e=FundedIncomeEconomy(
        A=A,P=P,mode="direct",household_sales=with_sales,
        cash_months=initial_cash,credit_limit=0.,reference_scale=1.,
        wage_rate=.40,transfer_target=transfer_target,
        tax_on_sales=.20 if with_taxes else 0.)
    monthly=[]
    for t in range(48):
        row=e.step()
        monthly.append({"arm":policy,**row})
    return monthly


def main():
    dest=Path(os.getenv("N6_G2C_OUTPUT","outputs/n6_g2c"))
    dest.mkdir(parents=True,exist_ok=True)
    choices=[
      ("funded_tax_with_final_sales",True,True,4.,.15),
      ("unfunded_claim_no_taxes",True,False,4.,.15),
      ("no_final_sales_no_taxes",False,False,4.,.15),
      ("no_initial_money_no_credit",True,True,0.,.15),
      ("no_claimed_transfer",True,False,4.,0.),
    ]
    data={};allmonths=[]
    for name,sales,tax,opening,claim in choices:
        seq=run(name,sales,tax,opening,claim)
        allmonths.extend(seq)
        data[name]={
          "first_production":seq[0]["production"],
          "last_production":seq[-1]["production"],
          "total_claimed_income":sum(m["nominal_income_claim"] for m in seq),
          "total_actually_funded_income":sum(m["actually_funded_household_income"] for m in seq),
          "cumulative_unfunded_claims":sum(m["unfunded_claimed_income"] for m in seq),
          "cumulative_tax_receipts":sum(m["tax_receipts_this_month"] for m in seq),
          "cumulative_paid_transfers":sum(m["benefit_paid"] for m in seq),
          "maximum_cash_residual":max(m["consolidated_residual_after_tax"] for m in seq),
          "maximum_inventory_residual":max(m["material_residual"] for m in seq),
          "first_month_unpaid_benefit":next((m["month"] for m in seq if m["unfunded_claimed_income"]>1e-9),0),
        }
    paid=data["funded_tax_with_final_sales"]
    fake=data["unfunded_claim_no_taxes"]
    checks={
      "ledger_balanced_but_income_claim_can_be_unfunded":fake["maximum_cash_residual"]<1e-8 and fake["cumulative_unfunded_claims"]>5.,
      "past_tax_revenue_supports_real_transfers":paid["cumulative_paid_transfers"]>0 and paid["cumulative_tax_receipts"]>0,
      "explicit_funding_reduces_claim_gap":paid["cumulative_unfunded_claims"]<fake["cumulative_unfunded_claims"],
      "no_spending_prevents_tax_based_transfer_funding":data["no_final_sales_no_taxes"]["cumulative_paid_transfers"]==0,
      "no_initial_money_prevents_free_wages_or_benefits":data["no_initial_money_no_credit"]["first_production"]==0.,
      "no_source_claim_no_imaginary_transfer_shortfall":data["no_claimed_transfer"]["cumulative_unfunded_claims"]<1e-8,
      "all_cases_balance_exactly":all(v["maximum_cash_residual"]<1e-8 and v["maximum_inventory_residual"]<1e-8 for v in data.values()),
      "no_fictitious_income_is_booked_to_household":all(
          m["actually_funded_household_income"]<=m["nominal_income_claim"]+1e-9
          for m in allmonths),
    }
    # Enforce JSON-native boolean receipts: numpy comparisons may return
    # np.bool_ and JSON deliberately refuses to guess their meaning.
    checks={key:bool(value) for key,value in checks.items()}
    report={
      "schema":"N6_G2C_PUBLIC_SOURCE_STYLE_CLAIMED_VS_FUNDED_INCOME_V1",
      "source":"5 strictly synthetic 4-sector arms; NO private source economics",
      "cases":len(choices),"monthly_receipts":len(allmonths),
      "checks":checks,"all_engineering_checks_pass":all(checks.values()),
      "arms":data,
      "interpretation":"Original Test3 exogenous household income cannot be assumed funded merely because a separate firm-bank ledger balances. Benefits require an explicit payer and resources.",
      "next":"Model actual source fiscal/nonemployment transfer counterparties, reconcile authentic production/sales/payroll timing and sector prices; no new private full or smoke run yet."
    }
    with (dest/"G2C_MONTHLY_FUNDED_VS_CLAIMED_INCOME.csv").open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=allmonths[0].keys())
        w.writeheader();w.writerows(allmonths)
    (dest/"G2C_GATE.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if not report["all_engineering_checks_pass"]:raise SystemExit(2)


if __name__=="__main__":
    main()
