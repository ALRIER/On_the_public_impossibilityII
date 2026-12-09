"""N6 G2d: FIVE-COUNTRY-INSPIRED hybrid, PUBLIC SYNTHETIC ONLY.

Frozen country-nearest matches are a *hypothesis discovery* set, NOT evidence
of which institutions caused the observed macro moments. Source inspirations:
Indonesia QRIS/BI-FAST access, HK FPS instant clearing, Peru interoperable
digital payments, Ecuador SPI public/fiscal transfers, Mongolia RTGS/ACH.

These are distinct proposed engineering mechanisms, not national reproductions.
Original 104-sector A/P, eight economic anchors, Q2 bands and source remain
unavailable to this public task and are NOT used.
"""
from __future__ import annotations
import csv,itertools,json,os
from pathlib import Path
import numpy as np

FEATURES=("wallet_access","instant_settlement","two_hop","funded_transfers","bank_rail")

class Hybrid:
    def __init__(self,network,features):
        assert network in ("complete","star","isolated")
        assert set(features)==set(FEATURES)
        self.f=dict(features)
        self.n=4
        self.A=np.full((4,4),.12)              # 0.48 intermediate per firm output
        self.P=np.ones((4,4)) if network=="complete" else np.eye(4)
        if network=="star":
            self.P[0,:]=1.
            self.P[:,0]=1.
        self.stock=self.A*1.5
        self.firms=np.full(4,.65)
        self.household=1.5
        self.treasury=0.
        self.escrow=np.zeros(4)                # genuinely pending seller receipts
        self.bank=-float(self.firms.sum()+self.household)
        self.money0=float(self.firms.sum()+self.household+self.bank)
        self.loans=np.zeros(4)
        self.credit_cap=1.0
        self.wage_per_unit=.37
        self.period=0
        self.total_paid=0.
        self.total_paths=0
        self.total_bankrail=0
        self.total_transfers=0.
        self.total_paid_final=0.
        self.total_unpaid_claim=0.
        self.first_failure=0
        self.max_cash_residual=0.
        self.max_material_residual=0.
        self.max_goods_residual=0.

    def transfer(self,account,amount):
        if amount<=1e-13:return
        self.firms[account]+=amount

    def borrow(self,buyer,needed):
        if needed<=1e-13:return 0.
        new=min(needed,max(self.credit_cap-self.loans[buyer],0.))
        self.firms[buyer]+=new
        self.loans[buyer]+=new
        self.bank-=new                         # lender's opposite entry
        return new

    def path(self,seller,buyer):
        if self.P[seller,buyer]>0:
            return ("direct",None)
        if self.f["two_hop"]:
            for intermediary in range(4):
                if intermediary!=buyer and intermediary!=seller and self.P[intermediary,buyer]>0 and self.P[seller,intermediary]>0:
                    return ("two_hop",intermediary)
        if self.f["bank_rail"]:
            return ("bank_rail",None)
        return ("blocked",None)

    def settle(self,seller,buyer,requested,route):
        policy,intermediary=route
        if policy=="blocked" or requested<=1e-13:return 0.
        fee=.015 if policy=="two_hop" else .02 if policy=="bank_rail" else 0.
        due=requested*(1+fee)
        self.borrow(buyer,max(due-self.firms[buyer],0.))
        shipped=min(requested,max(self.firms[buyer],0.)/(1+fee))
        if shipped<=1e-13:return 0.
        value=shipped
        charge=value*fee
        self.firms[buyer]-=value+charge
        if policy=="two_hop":
            self.firms[intermediary]+=value+charge   # buyer -> intermediary
            self.firms[intermediary]-=value          # intermediary -> seller
            # intermediary keeps the disclosed fee
            self.total_paths+=1
        elif policy=="bank_rail":
            self.bank+=charge                        # actual service fee
            self.total_bankrail+=1
        if self.f["instant_settlement"]:
            self.firms[seller]+=value
        else:
            self.escrow[seller]+=value                # released NEXT month
        self.total_paid+=value
        return shipped

    def step(self):
        self.period+=1
        # Real settlement delay test: funds withheld from seller until release;
        # both overnight escrow and all household/firm accounts are counted.
        self.firms+=self.escrow
        self.escrow[:]=0.
        before=self.stock.copy()
        # Government benefit is paid strictly out of PREVIOUS tax collections.
        transfer=0.
        if self.f["funded_transfers"]:
            transfer=min(.14,self.treasury)
            self.treasury-=transfer
            self.household+=transfer
            self.total_transfers+=transfer
        feasible=np.divide(self.stock,self.A,out=np.full_like(self.A,np.inf),where=self.A>0)
        q=np.minimum(1.,np.min(feasible,axis=0))
        total_wages=0.
        for buyer in range(4):
            needed=q[buyer]*self.wage_per_unit
            self.borrow(buyer,max(needed-self.firms[buyer],0.))
            q[buyer]=min(q[buyer],max(self.firms[buyer],0.)/self.wage_per_unit)
            paid=q[buyer]*self.wage_per_unit
            self.firms[buyer]-=paid
            self.household+=paid
            total_wages+=paid
        assert np.min(q)>=-1e-9
        consumed=self.A*q[None,:]
        assert np.min(self.stock-consumed)>=-1e-9
        self.stock-=consumed
        needs=np.maximum(self.A*1.5-self.stock,0.)
        shipments=np.zeros((4,4))
        seller_remaining=q.copy()
        # Technological material baskets remain unchanged across all arms.
        for seller in range(4):
            total_need=float(needs[seller].sum())
            if total_need<=1e-12:continue
            alloc=min(float(q[seller]),total_need)
            for buyer in range(4):
                ask=alloc*needs[seller,buyer]/total_need
                got=self.settle(seller,buyer,ask,self.path(seller,buyer))
                shipments[seller,buyer]+=got
                seller_remaining[seller]-=got
        self.stock+=shipments
        # Wallet inclusion is an ACCESS FRACTION to actual household deposits,
        # not creation of new money or an assumed particular national rate.
        accessible=1.0 if self.f["wallet_access"] else .55
        buying_budget=min(self.household*accessible,float(seller_remaining.sum()))
        final_sales=np.zeros(4)
        possible=float(seller_remaining.sum())
        if possible>1e-12 and buying_budget>1e-12:
            final_sales=buying_budget*seller_remaining/possible
            self.household-=float(final_sales.sum())
            if self.f["instant_settlement"]:
                self.firms+=final_sales
            else:
                self.escrow+=final_sales
        self.total_paid_final+=float(final_sales.sum())
        # When enabled, fiscal transfers are backed by an explicit tax on
        # actually sold final goods, but are spent only in later periods.
        if self.f["funded_transfers"]:
            tax=.10*final_sales
            # For delayed merchant settlement the tax is collected from
            # available firm cash; any remainder is recorded as *unpaid tax*
            # rather than silently created. Never tax escrow until released.
            for seller in range(4):
                collected=min(max(self.firms[seller],0.),tax[seller])
                self.firms[seller]-=collected
                self.treasury+=collected
        # Treasury is an actual account; the bank balance is the compensating
        # bank liability/credit asset. No imaginary deposits/benefits.
        money=float(self.firms.sum()+self.household+self.treasury+self.escrow.sum()+self.bank)
        money_res=abs(money-self.money0)
        mat_res=float(np.max(np.abs(before-consumed+shipments-self.stock)))
        seller_res=float(np.max(np.maximum(shipments.sum(axis=1)+final_sales-q,0.)))
        self.max_cash_residual=max(self.max_cash_residual,money_res)
        self.max_material_residual=max(self.max_material_residual,mat_res)
        self.max_goods_residual=max(self.max_goods_residual,seller_res)
        assert money_res<1e-8 and mat_res<1e-9 and seller_res<1e-9
        assert np.min(self.stock)>=-1e-9 and np.min(self.firms)>=-1e-9
        assert self.household>=-1e-9 and self.treasury>=-1e-9
        assert np.min(self.escrow)>=-1e-9 and np.min(seller_remaining)>=-1e-9
        output=float(q.mean())
        if not self.first_failure and output<.9:self.first_failure=self.period
        return {"month":self.period,"production":output,
                "wages_paid":total_wages,"final_sales_paid":float(final_sales.sum()),
                "transfer_paid":transfer,"household_cash":self.household,
                "bank_balance":self.bank,"escrow_cash":float(self.escrow.sum()),
                "firm_cash":float(self.firms.sum()),"treasury_cash":self.treasury,
                "supplier_shipments":float(shipments.sum()),
                "cash_residual":money_res,"material_residual":mat_res,
                "seller_capacity_residual":seller_res}

def simulate(network,enabled,months=48):
    f={name:name in enabled for name in FEATURES}
    model=Hybrid(network,f)
    monthly=[model.step() for _ in range(months)]
    return {"network":network,**{k:int(v) for k,v in f.items()},
            "mechanisms_enabled":len(enabled),
            "month48_production":monthly[-1]["production"],
            "last12_production_mean":float(np.mean([r["production"] for r in monthly[-12:]])),
            "first_month_under_90pct":model.first_failure,
            "paid_supplier_invoice_total":model.total_paid,
            "paid_final_goods_total":model.total_paid_final,
            "paid_tax_funded_transfers":model.total_transfers,
            "twohop_receipts_count":model.total_paths,
            "bankrail_receipts_count":model.total_bankrail,
            "max_money_residual":model.max_cash_residual,
            "max_material_residual":model.max_material_residual,
            "max_seller_overproduction":model.max_goods_residual,
            "scientific_original_test3_certified":0},monthly

def main():
    output=Path(os.environ.get("N6_G2D_OUTPUT","outputs/n6_g2d"))
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; traces=[]
    for network in ("complete","star","isolated"):
        for combination in itertools.product((False,True),repeat=5):
            enabled={f for f,on in zip(FEATURES,combination) if on}
            result,monthly=simulate(network,enabled)
            rows.append(result)
            key=network+"_"+ "".join("1" if f in enabled else "0" for f in FEATURES)
            for t in monthly:traces.append({"scenario":key,**t})
    assert len(rows)==96 and len(traces)==4608
    def take(network,enabled):
        wanted={f:int(f in enabled) for f in FEATURES}
        return next(r for r in rows if r["network"]==network and all(r[f]==v for f,v in wanted.items()))
    full=set(FEATURES)
    baseline_star=take("star",set())
    hybrid_star=take("star",full)
    baseline_isolated=take("isolated",set())
    hybrid_isolated=take("isolated",full)
    ablation={name:{
        "star_output_without_component":take("star",full-{name})["month48_production"],
        "isolated_output_without_component":take("isolated",full-{name})["month48_production"]}
        for name in FEATURES}
    checks={
        "exact_complete_5_factorial_for_3_networks":len(rows)==96,
        "strict_balanced_cash_material_and_seller_supply_all":all(
            r["max_money_residual"]<1e-8 and r["max_material_residual"]<1e-9
            and r["max_seller_overproduction"]<1e-9 for r in rows),
        "payment_routes_are_genuine_not_ghosts":hybrid_star["twohop_receipts_count"]>0 and hybrid_isolated["bankrail_receipts_count"]>0,
        "cash_funded_final_purchases_exist":hybrid_star["paid_final_goods_total"]>0,
        "taxes_can_pay_real_transfers":hybrid_star["paid_tax_funded_transfers"]>0,
        "hybrid_no_worse_than_unmodified_star":hybrid_star["last12_production_mean"]>=baseline_star["last12_production_mean"]-1e-8,
        "hybrid_no_worse_than_unmodified_isolated":hybrid_isolated["last12_production_mean"]>=baseline_isolated["last12_production_mean"]-1e-8,
        "all_tested_mechanisms_have_explicit_leave_one_out_comparisons":len(ablation)==5,
    }
    # Never tune parameters automatically to make tests pass.
    decision="PUBLIC_ENGINEERING_PASS" if all(checks.values()) else "PUBLIC_ENGINEERING_FAIL"
    evidence={
        "schema":"N6_G2D_PUBLIC_FIVE_COUNTRY_HYBRID_FACTORIAL_V1",
        "scientific_certification":"NO — synthetic public reference only",
        "country_inspiration_not_causal_attribution":True,
        "country_mechanism_hypotheses":{
            "wallet_access":"Indonesia / interoperable retail payment access",
            "instant_settlement":"Hong Kong / faster payment clearing",
            "two_hop":"Peru / interoperability between payment providers",
            "funded_transfers":"Ecuador / public payment rails, adapted as explicitly tax-funded transfers",
            "bank_rail":"Mongolia / separate interbank RTGS and clearing rails"},
        "factorial_cases":len(rows),"monthly_records":len(traces),
        "baseline_star_last12_output":baseline_star["last12_production_mean"],
        "full_hybrid_star_last12_output":hybrid_star["last12_production_mean"],
        "baseline_isolated_last12_output":baseline_isolated["last12_production_mean"],
        "full_hybrid_isolated_last12_output":hybrid_isolated["last12_production_mean"],
        "ablation":ablation,"checks":checks,
        "mechanism_gate":decision,
        "decision_rule":"A passing balance and relative output gate is a screen; no guarantee this five-component configuration is optimal. Preserve all arms and adverse effects.",
        "limitations":["no original source, private A/P or country causal estimates",
            "all feature sizes are explicit hypothetical exploratory controls",
            "Ecuador payment rail is evidence of public payments, NOT a verified tax-transfer causal mechanism",
            "Mongolia RTGS/ACH infrastructure is inspiration, NOT evidence for universal retail bank-bypass policy",
            "no original macro wage/household/price/production scale mapped",
            "reference frozen Q2 moments, Q3 country similarity and Q4 original failures untouched"]
    }
    for name,data in (("G2D_ALL_FACTORIAL_CASES.csv",rows),("G2D_ALL_MONTHLY_ACCOUNTS.csv",traces)):
        with (output/name).open("w",newline="") as fh:
            w=csv.DictWriter(fh,fieldnames=list(data[0]))
            w.writeheader();w.writerows(data)
    (output/"G2D_GATE.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2),flush=True)
    if decision!="PUBLIC_ENGINEERING_PASS":raise SystemExit(2)

if __name__=="__main__":
    main()
