"""N6 opt-in financed bilateral supplier-settlement bridge.

Numerically self-contained, so the same source can be unit-tested in the
public neutral repository and imported by the already validated private Test3
simulation. It supplies *lagged buyer-specific paid-input coverage* to the
pre-existing Test3/N4 supplier-exposure mechanism.

IMPORTANCE: original Test3 had no matching buyer/seller cash accounts or
explicit physical intermediate inventories. This bridge is a ring-fenced
EXPERIMENTAL clearing subledger, not yet consolidated with Test3 final sales,
payroll, wealth or macro money. Do not certify full source-equivalence on the
strength of this ledger or its unit tests alone. All original Test3 behavior
is unchanged unless explicitly enabled.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np

EPS=1e-12

@dataclass
class FundedSupplierBridge:
    A: np.ndarray
    P: np.ndarray
    reference_output: np.ndarray
    initial_input_buffer_months: float = 1.5
    initial_cash_months: float = 6.0
    cumulative_credit_months: float = 2.0
    payment_headroom: float = 0.6
    route_policy: str = "direct"
    reserve_input_months: float = 0.5
    fee_two_hop: float = 0.01
    book_intermediary_transfers: bool = False
    _inputs: np.ndarray=field(init=False,repr=False)
    _cash: np.ndarray=field(init=False,repr=False)
    _bank: float=field(init=False,repr=False)
    _loans: np.ndarray=field(init=False,repr=False)
    _coverage: np.ndarray=field(init=False,repr=False)
    _money0: float=field(init=False,repr=False)
    _periods: int=field(init=False,default=0)

    def __post_init__(self):
        self.A=np.asarray(self.A,dtype=float).copy()
        self.P=np.asarray(self.P,dtype=float).copy()
        self.reference_output=np.asarray(self.reference_output,dtype=float).copy()
        n=self.A.shape[0]
        if not(self.A.shape==(n,n)==self.P.shape
               and self.reference_output.shape==(n,)
               and n>0
               and np.isfinite(self.A).all() and (self.A>=0).all()
               and np.isfinite(self.P).all() and (self.P>=0).all()
               and np.isfinite(self.reference_output).all()
               and np.all(self.reference_output>0)):
            raise ValueError("N6 bridge requires nonnegative finite 104-style A/P and positive economic reference")
        if self.route_policy not in ("direct","two_hop","zero_frictions"):
            raise ValueError("Unknown N6 financial routing policy")
        for k in ("initial_input_buffer_months","initial_cash_months",
                  "cumulative_credit_months","payment_headroom",
                  "reserve_input_months","fee_two_hop"):
            v=float(getattr(self,k))
            if not np.isfinite(v) or v<0:
                raise ValueError(f"Invalid N6 financial control: {k}")
        self._inputs=self.A*self.reference_output[None,:]*self.initial_input_buffer_months
        costs=self.A*self.reference_output[None,:]
        self._cash=np.maximum(np.sum(costs,axis=0)*self.initial_cash_months,EPS)
        self._bank=-float(np.sum(self._cash))
        self._money0=self._bank+float(np.sum(self._cash))
        self._loans=np.zeros(n)
        self._coverage=np.ones(n)
        self._periods=0

    def buyer_coverage(self)->np.ndarray:
        return self._coverage.copy()

    def input_feasible_production_cap(self)->np.ndarray:
        """Physical Leontief upper bound for next-month buyer output.

        Every strictly positive frozen A[i,j] needs its own inventory I[i,j].
        A[i,j]=0 is nonbinding. No payment graph P term appears here.
        Production in physical units must not exceed min_i(I[i,j]/A[i,j]).
        This check uses carried stocks BEFORE new period purchases; settled
        receipts become available in the NEXT period.
        """
        ratio=np.divide(
            self._inputs,self.A,
            out=np.full_like(self.A,np.inf),
            where=self.A>0.)
        result=np.minimum(np.min(ratio,axis=0),1e15)
        if not(np.all(np.isfinite(result)) and np.all(result>=0.)):
            raise RuntimeError("N6 input-feasible production cap invalid")
        return result.copy()

    def fingerprint(self)->dict:
        return {"periods":self._periods,
                "total_cash":float(np.sum(self._cash)),
                "bank_cash":float(self._bank),
                "money_residual":float(abs(np.sum(self._cash)+self._bank-self._money0)),
                "total_loans":float(np.sum(self._loans)),
                "input_stock":float(np.sum(self._inputs)),
                "minimum_buyer_coverage":float(np.min(self._coverage))}

    def step(self,production,prices,desired_output,*,seller_disruption=None,
             strict_physical_feasibility=False)->dict:
        """One monthly input-consumption and financed-settlement transition.

        Input receipts are physically limited by the period's *separate*
        production allotment; bank loans are double-entry cash transfers.
        Buyer coverage is a forward-looking lagged input availability signal,
        not a direct replacement for the old Test3 economic parameter vector.
        """
        q=np.asarray(production,dtype=float)
        prices=np.asarray(prices,dtype=float)
        desired=np.asarray(desired_output,dtype=float)
        n=len(self.reference_output)
        if not(q.shape==prices.shape==desired.shape==(n,)
               and np.isfinite(q).all() and (q>=0).all()
               and np.isfinite(prices).all() and np.all(prices>0)
               and np.isfinite(desired).all() and (desired>=0).all()):
            raise ValueError("Invalid production, price or desired-output vectors")
        if strict_physical_feasibility:
            if np.any(q>self.input_feasible_production_cap()+1e-9):
                raise ValueError(
                    "N6 demanded production exceeds buyer-specific physical "
                    "input stocks: the production stage must cap q first")
        shock=np.zeros(n) if seller_disruption is None else np.asarray(seller_disruption,dtype=float)
        if not(shock.shape==(n,) and np.isfinite(shock).all()
               and np.all((shock>=0)&(shock<=1))):
            raise ValueError("Invalid supplier delivery shock fractions")
        before=self._inputs.copy()
        budget_before=self._cash.copy()
        bank_before=float(self._bank)
        # Consumption of actual held intermediate inputs. If requirements
        # exceed stocks, the gap is recorded and will affect lagged coverage.
        required=self.A*q[None,:]
        consumed=np.minimum(before,required)
        shortage=required-consumed
        self._inputs-=consumed
        # Ex ante next-period input orders at frozen technological intensities.
        baseline=np.maximum(desired,q)
        target=self.A*baseline[None,:]*(1+self.reserve_input_months)
        requested=np.maximum(target-self._inputs,0.)
        # Fair, deterministic supplier-level rationing (not buyer-loop bias).
        allotment=np.maximum(q*(1-shock),0.)
        totals=np.sum(requested,axis=1)
        share=np.divide(allotment,totals,out=np.ones(n),where=totals>EPS)
        available=requested*np.minimum(share,1.0)[:,None]
        # Only a real eligible financial route authorizes a bilateral invoice.
        eligible=self.P>0
        if self.route_policy=="two_hop":
            direct=eligible.copy()
            eligible |= ((direct.astype(np.int16)@direct.astype(np.int16))>0)
        elif self.route_policy=="zero_frictions":
            eligible=np.ones((n,n),dtype=bool)
        shipments=np.zeros_like(self.A)
        true_two_hop_transactions=0
        invoice_paid=0.;borrowed=0.;paid_fees=0.;route_denied=0.
        paid_input_shortfall=0.;funding_shortfall=0.
        for j in range(n):
            for i in range(n):
                ask=float(available[i,j])
                if ask<=EPS:continue
                if not eligible[i,j]:
                    route_denied+=ask
                    continue
                fee=(self.fee_two_hop if self.route_policy=="two_hop"
                     and self.P[i,j]<=0 else 0.)
                intermediary=None
                if fee>0 and self.book_intermediary_transfers:
                    # P[supplier,buyer] encodes seller -> buyer eligibility.
                    # Actual monetary path: buyer j -> middle k -> seller i.
                    intermediary=next((k for k in range(n)
                        if k!=i and k!=j and self.P[k,j]>0 and self.P[i,k]>0),None)
                    if intermediary is None:
                        route_denied+=ask
                        continue
                if self.route_policy=="zero_frictions":
                    # No *network* friction: payments may still require
                    # explicitly booked bank credit and have no fee.
                    fee=0.
                # Ex ante capacity is based on the PHYSICAL baseline input
                # invoice, not on the payment proxy P's normalized weights.
                throughput=(1.+self.payment_headroom)*float(self.A[i,j])*float(self.reference_output[j])
                max_quantity=min(ask,max(throughput,0.))
                if max_quantity<ask:paid_input_shortfall+=ask-max_quantity
                invoice=max_quantity*float(prices[i])*(1.+fee)
                cash_available=max(float(self._cash[j]),0.)
                if invoice>cash_available:
                    if self.route_policy=="zero_frictions":
                        allowance=invoice-cash_available
                    else:
                        limit=self.cumulative_credit_months*float(self.reference_output[j])
                        allowance=min(invoice-cash_available,
                                      max(limit-float(self._loans[j]),0.))
                    if allowance>0:
                        self._cash[j]+=allowance
                        self._bank-=allowance
                        self._loans[j]+=allowance
                        borrowed+=allowance
                affordable=max(float(self._cash[j]),0.)/(float(prices[i])*(1.+fee))
                settle=max(min(max_quantity,affordable),0.)
                funding_shortfall+=max(max_quantity-settle,0.)
                if settle<=EPS:continue
                fee_cash=settle*float(prices[i])*fee
                amount=settle*float(prices[i])
                self._cash[j]-=amount+fee_cash
                if intermediary is not None:
                    # Record both legs (atomic, no overnight netting): buyer
                    # funds the intermediary, who remits the actual invoice
                    # to the physical seller and retains a contracted fee.
                    self._cash[intermediary]+=amount+fee_cash
                    self._cash[intermediary]-=amount
                    self._cash[i]+=amount
                    true_two_hop_transactions+=1
                else:
                    self._cash[i]+=amount
                    self._bank+=fee_cash
                invoice_paid+=amount
                paid_fees+=fee_cash
                shipments[i,j]=settle
        self._inputs+=shipments
        # Fraction of each buyer's *complete essential-input basket*
        # available for next-month production, not an average proxy moment.
        next_need=self.A*np.maximum(desired,self.reference_output)[None,:]
        fractions=np.divide(self._inputs,next_need,
                            out=np.full_like(self.A,np.inf),where=next_need>EPS)
        fractions[next_need<=EPS]=np.inf
        self._coverage=np.minimum(np.min(fractions,axis=0),1.)
        self._coverage=np.clip(self._coverage,0.,1.)
        # Ledger identities are computed from actual compensated transfers.
        material_res=float(np.max(np.abs(
            before+shipments-consumed-self._inputs)))
        money_res=float(abs(self._bank+float(np.sum(self._cash))-self._money0))
        seller_supply_res=float(np.max(np.maximum(np.sum(shipments,axis=1)-allotment,0.)))
        if material_res>1e-9 or money_res>1e-9 or seller_supply_res>1e-9:
            raise RuntimeError("N6 goods, funding or seller allotment double-entry identity failed")
        if np.min(self._inputs)<-EPS or np.min(self._cash)<-EPS:
            raise RuntimeError("N6 negative stocks/cash prohibited")
        self._periods+=1
        return {
          "period":self._periods,
          "requested_units":float(np.sum(requested)),
          "physically_allocatable_units":float(np.sum(available)),
          "settled_units":float(np.sum(shipments)),
          "input_consumption_units":float(np.sum(consumed)),
          "unmet_current_input_units":float(np.sum(shortage)),
          "route_denied_units":float(route_denied),
          "capacity_shortfall_units":float(paid_input_shortfall),
          "funding_shortfall_units":float(funding_shortfall),
          "new_credit":float(borrowed),
          "invoice_paid":float(invoice_paid),
          "bank_fee_paid":float(paid_fees if not self.book_intermediary_transfers else 0.),
          "real_two_hop_intermediary_transactions":true_two_hop_transactions,
          "minimum_buyer_coverage":float(np.min(self._coverage)),
          "mean_buyer_coverage":float(np.mean(self._coverage)),
          "material_residual":material_res,
          "cash_residual":money_res,
          "seller_supply_residual":seller_supply_res,
          "cash_before_total":float(np.sum(budget_before)+bank_before),
          "cash_after_total":float(np.sum(self._cash)+self._bank),
        }
