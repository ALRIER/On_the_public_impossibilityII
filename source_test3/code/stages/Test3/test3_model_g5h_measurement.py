from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from engine.firms import update_expected_demand, desired_finished_inventory, desired_production
from engine.goods import update_accounting_signal
from engine.households import update_permanent_income, update_income_uncertainty, target_buffer_wealth, planned_expenditure
from engine.labor import matching_flow
from stages.Test3.test3_data import (
    taste_weights, wealth_quantiles, io_matrix, shock_history,
    direct_parameters, aligned_monthly_shocks, labor_context, macro_context,
    temporal_phase_profile
)

PARAMETER_ORDER=(
    "lambda_Y","alpha_C","gamma_Y","lambda_sigma",
    "phi","kappa_M","varsigma","lambda_p","lambda_D","lambda_I"
)

_NETWORK_MOMENT_CACHE: dict[tuple,dict[str,float]]={}

@dataclass
class SimulationResult:
    moments: dict[str,float]
    diagnostics: dict[str,float]

def _lag1(x: np.ndarray) -> float:
    x=np.asarray(x,dtype=float)
    if len(x)<3 or np.std(x[:-1])<1e-12 or np.std(x[1:])<1e-12:
        return 0.0
    return float(np.corrcoef(x[:-1],x[1:])[0,1])

def _corr(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    n=min(len(a),len(b))
    if n<3 or np.std(a[-n:])<1e-12 or np.std(b[-n:])<1e-12:
        return 0.0
    return float(np.corrcoef(a[-n:],b[-n:])[0,1])

def _tail_moments(prefix: str, x: np.ndarray, out: dict[str,float]):
    x=np.asarray(x,dtype=float)
    sd=max(float(np.std(x,ddof=1)),1e-12)
    out[f"PAT009_{prefix}_INNOVATION_Q05"]=float(np.quantile(x,0.05))
    out[f"PAT009_{prefix}_INNOVATION_Q95"]=float(np.quantile(x,0.95))
    out[f"PAT009_{prefix}_INNOVATION_ABS_Q95_OVER_SD"]=float(np.quantile(np.abs(x),0.95)/sd)

def _block_bootstrap_series(x: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Circular calibration-only block bootstrap with data-derived block length."""
    x=np.asarray(x,dtype=float)
    if len(x)==0:
        return np.zeros(size,dtype=float)
    block=max(2,min(int(round(math.sqrt(len(x)))),len(x)))
    out=[]
    while len(out)<size:
        start=int(rng.integers(0,len(x)))
        idx=(start+np.arange(block))%len(x)
        out.extend(x[idx].tolist())
    return np.asarray(out[:size],dtype=float)

def _payment_proxy_matrix(
    A: np.ndarray,
    retained_requirement_share: float,
    intensity_exponent: float,
) -> np.ndarray:
    """Translate IO technical dependence into a transaction-intensity proxy.

    Payment flows are not identical to IO coefficients. For each buyer column,
    retain supplier links up to the prospectively frozen cumulative requirement
    share and apply the frozen intensity exponent. The default configuration uses
    exponent 1.0, so no ex-post convex reweighting is introduced. Separate-source
    payment validation targets are never read by this mapping.
    """
    out=np.zeros_like(A,dtype=float)
    for j in range(A.shape[1]):
        col=np.maximum(np.asarray(A[:,j],dtype=float),0.0)
        total=float(col.sum())
        if total<=0:
            continue
        idx=np.flatnonzero(col>0)
        order=idx[np.argsort(col[idx])[::-1]]
        cumulative=0.0
        keep=[]
        for i in order:
            keep.append(int(i))
            cumulative+=float(col[i])
            if cumulative/total>=retained_requirement_share:
                break
        raw=np.zeros_like(col)
        raw[keep]=col[keep]**float(intensity_exponent)
        s=float(raw.sum())
        if s>0:
            raw*=total/s
        out[:,j]=raw
    return out

def _network_validation_moments(A: np.ndarray, settings: dict) -> dict[str,float]:
    # N2/N3 structural reintegration: keep the technological IO matrix used by
    # the Economic Engine unchanged and replace only the realized payment-support
    # validation proxy with the prospectively frozen N1b mechanism.
    n1b_z=settings.get("network_n1b_z")
    if n1b_z is not None:
        from stages.Test3.network_structural_closure_n1b import evaluate as evaluate_n1b
        z=np.asarray(n1b_z,dtype=float)
        if z.shape!=(10,):
            raise ValueError("network_n1b_z must contain exactly ten normalized controls.")
        _,rows,_=evaluate_n1b(A,z)
        return {tid:float(value) for tid,value,_passed,_gap in rows}

    retained=float(settings["network_retained_requirement_share"])
    exponent=float(settings["network_intensity_exponent"])
    io_derived=bool(settings.get("network_io_derived_proxy",False))
    total_requirements=bool(settings.get("network_total_requirements_proxy",False))
    significance_proxy=bool(settings.get("network_calibration_significance_proxy",False))
    unthresholded_indirect=bool(settings.get("network_unthresholded_indirect_proxy",False))
    supported_indirect=bool(settings.get("network_supported_indirect_proxy",False))
    tail_concentration=bool(settings.get("network_tail_concentration_proxy",False))
    mass_constrained=bool(settings.get("network_mass_constrained_proxy",False))
    buyer_heterogeneity=bool(settings.get("network_buyer_heterogeneity_proxy",False))
    cache_key=(retained,exponent,io_derived,total_requirements,significance_proxy,unthresholded_indirect,supported_indirect,tail_concentration,mass_constrained,buyer_heterogeneity)
    if cache_key in _NETWORK_MOMENT_CACHE:
        return dict(_NETWORK_MOMENT_CACHE[cache_key])
    network_A=A
    if unthresholded_indirect:
        Apos=np.maximum(A,0.0)
        expanded=Apos+(Apos@Apos)
        network_A=expanded
        hh=[]
        for j in range(Apos.shape[1]):
            col=Apos[:,j]
            s=float(col.sum())
            if s>0:
                p=col/s
                hh.append(float(np.sum(p*p)))
        if hh:
            hmed=max(float(np.median(hh)),1e-12)
            hq90=max(float(np.quantile(hh,0.90)),hmed)
            exponent=float(np.sqrt(hq90/hmed))
        else:
            exponent=1.0
        retained=1.0
    elif supported_indirect:
        Apos=np.maximum(A,0.0)
        second=Apos@Apos
        positive_second=second[second>0.0]
        support_floor=float(np.median(positive_second)) if len(positive_second) else 0.0
        indirect_weight=float(np.median(np.sum(Apos,axis=0)))
        supported=np.where(second>=support_floor,second,0.0)
        network_A=Apos+indirect_weight*supported
        exponent=1.0
        retained=1.0
    elif tail_concentration:
        Apos=np.maximum(A,0.0)
        indirect_weight=float(np.median(np.sum(Apos,axis=0)))
        base_network=Apos+indirect_weight*(Apos@Apos)
        direct_hhi=[]
        for j in range(Apos.shape[1]):
            col=Apos[:,j]
            s=float(col.sum())
            direct_hhi.append(float(np.sum((col/s)**2)) if s>0 else 0.0)
        positive_hhi=[x for x in direct_hhi if x>0.0]
        cutoff=float(np.quantile(positive_hhi,0.75)) if positive_hhi else 0.0
        hmed=max(float(np.median(positive_hhi)),1e-12) if positive_hhi else 1.0
        hq90=max(float(np.quantile(positive_hhi,0.90)),hmed) if positive_hhi else hmed
        tail_power=max(float(np.sqrt(hq90/hmed)),1.0)
        network_A=base_network.copy()
        for j,hhi in enumerate(direct_hhi):
            if hhi>=cutoff and hhi>0:
                col=np.maximum(network_A[:,j],0.0)
                total=float(col.sum())
                transformed=col**tail_power
                s=float(transformed.sum())
                if total>0 and s>0:
                    network_A[:,j]=transformed*(total/s)
        io_hhi=float(np.median(positive_hhi)) if positive_hhi else 0.0
        exponent=1.0+io_hhi
    elif mass_constrained:
        Apos=np.maximum(A,0.0)
        second=Apos@Apos
        indirect_weight=float(np.median(np.sum(Apos,axis=0)))
        expanded=Apos+indirect_weight*second
        network_A=np.zeros_like(expanded)
        for j in range(Apos.shape[1]):
            direct_count=int(np.count_nonzero(Apos[:,j]>0.0))
            reachable=np.flatnonzero(expanded[:,j]>0.0)
            if len(reachable)==0:
                continue
            k=int(round(math.sqrt(max(direct_count,1)*len(reachable))))
            k=max(1,min(k,len(reachable)))
            selected=reachable[np.argsort(expanded[reachable,j])[::-1][:k]]
            total=float(np.sum(Apos[:,j]))
            raw=np.zeros(Apos.shape[0],dtype=float)
            raw[selected]=expanded[selected,j]
            s=float(raw.sum())
            if s>0 and total>0:
                raw*=total/s
            network_A[:,j]=raw
        retained=1.0
        exponent=1.0
    elif buyer_heterogeneity:
        Apos=np.maximum(A,0.0)
        indirect_weight=float(np.median(np.sum(Apos,axis=0)))
        network_A=Apos+indirect_weight*(Apos@Apos)
        exponent=1.0
    elif significance_proxy:
        Apos=np.maximum(A,0.0)
        positive=Apos[Apos>0.0]
        significance_floor=float(np.median(positive)) if len(positive) else 0.0
        colsum=np.sum(Apos,axis=0)
        indirect_weight=float(np.median(colsum))
        expanded=Apos+indirect_weight*(Apos@Apos)
        network_A=np.where(expanded>=significance_floor,expanded,0.0)
        hh=[]
        for j in range(Apos.shape[1]):
            col=Apos[:,j]
            s=float(col.sum())
            if s>0:
                p=col/s
                hh.append(float(np.sum(p*p)))
        if hh:
            hmed=max(float(np.median(hh)),1e-12)
            hq90=max(float(np.quantile(hh,0.90)),hmed)
            exponent=float(np.sqrt(hq90/hmed))
        else:
            exponent=1.0
        retained=1.0
    elif total_requirements:
        Apos=np.maximum(A,0.0)
        spectral_radius=float(np.max(np.abs(np.linalg.eigvals(Apos))))
        if spectral_radius>=0.999:
            Apos=Apos*(0.999/max(spectral_radius,1e-12))
        network_A=np.maximum(np.linalg.inv(np.eye(Apos.shape[0])-Apos)-np.eye(Apos.shape[0]),0.0)
        exponent=1.0
    elif io_derived:
        colsum=np.sum(np.maximum(A,0.0),axis=0)
        indirect_weight=float(np.median(colsum))
        positive_hhi=[]
        for j in range(A.shape[1]):
            col=np.maximum(A[:,j],0.0)
            s=float(col.sum())
            if s>0:
                p=col/s
                positive_hhi.append(float(np.sum(p*p)))
        io_hhi=float(np.median(positive_hhi)) if positive_hhi else 0.0
        network_A=np.maximum(A,0.0)+indirect_weight*(np.maximum(A,0.0)@np.maximum(A,0.0))
        exponent=1.0+io_hhi
    if not 0.0 < retained <= 1.0:
        raise ValueError("network_retained_requirement_share must lie in (0,1].")
    if exponent <= 0.0:
        raise ValueError("network_intensity_exponent must be positive.")
    P=_payment_proxy_matrix(network_A,retained,exponent)
    if buyer_heterogeneity:
        Apos=np.maximum(A,0.0)
        direct_hhi=[]
        for j in range(Apos.shape[1]):
            col=Apos[:,j]
            s=float(col.sum())
            direct_hhi.append(float(np.sum((col/s)**2)) if s>0 else 0.0)
        positive=[x for x in direct_hhi if x>0.0]
        hmed=max(float(np.median(positive)),1e-12) if positive else 1.0
        for j,hhi in enumerate(direct_hhi):
            col=np.maximum(P[:,j],0.0)
            total=float(col.sum())
            if total<=0 or hhi<=0:
                continue
            local_power=max(math.sqrt(hhi/hmed),0.5)
            transformed=np.where(col>0.0,col**local_power,0.0)
            s=float(transformed.sum())
            if s>0:
                P[:,j]=transformed*(total/s)
    pos=P>0
    pair_weights=P.flatten()
    total=max(float(pair_weights.sum()),1e-12)
    pair_share=pair_weights/total
    hhi_pair=float(np.sum(pair_share**2))
    supplier_hhi=[]; top=[]
    for j in range(P.shape[1]):
        col=P[:,j]
        s=float(col.sum())
        if s<=0: continue
        p=col/s
        supplier_hhi.append(float(np.sum(p**2)))
        top.append(float(np.max(p)))
    result={
        "PAT008_PAYMENT_POSITIVE_PAIR_DENSITY":float(np.mean(pos)),
        "PAT008_PAYMENT_PAIR_VALUE_HHI":hhi_pair,
        "PAT008_PAYMENT_SUPPLIER_VALUE_HHI_MEDIAN":float(np.median(supplier_hhi)),
        "PAT008_PAYMENT_SUPPLIER_VALUE_HHI_Q90":float(np.quantile(supplier_hhi,0.90)),
        "PAT008_PAYMENT_TOP_SUPPLIER_VALUE_SHARE_MEDIAN":float(np.median(top)),
        "PAT008_PAYMENT_TOP_SUPPLIER_VALUE_SHARE_Q90":float(np.quantile(top,0.90)),
    }
    _NETWORK_MOMENT_CACHE[cache_key]=dict(result)
    return result

def initialization_registry(parameters: dict[str,float], settings: dict) -> list[dict]:
    direct=direct_parameters()
    labor=labor_context()
    eta_l=float(direct["eta_L_common_core"])
    eta_k=float(direct["eta_K_common_core"])
    ft_weight=float(labor.get("full_time_weight",0.75))
    l0=ft_weight*float(direct.get("full_time_capacity",1.0))+(1.0-ft_weight)*float(direct.get("part_time_capacity",1.0))
    k0=1.0
    a0=1.0/max((k0**eta_k)*(l0**eta_l),1e-12)
    i0=max(float(settings["finished_inventory_coverage_months"]),1e-9)
    w0=1.0
    rows=[
        {"variable_id":"V008","parameter_name":"A_f_0","value":a0,"unit":"normalized_productivity","rule":"unit_output_reconciliation_given_K0_L0"},
        {"variable_id":"V009","parameter_name":"K_f_0","value":k0,"unit":"normalized_capital","rule":"representative_sector_capital_numeraire"},
        {"variable_id":"V010","parameter_name":"L_f_0","value":l0,"unit":"normalized_labor_capacity","rule":"EI046_weighted_capacity_groups"},
        {"variable_id":"V014","parameter_name":"I_f_0","value":i0,"unit":"normalized_finished_inventory","rule":"kappa_I_times_unit_initial_expected_demand"},
        {"variable_id":"V077","parameter_name":"w_s_0","value":w0,"unit":"normalized_wage_per_labor_unit","rule":"ASHE_EI023_wage_numeraire"},
    ]
    implied=a0*(k0**eta_k)*(l0**eta_l)
    if abs(implied-1.0)>1e-10:
        raise ValueError("Scale initialization does not reconcile normalized unit output.")
    if any((not np.isfinite(float(r["value"]))) or float(r["value"])<=0 for r in rows):
        raise ValueError("Scale initialization produced a nonpositive/nonfinite value.")
    return rows

def simulate(parameters: dict[str,float], periods: int, warmup: int, seed: int, settings: dict | None = None) -> SimulationResult:
    settings=settings or {}
    rng=np.random.default_rng(seed)
    phase_rng=np.random.default_rng(seed+7919)
    direct=direct_parameters()
    A=io_matrix()
    n=A.shape[0]
    # N4 is opt-in: the historical simulator is bit-for-bit unchanged when absent.
    n4=settings.get("n4_coupling")
    n4_on=n4 is not None
    if n4_on:
        P4=np.asarray(n4["payment_weights"],dtype=float)
        if P4.shape!=(n,n) or not np.isfinite(P4).all() or np.any(P4<0):
            raise ValueError("N4 requires finite nonnegative sector-by-sector payment weights.")
        sums4=P4.sum(axis=0)
        W4=np.divide(P4,sums4[None,:],out=np.zeros_like(P4),where=sums4[None,:]>0)
        for j in np.flatnonzero(sums4<=0):
            W4[j,j]=1.0
        source4=int(n4["shock_source"])
        if not 0<=source4<n: raise ValueError("N4 invalid shock source.")
        intensity4=float(n4["shock_intensity"])
        beta4=float(n4["supplier_exposure_beta"])
        employment4=float(n4["employment_response"])
        duration4=int(n4["shock_duration"])
        if not(0<=intensity4<=1 and 0<=beta4<=1 and 0<=employment4<=1 and duration4>=0):
            raise ValueError("N4 scenario outside declared physical bounds.")
        prev4=np.ones(n)
        exposure4=0.0
        n4_production=[]; n4_delivered=[]; n4_employment=[]; n4_input_shortfalls=[]
        # N6 is strictly opt-in via the established N4 supplier-coupling seam.
        # The legacy certified Test3 code path stays unchanged if absent.
        n6_spec=n4.get("n6_funded_settlement")
        n6_on=n6_spec is not None
        if n6_on:
            if not isinstance(n6_spec,dict):
                raise ValueError("N6 funded settlement requires explicit settings")
            n6_integration_mode=str(n6_spec.get("integration_mode","active"))
            if n6_integration_mode not in ("active","observe_only"):
                raise ValueError("N6 integration_mode must be active or observe_only")
            n6_g4_on=(n6_integration_mode=="active" and n6_spec.get("source_cashflow_mode")=="g4_enhanced")
            n6_g2_on=(n6_integration_mode=="active" and
                     n6_spec.get("source_cashflow_mode") in ("g2_source_linked","g4_enhanced"))
            if n6_g4_on:
                from stages.Test3.n6_g5h_measurement_bridge import DeepSourceBridge
                n6_bridge_class=DeepSourceBridge
            elif n6_g2_on:
                from stages.Test3.n6_g2_source_cashflow_bridge import SourceCashFlowBridge
                n6_bridge_class=SourceCashFlowBridge
            else:
                from stages.Test3.n6_funded_bilateral_bridge import FundedSupplierBridge
                n6_bridge_class=FundedSupplierBridge
            n6_extra=({"initial_household_cash":float(n6_spec.get("initial_household_cash",12.))}
                       if n6_g2_on else {})
            if n6_g4_on:
                n6_extra.update(n6_spec.get("g4_controls",{}))
            n6_bridge=n6_bridge_class(
                A,P4,reference_output=((1-float(n6_spec.get("reference_blend",0.)))*np.ones(n)+float(n6_spec.get("reference_blend",0.))*np.linalg.solve(np.eye(n)-A,np.ones(n))/np.mean(np.linalg.solve(np.eye(n)-A,np.ones(n))) if n6_g4_on else np.ones(n)),
                initial_input_buffer_months=float(n6_spec["initial_input_buffer_months"]),
                initial_cash_months=float(n6_spec["initial_cash_months"]),
                cumulative_credit_months=float(n6_spec["cumulative_credit_months"]),
                payment_headroom=float(n6_spec["payment_headroom"]),
                route_policy=str(n6_spec["route_policy"]),
                reserve_input_months=float(n6_spec["reserve_input_months"]),
                **n6_extra,
            )
            n6_g2_receipts=[]
            n6_receipts=[]
    labor=labor_context()
    macro=macro_context()
    groups=list(taste_weights())
    taste=taste_weights()
    wealth_q=wealth_quantiles()
    phase_grid,phase_probs=temporal_phase_profile()
    purchase_phases=[]

    # Initial household state: published wealth template and ten income groups.
    wealth=np.interp(np.linspace(0.1,0.9,len(groups)),np.linspace(0.1,0.9,len(wealth_q)),wealth_q)
    wealth=wealth/max(float(np.median(wealth)),1.0)
    permanent=np.linspace(0.65,1.45,len(groups))
    uncertainty=np.full(
        len(groups),
        max(float(direct["sigma_Y_initial"]),1e-9),
    )
    ft_weight=labor.get("full_time_weight",0.75)
    weekly_hours=(
        ft_weight*labor.get("full_time_weekly_hours",36.0)
        +(1.0-ft_weight)*labor.get("part_time_weekly_hours",17.0)
    )
    capacity=np.where(np.arange(len(groups))<round(ft_weight*len(groups)),
                      direct.get("full_time_capacity",1.15),
                      direct.get("part_time_capacity",0.52))
    worker_population=max(float(settings.get("synthetic_workers",10000)),100.0)
    group_mass=worker_population/max(len(groups),1)
    employment_rate=np.full(
        len(groups),
        float(settings["initial_employment_rate"]),
        dtype=float,
    )
    workers_per_group=max(int(round(worker_population/max(len(groups),1))),1)
    employed_counts=np.rint(employment_rate*workers_per_group).astype(int)

    # Sector state.
    prices=np.ones(n)
    expected_price_growth=np.zeros(n)
    expected_sector=np.ones(n)
    inventory=np.full(
        n,
        max(float(settings["finished_inventory_coverage_months"]),1e-6),
    )
    previous_requests=np.ones(n)
    previous_desired_production=np.ones(n)
    previous_sector_capacity=np.ones(n)
    capital_income_months=max(float(settings.get("capital_income_months",60.0)),12.0)
    depreciation=min(max(float(settings.get("capital_depreciation_monthly",0.004)),0.0),0.05)
    initial_income_scale=max(float(np.sum(permanent*capacity)),1e-9)
    capital_stock=capital_income_months*initial_income_scale
    initial_capital_stock=capital_stock

    # Joint monthly shock innovations: preserve empirical dependence, rescale to frozen SDs.
    monthly_channels, H=aligned_monthly_shocks()
    if len(H)<2: raise ValueError("Insufficient aligned monthly shock history")
    block=max(3,min(int(settings.get("shock_block_months",24)),len(H)))
    pieces=[]
    while sum(len(x) for x in pieces)<periods:
        start=int(rng.integers(0,max(len(H)-block+1,1)))
        pieces.append(H[start:start+block])
    sampled=np.vstack(pieces)[:periods].copy()
    if bool(settings.get("shock_covariance_recolor",False)):
        base_mean=np.mean(H,axis=0)
        base_sd=np.maximum(np.std(H,axis=0,ddof=1),1e-12)
        target=(H-base_mean)/base_sd
        sample=(sampled-base_mean)/base_sd
        sample=sample-np.mean(sample,axis=0)
        sample_cov=np.cov(sample,rowvar=False)
        target_cov=np.cov(target,rowvar=False)
        def _root(mat,power):
            vals,vecs=np.linalg.eigh((mat+mat.T)/2.0)
            vals=np.maximum(vals,1e-10)
            return (vecs*(vals**power))@vecs.T
        recolored=sample@_root(sample_cov,-0.5)@_root(target_cov,0.5)
        sampled=recolored*base_sd+base_mean
    if bool(settings.get("latent_factor_shocks",False)):
        base_mean=np.mean(H,axis=0)
        base_sd=np.maximum(np.std(H,axis=0,ddof=1),1e-12)
        target=(H-base_mean)/base_sd
        sample=(sampled-base_mean)/base_sd
        corr=np.cov(target,rowvar=False)
        vals,vecs=np.linalg.eigh((corr+corr.T)/2.0)
        order=np.argsort(vals)[::-1]
        vals=vals[order]
        vecs=vecs[:,order]
        positive_vals=np.maximum(vals,0.0)
        total_var=max(float(np.sum(positive_vals)),1e-12)
        cumulative=np.cumsum(positive_vals)/total_var
        keep=max(1,int(np.searchsorted(cumulative,0.80)+1))
        loadings=vecs[:,:keep]
        sample_centered=sample-np.mean(sample,axis=0)
        sampled=(sample_centered@loadings@loadings.T)*base_sd+base_mean
    ch_index={c:i for i,c in enumerate(monthly_channels)}
    prefix_map={
        "demand":"final_demand",
        "input_cost":"external_price_cost",
        "production_supply":"real_supply_production",
        "services_supply":"real_supply_services",
        "labor_availability":"labor_availability",
    }
    innovations={}
    shock_state={}
    for c,prefix in prefix_map.items():
        raw=sampled[:,ch_index[c]]
        base=H[:,ch_index[c]]
        raw=(raw-np.mean(base))/max(np.std(base,ddof=1),1e-12)
        sd=direct[f"{prefix}_innovation_sd"]
        innovations[c]=raw*sd
        phi=direct[f"{prefix}_ar1_phi"]
        state=np.zeros(periods)
        for t in range(1,periods):
            state[t]=phi*state[t-1]+innovations[c][t]
        shock_state[c]=state

    # Quarterly productivity innovations use their own empirical residual pool.
    hist=shock_history()
    prod_raw=hist.get("productivity",np.zeros(8))
    prod_raw=(prod_raw-np.mean(prod_raw))/max(np.std(prod_raw,ddof=1),1e-12)
    prod_step=max(int(settings.get("productivity_update_months",3)),1)
    prod_innov=np.zeros(periods)
    prod_state=np.zeros(periods)
    phi_prod=direct["productivity_ar1_phi"]
    state_value=0.0
    n_prod_draws=len(range(0,periods,prod_step))
    if bool(settings.get("productivity_regime_moment_preserving",False)):
        prod_draws=_block_bootstrap_series(prod_raw,n_prod_draws,rng)
        # Preserve the calibration-side first two moments while retaining
        # contiguous regime ordering/tail structure. This isolates the C13F
        # tail-shape signal from finite-sample mean/variance drift.
        draw_mean=float(np.mean(prod_draws))
        draw_sd=max(float(np.std(prod_draws,ddof=1)),1e-12)
        target_mean=float(np.mean(prod_raw))
        target_sd=max(float(np.std(prod_raw,ddof=1)),1e-12)
        prod_draws=(prod_draws-draw_mean)*(target_sd/draw_sd)+target_mean
    elif bool(settings.get("regime_block_sampling",False)) or bool(settings.get("productivity_regime_only",False)):
        prod_draws=_block_bootstrap_series(prod_raw,n_prod_draws,rng)
    else:
        prod_draws=rng.choice(prod_raw,size=n_prod_draws,replace=True)
    for draw_i,t in enumerate(range(0,periods,prod_step)):
        innovation=float(prod_draws[draw_i])*direct["productivity_innovation_sd"]
        prod_innov[t]=innovation
        state_value=phi_prod*state_value+innovation
        prod_state[t:min(t+prod_step,periods)]=state_value

    # BICS/dispersion processes are direct calibrated inputs but validation checks withheld moments.
    bics_hist=hist.get("supply_chain_shortage",np.asarray([direct.get("supply_shortage_mean",0.19)]))
    disp_hist=hist.get("cross_sector_growth_dispersion",np.asarray([direct.get("sector_supply_dispersion_mean",2.7)]))
    if bool(settings.get("regime_block_sampling",False)) or bool(settings.get("bics_dispersion_regime_only",False)):
        bics_generated=_block_bootstrap_series(bics_hist,periods,rng)
        disp_generated=_block_bootstrap_series(disp_hist,periods,rng)
    else:
        bics_generated=rng.choice(bics_hist,size=periods,replace=True)
        disp_generated=rng.choice(disp_hist,size=periods,replace=True)

    consumption_shares=[]; low_entries=[]; low_exits=[]
    sales_gaps=[]; price_gaps=[]; inv_changes=[]
    sales_realized=[]; sales_expected=[]; price_realized=[]; price_expected=[]
    uv_ratios=[]; hazards=[]; unemployment_rates=[]; employment_levels=[]
    output_levels=[]; gross_output_levels=[]; tfp_growth=[]; capital_levels=[]; buffer_years=[]
    category_share_errors=[]
    last_low=np.zeros(len(groups),dtype=bool)
    low_state=np.zeros(len(groups),dtype=bool)
    # Historical cycles realize low-income status at the empirical household-type
    # level. C09 can realize the same frozen Markov law over the already-declared
    # synthetic worker population while retaining the ten empirical groups as types.
    low_counts=np.zeros(len(groups),dtype=int)

    for t in range(periods):
        # T03: one purchase/request phase per representative household group and month.
        purchase_phases.extend(
            phase_rng.choice(phase_grid,size=len(groups),replace=True,p=phase_probs).tolist()
        )

        # Matching block.  Household types remain ten empirical representatives,
        # while employment evolves on a smooth synthetic worker mass so transition
        # moments are not artifacts of integer moves among ten agents.
        unemployed_mass=(1.0-employment_rate)*group_mass
        U=max(float(np.sum(unemployed_mass)),1e-9)
        labor_tightness=max(
            1.0+shock_state["labor_availability"][t]/100.0,
            float(settings["labor_tightness_floor"]),
        )
        V=max((U/max(float(direct["labor_uv_anchor"]),1e-9))*labor_tightness,1e-9)
        mu_match=float(direct["mu_match"])
        alpha_match=float(direct["alpha_match"])
        flow=matching_flow(U,V,mu_match,alpha_match)
        if bool(settings.get("labor_stationary_separation",False)):
            anchor=float(direct["labor_monthly_hazard_anchor"])
            hazard=min(max(anchor*(labor_tightness**max(1.0-alpha_match,0.0)),0.0),1.0)
            e0=float(settings["initial_employment_rate"])
            stationary_sep=anchor*max(1.0-e0,0.0)/max(e0,1e-9)
            sep_prob=min(
                max(stationary_sep/max(labor_tightness,1e-9),0.0),
                float(settings["labor_separation_cap_monthly"]),
            )
        else:
            hazard=min(max(flow/U,0.0),1.0)
            sep_prob=min(
                max(
                    float(settings["labor_separation_base_monthly"])
                    -float(settings["labor_separation_shock_sensitivity"])*shock_state["labor_availability"][t],
                    0.0,
                ),
                float(settings["labor_separation_cap_monthly"]),
            )
        if bool(settings.get("stochastic_worker_flows",False)):
            hires=rng.binomial(np.maximum(workers_per_group-employed_counts,0),hazard)
            separations=rng.binomial(np.maximum(employed_counts,0),sep_prob)
            employed_counts=np.clip(employed_counts+hires-separations,0,workers_per_group)
            employment_rate=employed_counts.astype(float)/float(workers_per_group)
        else:
            employment_rate=employment_rate+(1.0-employment_rate)*hazard
            employment_rate=np.clip(employment_rate*(1.0-sep_prob),0.0,1.0)
        if n4_on and t>0 and employment4>0:
            # One-month-lagged labor-market feedback, explicitly experimental.
            cut4=float(np.clip(employment4*exposure4,0.0,0.95))
            employment_rate=np.clip(employment_rate*(1.0-cut4),0.0,1.0)
            if bool(settings.get("stochastic_worker_flows",False)):
                employed_counts=np.minimum(employed_counts,
                    np.rint(employment_rate*workers_per_group).astype(int))
        uv_ratios.append(U/V)
        hazards.append(hazard)
        unemployment_rates.append(float(np.mean(1.0-employment_rate))*100.0)
        employment_levels.append(float(np.sum(employment_rate)*group_mass))

        # Household income and spending.
        inc_shock=shock_state["demand"][t]/100.0
        current_income=np.maximum(
            (
                float(settings["employed_income_weight"])*employment_rate
                +float(settings["nonemployment_income_floor_weight"])
            )
            *(1.0+inc_shock)*capacity,
            0.0,
        )
        if bool(settings.get("household_low_income_markov",False)):
            annual_entry=float(direct["low_income_entry_anchor"])
            annual_exit=min(max(float(parameters["lambda_sigma"]),0.0),1.0)
            if bool(settings.get("household_markov_micro_population",False)):
                if t%12==0:
                    prev_counts=low_counts.copy()
                    nonlow_counts=np.maximum(workers_per_group-prev_counts,0)
                    enter_counts=rng.binomial(nonlow_counts,annual_entry)
                    leave_counts=rng.binomial(prev_counts,annual_exit)
                    low_counts=np.clip(prev_counts+enter_counts-leave_counts,0,workers_per_group)
                    n_nonlow=max(int(np.sum(nonlow_counts)),1)
                    n_low=max(int(np.sum(prev_counts)),1)
                    low_entries.append(float(np.sum(enter_counts))/float(n_nonlow))
                    low_exits.append(float(np.sum(leave_counts))/float(n_low))
                low_share=low_counts.astype(float)/float(workers_per_group)
                low_multiplier=float(settings["low_income_shock_multiplier"])
                current_income=current_income*((1.0-low_share)+low_share*low_multiplier)
            else:
                if t%12==0:
                    prev_state=low_state.copy()
                    enter=(~prev_state)&(rng.random(len(groups))<annual_entry)
                    leave=prev_state&(rng.random(len(groups))<annual_exit)
                    low_state=(prev_state|enter)&(~leave)
                    n_nonlow=max(int(np.sum(~prev_state)),1)
                    n_low=max(int(np.sum(prev_state)),1)
                    low_entries.append(float(np.sum(enter))/float(n_nonlow))
                    low_exits.append(float(np.sum(leave))/float(n_low))
                current_income=np.where(
                    low_state,
                    current_income*float(settings["low_income_shock_multiplier"]),
                    current_income,
                )
        prev_perm=permanent.copy()
        for i in range(len(groups)):
            permanent[i]=update_permanent_income(current_income[i],max(prev_perm[i],0.0),parameters["lambda_Y"])
            uncertainty[i]=update_income_uncertainty(current_income[i],max(prev_perm[i],0.0),max(uncertainty[i],0.0),parameters["lambda_sigma"])
        if not bool(settings.get("household_low_income_markov",False)):
            threshold=float(settings["low_income_threshold_median_share"])*float(np.median(current_income))
            low=current_income<threshold
            low_entries.append(float(np.mean((~last_low)&low)))
            low_exits.append(float(np.mean(last_low&(~low))))
            last_low=low

        wealth_before_spending=wealth.copy()
        spending=np.zeros(len(groups))
        for i in range(len(groups)):
            target=target_buffer_wealth(permanent[i],parameters["phi"]/12.0)
            spending[i]=planned_expenditure(
                permanent[i],wealth[i],target,uncertainty[i],current_income[i],
                parameters["alpha_C"],parameters["kappa_M"],parameters["gamma_Y"])
        wealth=np.maximum(wealth+current_income-spending,0.0)
        total_income=max(float(current_income.sum()),1e-9)
        total_spending=float(spending.sum())
        nonhousehold_final=max(float(direct["nonhousehold_to_consumption_ratio"])*total_income,0.0)
        gdp_proxy=max(total_spending+nonhousehold_final,1e-9)
        consumption_shares.append(total_spending/gdp_proxy)

        # Positive household saving finances normalized productive capital.
        gross_saving=max(total_income-total_spending,0.0)
        if bool(settings.get("capital_financing_share_blend",False)):
            replacement=depreciation*capital_stock
            eta_k=float(np.clip(direct["eta_K_common_core"],0.0,1.0))
            # C14: interpret the calibrated capital share once as a financing
            # composition weight rather than using it both to scale each flow
            # and again to blend them. This keeps the mechanism descriptive and
            # preserves variation coming from the two decentralized funding
            # sources while leaving replacement accounting unchanged.
            net_flow=(1.0-eta_k)*max(gross_saving,0.0)+eta_k*max(nonhousehold_final,0.0)
            gross_investment=replacement+net_flow
        elif bool(settings.get("capital_calibration_weighted_blend",False)):
            replacement=depreciation*capital_stock
            eta_k=float(np.clip(direct["eta_K_common_core"],0.0,1.0))
            saving_flow=max(gross_saving*eta_k,0.0)
            nonhousehold_flow=max(nonhousehold_final*eta_k,0.0)
            net_flow=(1.0-eta_k)*saving_flow+eta_k*nonhousehold_flow
            gross_investment=replacement+net_flow
        elif bool(settings.get("capital_geometric_blend_investment",False)):
            replacement=depreciation*capital_stock
            eta_k=float(direct["eta_K_common_core"])
            saving_flow=max(gross_saving*eta_k,0.0)
            nonhousehold_flow=max(nonhousehold_final*eta_k,0.0)
            net_flow=math.sqrt(max(saving_flow,1e-12)*max(nonhousehold_flow,1e-12))
            gross_investment=replacement+net_flow
        elif bool(settings.get("capital_replacement_plus_nonhousehold_investment",False)):
            replacement=depreciation*capital_stock
            gross_investment=replacement+max(nonhousehold_final*float(direct["eta_K_common_core"]),0.0)
        elif bool(settings.get("capital_replacement_plus_net_saving",False)):
            replacement=depreciation*capital_stock
            gross_investment=replacement+max(gross_saving*float(direct["eta_K_common_core"]),0.0)
        elif bool(settings.get("nonhousehold_investment_uses_capital_share",False)):
            gross_investment=max(nonhousehold_final*float(direct["eta_K_common_core"]),0.0)
        else:
            gross_investment=gross_saving
        capital_stock=max((1.0-depreciation)*capital_stock+gross_investment,1e-9)
        capital_levels.append(capital_stock)

        overspend=np.maximum(spending-current_income,0.0)
        valid=overspend>1e-9
        if np.any(valid):
            episode_years=(wealth_before_spending[valid]/overspend[valid])/12.0
            if bool(settings.get("pooled_buffer_measurement",False)):
                buffer_years.extend([float(x) for x in episode_years if np.isfinite(x)])
            else:
                buffer_years.append(float(np.median(episode_years)))

        # Firm expectation/inventory block.
        aggregate_demand=max(gdp_proxy,1e-9)
        raw_sector_request=np.full(n,aggregate_demand/n)
        demand_flow_persistence=float(np.clip(settings.get("demand_flow_persistence",0.0),0.0,0.95))
        sector_request=(
            demand_flow_persistence*previous_requests
            +(1.0-demand_flow_persistence)*raw_sector_request
        )
        expected_signal_persistence=float(np.clip(settings.get("expected_demand_signal_persistence",0.0),0.0,0.95))
        expectation_input=(
            expected_signal_persistence*expected_sector
            +(1.0-expected_signal_persistence)*previous_requests
        )
        expected=np.empty(n)
        for j in range(n):
            expected[j]=update_expected_demand(expectation_input[j],expected_sector[j],parameters["lambda_D"])
        realized_growth=(sector_request-previous_requests)/np.maximum(previous_requests,1e-9)
        expected_growth=(expected-expected_sector)/np.maximum(expected_sector,1e-9)
        sales_realized.append(float(np.mean(realized_growth)*100.0))
        sales_expected.append(float(np.mean(expected_growth)*100.0))
        sales_gaps.append(float(np.mean((expected_growth-realized_growth)*100.0)))
        expected_sector=expected
        previous_requests=sector_request.copy()

        finished_coverage=float(settings["finished_inventory_coverage_months"])
        desired_inv=np.asarray([desired_finished_inventory(x,finished_coverage) for x in expected])
        inventory_adjustment_cap_ratio=settings.get("inventory_adjustment_cap_ratio")
        if bool(settings.get("inventory_decentralized_partial_adjustment",False)):
            adjustment_speed=1.0/(1.0+max(finished_coverage,0.0))
            raw_correction=parameters["lambda_I"]*(desired_inv-inventory)
            raw_desired=np.maximum(expected+adjustment_speed*raw_correction,0.0)
        elif inventory_adjustment_cap_ratio is None:
            raw_desired=np.asarray([desired_production(expected[j],desired_inv[j],inventory[j],parameters["lambda_I"]) for j in range(n)])
        else:
            cap_ratio=max(float(inventory_adjustment_cap_ratio),0.0)
            raw_correction=parameters["lambda_I"]*(desired_inv-inventory)
            correction_cap=cap_ratio*np.maximum(expected,1e-9)
            effective_correction=np.clip(raw_correction,-correction_cap,correction_cap)
            raw_desired=np.maximum(expected+effective_correction,0.0)
        inventory_plan_persistence=float(np.clip(settings.get("inventory_plan_persistence",0.0),0.0,0.95))
        desired=inventory_plan_persistence*previous_desired_production+(1.0-inventory_plan_persistence)*raw_desired
        production_plan_change_cap_ratio=settings.get("production_plan_change_cap_ratio")
        if production_plan_change_cap_ratio is not None and t>0:
            plan_cap=max(float(production_plan_change_cap_ratio),0.0)*np.maximum(expected,1e-9)
            desired=np.clip(
                desired,
                np.maximum(previous_desired_production-plan_cap,0.0),
                previous_desired_production+plan_cap,
            )
        previous_desired_production=desired.copy()
        if n4_on and n6_on and n6_g4_on:
            # Keep final demand and gross output distinct, with a forward
            # procurement signal and normalized sector mix.
            g=float(n6_spec.get("gross_weight",1.))
            desired=(1-g)*desired+g*np.linalg.solve(np.eye(n)-A,np.maximum(desired,0.))
            floor=float(n6_spec.get("planning_floor",0.))
            # Floor is a planned target only: no goods or funds are created.
            desired=np.maximum(desired,floor*n6_bridge.reference_output)
        input_burden=A.sum(axis=0)*float(settings["intermediate_input_coverage_multiplier"])
        prod_supply=(shock_state["production_supply"][t]+shock_state["services_supply"][t])/200.0
        capital_factor=max(
            (capital_stock/max(initial_capital_stock,1e-9))**float(direct["eta_K_common_core"]),
            float(settings["production_capital_factor_floor"]),
        )
        prod_factor=max(
            (1.0+prod_supply+prod_state[t]/100.0)*capital_factor,
            float(settings["production_factor_floor"]),
        )
        raw_sector_capacity=np.maximum(
            prod_factor/(1.0+input_burden),
            float(settings["sector_capacity_floor"]),
        )
        if n4_on and n6_on and n6_g4_on:
            c=float(n6_spec.get("capacity_alignment",0.))
            raw_sector_capacity*=((1-c)+c*n6_bridge.reference_output)*float(n6_spec.get("capacity_multiplier",1.))
        if n4_on:
            # Fixed supplier-specific disruption and lagged endogenous input availability.
            start4=warmup+int(n4.get("shock_offset",12))
            if n6_on and n6_integration_mode=="active":
                # Actual buyer-specific share of the frozen A input basket
                # funded and received in the preceding simulated month.
                # Never use P to overwrite physical technology or old Test3
                # household, price, wage, expectation or inventory equations.
                access4=np.clip(n6_bridge.buyer_coverage(),0.0,1.0)
            else:
                sector_delivery=np.clip(prev4,0.0,1.0).copy()
                if start4<=t<start4+duration4:
                    sector_delivery[source4]*=(1.0-intensity4)
                access4=np.clip(W4.T@sector_delivery,0.0,1.0)
            shortage4=1.0-access4
            burden4=np.clip(input_burden/(1.0+input_burden),0.0,1.0)
            impairment4=np.clip(beta4*burden4*shortage4,0.0,0.95)
            raw_sector_capacity*=1.0-impairment4
            exposure4=float(np.mean(impairment4))
            n4_input_shortfalls.append(float(np.mean(shortage4)))
        capacity_persistence=float(np.clip(settings.get("capacity_persistence",0.0),0.0,0.95))
        sector_capacity=(
            capacity_persistence*previous_sector_capacity
            +(1.0-capacity_persistence)*raw_sector_capacity
        )
        previous_sector_capacity=sector_capacity.copy()
        unconstrained_capacity=sector_capacity.copy()
        if n4_on and n6_on and n6_integration_mode=="active":
            # Actual physical input feasibility is a HARD production bound.
            # N6 preserves the original 104x104 technological matrix A.
            # Never substitute P routes for required material inputs. The
            # buyer-specific inventories were funded and delivered in prior
            # months, so production cannot use unsupplied materials.
            sector_capacity=np.minimum(
                sector_capacity,n6_bridge.input_feasible_production_cap())
        production=np.minimum(desired,sector_capacity)
        if n4_on and n6_on and n6_g4_on:
            # Cost floor before actual settlement, using source income per
            # planned unit; keep original price transition for the control.
            mode=n6_spec.get("price_mode","legacy")
            ceiling=float(n6_spec.get("price_cap",2.5))
            unit_income=total_income/max(float((production if mode=="legacy" else desired).sum()),1e-9)
            floor=np.linalg.solve(np.eye(n)-A.T,np.full(n,unit_income+.035))
            if mode=="legacy":prices=np.maximum(prices,np.minimum(floor,ceiling))
            elif mode=="bounded":prices=np.clip(floor,.5,ceiling)
            elif mode=="partial":prices=np.clip(.45*prices+.55*floor,.5,ceiling)
            elif mode=="unit_cost":prices=np.clip(np.linalg.solve(np.eye(n)-A.T,np.full(n,.22+.035)),.5,ceiling)
            else:raise ValueError("Unknown price mode")
            # Keep the actual physical capacity/shock bound. The target
            # is constrained by held inputs and funded payroll as before.
            before_payroll=production.copy()
            production=n6_bridge.prepare_source(production,desired,prices,total_income)
            diagnostic_before={"planned_output":float(desired.sum()),"capacity_before_input":float(unconstrained_capacity.sum()),"physical_cap_output":float(np.minimum(desired,n6_bridge.input_feasible_production_cap()).sum()),"input_limited_sectors":int(np.sum(n6_bridge.input_feasible_production_cap()<np.minimum(desired,unconstrained_capacity)-1e-9)),"firm_cash_before":float(n6_bridge._cash.sum()),"input_stock_before":float(n6_bridge._inputs.sum()),"source_income":float(total_income),"source_spending":float(total_spending),"price_min":float(prices.min()),"price_max":float(prices.max())}
        previous_inventory=inventory.copy()
        sold=np.minimum(inventory+production,sector_request)
        if n4_on and n6_on and n6_g4_on:
            disruption=np.zeros(n)
            if start4<=t<start4+duration4:disruption[source4]=intensity4
            # Separate household and nonhousehold final requests. Nominal
            # demand is converted to units at the actual transaction price.
            household_request=np.full(n,total_spending/n)/prices
            sold,intermediate_sold,receipt=n6_bridge.settle_month(
                production,inventory,household_request,prices,desired,total_income,total_spending,disruption)
            receipt.update(diagnostic_before)
            receipt["payroll_output_gap"]=float(np.maximum(before_payroll-production,0.).sum())
            receipt["net_output"]=float(production.sum()-(A@production).sum())
            receipt["real_requested_units"]=float(household_request.sum())
            receipt["source_nonhousehold_nominal_claim"]=float(nonhousehold_final)
            receipt["sector_output"]=production.tolist()
            receipt["sector_cash"]=n6_bridge._cash.tolist()
            receipt["sector_input_coverage"]=n6_bridge.buyer_coverage().tolist()
            receipt["sector_debt"]=n6_bridge._loans.tolist()
            n6_g2_receipts.append(receipt)
            if "g4_trace" in n6_spec:n6_spec["g4_trace"].append(receipt)
            inventory=np.maximum(inventory-intermediate_sold,0.0)
            # Deduct intermediate deliveries from current production first;
            # the final inventory update below accounts for both outflows.
            inventory=previous_inventory-intermediate_sold
            if n6_spec.get("funded_wealth_feedback",False):
                # Correct this month\x27s household wealth to actual paid flows.
                paid_income=receipt["wages_paid"];paid_spend=receipt["actual_funded_sales"]
                actual_income=current_income*(paid_income/max(total_income,1e-9))
                actual_spend=spending*(paid_spend/max(total_spending,1e-9))
                wealth=np.maximum(wealth_before_spending+actual_income-actual_spend,0.)
                # Reconcile the previously updated aggregate capital flow to
                # actual household savings; no fictitious nonhousehold funding.
                if n6_spec.get("funded_investment",False):
                    actual_saving=max(paid_income-paid_spend,0.)
                    capital_stock=max(capital_stock-gross_investment+replacement+actual_saving*(1-eta_k),1e-9)
                    capital_levels[-1]=capital_stock
        elif n4_on and n6_on and n6_g2_on:
            # Source-real monthly observed economic income, final goods sold
            # and household demand, not stand-alone synthetic constants.
            # This books an *experimental* subledger and reports uncovered
            # original source income separately rather than inventing wages.
            n6_g2_receipts.append(n6_bridge.settle_source_income_sales(
                production,sold,prices,total_income,total_spending))
        next_inventory=inventory+production-sold
        if n4_on and n6_on and n6_g4_on:
            assert float(next_inventory.min())>=-1e-8,("finished goods conservation",t,float(next_inventory.min()))
            receipt["finished_goods_residual"]=float(np.max(np.abs(next_inventory-(previous_inventory+production-sold-intermediate_sold))))
        inventory=np.maximum(next_inventory,0.0)
        inv_changes.append(float(np.sum(inventory-previous_inventory)))
        gross_output_levels.append(float(np.sum(production)))
        output_levels.append(float(gdp_proxy))
        if n4_on:
            prev4=np.divide(production,np.maximum(desired,1e-9))
            prev4=np.clip(prev4,0.0,1.0)
            fill4=float(np.clip(np.sum(sold)/max(np.sum(sector_request),1e-9),0.0,1.0))
            n4_production.append(float(np.sum(production)))
            n4_delivered.append(float(total_spending*fill4))
            n4_employment.append(float(np.sum(employment_rate)*group_mass))
            if n6_on and n6_g4_on:
                n6_receipts.append(receipt)
                n4_delivered[-1]=receipt["actual_funded_sales"]
            elif n6_on:
                n6_disruption=np.zeros(n)
                if start4<=t<start4+duration4:
                    n6_disruption[source4]=intensity4
                n6_receipts.append(n6_bridge.step(
                    production,prices,desired,seller_disruption=n6_disruption,
                    strict_physical_feasibility=(n6_integration_mode=="active")))
        tfp_growth.append(float(prod_state[t]))

        # Price/accounting signal block.
        old_prices=prices.copy()
        deliverable=inventory+production
        pressure=(sector_request-deliverable)/(sector_request+deliverable+1e-9)
        cost=shock_state["input_cost"][t]/100.0
        for j in range(n):
            p=float(np.clip(pressure[j]+cost,-0.999,0.999))
            prices[j]=update_accounting_signal(prices[j],parameters["lambda_p"],p)
        realized_pg=(prices-old_prices)/np.maximum(old_prices,1e-9)
        if bool(settings.get("price_expectation_observes_current_signal",False)):
            price_expectation_weight=(
                parameters["lambda_p"]
                if bool(settings.get("price_expectation_uses_price_parameter",False))
                else parameters["lambda_D"]
            )
            price_expectation_weight=float(np.clip(price_expectation_weight,0.0,1.0))
            expected_price_growth=(
                price_expectation_weight*realized_pg
                +(1.0-price_expectation_weight)*expected_price_growth
            )
        else:
            expected_price_growth=(
                parameters["lambda_D"]*np.full(n,cost)
                +(1.0-parameters["lambda_D"])*expected_price_growth
            )
        expected_pg=expected_price_growth.copy()
        price_realized.append(float(np.mean(realized_pg)*100.0))
        price_expected.append(float(np.mean(expected_pg)*100.0))
        price_gaps.append(float(np.mean((expected_pg-realized_pg)*100.0)))

        # CES auxiliary profile fit (calibration-only profile).
        pscale=max(float(np.std(prices)),1e-8)
        cat_prices=np.exp(np.linspace(-pscale,pscale,10))
        errs=[]
        for g in groups:
            betas=np.asarray(list(taste[g].values()),dtype=float)
            q=(betas**parameters["varsigma"])*(cat_prices**(1.0-parameters["varsigma"]))
            shares=q/q.sum()
            errs.append(float(np.mean((shares-betas)**2)))
        category_share_errors.append(float(np.mean(errs)))

    sl=slice(min(warmup,periods-1),periods)
    moments={}
    moments["PAT007_CONSUMPTION_SHARE_WDI_MEAN"]=float(np.mean(np.asarray(consumption_shares)[sl]))
    moments["PAT007_CONSUMPTION_SHARE_PWT_MEAN"]=moments["PAT007_CONSUMPTION_SHARE_WDI_MEAN"]
    y=np.asarray(output_levels,dtype=float)
    if bool(settings.get("annual_gdp_flow_aggregation",False)) and len(y[min(warmup,periods-1):])>=24:
        yt=y[min(warmup,periods-1):]
        nyr=len(yt)//12
        annual_levels=yt[:nyr*12].reshape(nyr,12).sum(axis=1)
        annual_growth=100.0*np.diff(np.log(np.maximum(annual_levels,1e-9)))
        moments["PAT007_REAL_GDP_GROWTH_SD"]=float(np.std(annual_growth,ddof=1)) if len(annual_growth)>1 else 0.0
    elif len(y)>=13:
        annual_growth=100.0*np.diff(np.log(np.maximum(y[::12],1e-9)))
        moments["PAT007_REAL_GDP_GROWTH_SD"]=float(np.std(annual_growth,ddof=1)) if len(annual_growth)>1 else 0.0
    else:
        mg=100.0*np.diff(np.log(np.maximum(y,1e-9)))
        moments["PAT007_REAL_GDP_GROWTH_SD"]=float(np.std(mg,ddof=1)) if len(mg)>1 else 0.0
    moments["PAT007_UNEMPLOYMENT_RATE_MEAN"]=float(np.mean(np.asarray(unemployment_rates)[sl]))
    if bool(settings.get("effective_annual_hours",False)):
        moments["PAT007_ANNUAL_HOURS_MEAN"]=float(weekly_hours*52.0*np.mean(np.asarray(employment_levels)[sl])/worker_population)
    else:
        moments["PAT007_ANNUAL_HOURS_MEAN"]=float(weekly_hours*52.0)
    moments["PAT007_PWT_TFP_LOG_GROWTH_SD"]=float(np.std(np.asarray(tfp_growth)[sl],ddof=1))
    e=np.asarray(employment_levels,dtype=float)
    estart=min(warmup,len(e)-1)
    ea=e[estart::12]
    eg=100.0*np.diff(np.log(np.maximum(ea,1e-9)))
    moments["PAT007_PWT_EMPLOYMENT_LOG_GROWTH_SD"]=float(np.std(eg,ddof=1)) if len(eg)>1 else 0.0
    k=np.asarray(capital_levels,dtype=float)
    kstart=min(warmup,len(k)-1)
    ka=k[kstart::12]
    if len(ka)>1:
        kg=100.0*np.diff(np.log(np.maximum(ka,1e-9)))
        moments["PAT007_NET_CAPITAL_LOG_GROWTH_MEAN"]=float(np.mean(kg))
        moments["PAT007_NET_CAPITAL_LOG_GROWTH_SD"]=float(np.std(kg,ddof=1)) if len(kg)>1 else 0.0
    else:
        moments["PAT007_NET_CAPITAL_LOG_GROWTH_MEAN"]=0.0
        moments["PAT007_NET_CAPITAL_LOG_GROWTH_SD"]=0.0

    moments.update(_network_validation_moments(A,settings))
    if n4_on and n6_on:
        # Separate new N6 experimental subledger diagnostics. They are NOT
        # 8-anchor legacy calibration moments or consolidated household money.
        n6_m=n6_receipts[min(warmup,periods-1):]
        moments.update({
            "N6_INTEGRATION_OBSERVE_ONLY":float(n6_integration_mode=="observe_only"),
            "N6_SETTLED_INPUT_UNITS_MEAN":float(np.mean(
                [d["settled_units"] for d in n6_m])),
            "N6_INPUT_SHORTFALL_MEAN":float(np.mean(
                [d["unmet_current_input_units"] for d in n6_m])),
            "N6_BUYER_INPUT_COVERAGE_MEAN":float(np.mean(
                [d["mean_buyer_coverage"] for d in n6_m])),
            "N6_PAYMENT_CAPACITY_SHORTFALL_MEAN":float(np.mean(
                [d["capacity_shortfall_units"] for d in n6_m])),
            "N6_CASH_DOUBLE_ENTRY_MAX_RESIDUAL":float(max(
                d["cash_residual"] for d in n6_receipts)),
            "N6_MATERIAL_DOUBLE_ENTRY_MAX_RESIDUAL":float(max(
                d["material_residual"] for d in n6_receipts)),
        })
        if n6_g4_on:
            moments.update({
                "N6_G4_ACTIVE":1.,
                "N6_G4_MAX_OVERDUE":float(max(d["overdue"] for d in n6_receipts)),
                "N6_G4_MIN_MARGIN":float(min(d["min_margin"] for d in n6_m)),
                "N6_G4_MIN_CAPITAL_RATIO":float(min(d["bank_capital_ratio"] for d in n6_receipts)),
                "N6_G4_MAX_DEBT":float(max(d["debt"] for d in n6_receipts)),
                "N6_G4_FINAL_DEBT":float(n6_receipts[-1]["debt"]),
                "N6_G4_PAYMENT_HHI":float(np.mean([d["payment_hhi"] for d in n6_m])),
                "N6_G4_REAL_CONSUMPTION":float(np.mean([d["consumption"] for d in n6_m])),
                "N6_G5B_NET_OUTPUT":float(np.mean([d["net_output"] for d in n6_m])),
                "N6_G5C_WORST_MONTH_OUTPUT":float(min(d["production"] for d in n6_m)),
                "N6_G5C_MEAN_REAL_REQUEST":float(np.mean([d["real_requested_units"] for d in n6_m])),
                "N6_G5B_CREDIT_PAUSE_MONTHS":float(sum(d["credit_pause_active"] for d in n6_receipts)),
                "N6_G5B_SOURCE_INCOME_MEAN":float(np.mean([d["source_income_claim"] for d in n6_m])),
                "N6_G5B_MAX_VINTAGE_RESIDUAL":float(max(d["vintage_residual"] for d in n6_receipts)),
                "N6_G5B_MAX_FINISHED_GOODS_RESIDUAL":float(max(d["finished_goods_residual"] for d in n6_receipts)),
                "N6_G4_OPENING_REPAID":float(sum(d["opening_repaid"] for d in n6_receipts)),
                "N6_G4_CREDIT_REPAID":float(sum(d["credit_repaid"] for d in n6_receipts)),
            })
        if n6_g2_on:
            g2_m=n6_g2_receipts[min(warmup,periods-1):]
            moments.update({
                "N6_G2_SOURCE_LINKED_ACTIVE":1.,
                "N6_G2_WAGES_PAID_MEAN":float(np.mean([d["wages_paid"] for d in g2_m])),
                "N6_G2_UNPAID_SOURCE_INCOME_MEAN":float(np.mean(
                    [d["unpaid_source_income"] for d in g2_m])),
                "N6_G2_FUNDED_FINAL_SALES_MEAN":float(np.mean(
                    [d["actual_funded_sales"] for d in g2_m])),
                "N6_G2_SOURCE_PLANNED_SPENDING_MEAN":float(np.mean(
                    [d["source_planned_household_spending"] for d in g2_m])),
                "N6_G2_UNFULFILLED_HOUSEHOLD_SPENDING_MEAN":float(np.mean(
                    [d["unfulfilled_household_spending"] for d in g2_m])),
                "N6_G2_ECONOMY_CASH_MAX_RESIDUAL":float(max(
                    d["economy_money_residual"] for d in n6_g2_receipts)),
                "N6_G2_REAL_INTERMEDIARY_TRANSACTIONS":float(sum(
                    d.get("real_two_hop_intermediary_transactions",0) for d in n6_receipts)),
            })
    if n4_on:
        sl4=slice(min(warmup,periods-1),periods)
        moments.update({
            "N4_PRODUCTION_MEAN":float(np.mean(np.asarray(n4_production)[sl4])),
            "N4_CONSUMPTION_DELIVERED_MEAN":float(np.mean(np.asarray(n4_delivered)[sl4])),
            "N4_EMPLOYMENT_MEAN":float(np.mean(np.asarray(n4_employment)[sl4])),
            "N4_INPUT_SHORTFALL_MEAN":float(np.mean(np.asarray(n4_input_shortfalls)[sl4])),
            "N4_SUPPLIER_PAIR_DENSITY":float(np.mean(P4>0)),
            "N4_SUPPLIER_PAYMENT_HHI":float(np.sum((P4/max(float(P4.sum()),1e-12))**2)),
        })

    prefix={"demand":"DEMAND","input_cost":"INPUT_COST","production_supply":"PRODUCTION_SUPPLY","services_supply":"SERVICES_SUPPLY","labor_availability":"LABOR_AVAILABILITY"}
    for c,p in prefix.items():
        _tail_moments(p,np.asarray(innovations[c])[sl],moments)
    prod_idx=np.arange(periods)
    prod_tail=np.asarray(prod_innov)[(prod_idx>=min(warmup,periods-1)) & (prod_idx%max(int(settings.get("productivity_update_months",3)),1)==0)]
    _tail_moments("PRODUCTIVITY",prod_tail,moments)
    corr_pairs=[
        ("demand","input_cost"),("demand","production_supply"),("demand","services_supply"),("demand","labor_availability"),
        ("input_cost","production_supply"),("input_cost","services_supply"),("input_cost","labor_availability"),
        ("production_supply","services_supply"),("production_supply","labor_availability"),("services_supply","labor_availability"),
    ]
    for a,b in corr_pairs:
        moments[f"PAT009_CORR_{prefix[a]}__{prefix[b]}"]=_corr(np.asarray(innovations[a])[sl],np.asarray(innovations[b])[sl])
    bg=np.asarray(bics_generated)[sl]
    dg=np.asarray(disp_generated)[sl]
    moments["PAT009_BICS_SHORTAGE_STANDARD_DEVIATION"]=float(np.std(bg,ddof=1))
    moments["PAT009_BICS_SHORTAGE_Q90"]=float(np.quantile(bg,0.90))
    moments["PAT009_SECTOR_DISPERSION_Q90"]=float(np.quantile(dg,0.90))

    if bool(settings.get("household_low_income_markov",False)):
        moments["P2_HH_LOW_INCOME_ENTRY_MEAN"]=float(np.mean(low_entries)) if low_entries else 0.0
        moments["P2_HH_LOW_INCOME_EXIT_MEAN"]=float(np.mean(low_exits)) if low_exits else 0.0
    else:
        moments["P2_HH_LOW_INCOME_ENTRY_MEAN"]=float(np.mean(np.asarray(low_entries)[sl]))
        moments["P2_HH_LOW_INCOME_EXIT_MEAN"]=float(np.mean(np.asarray(low_exits)[sl]))
    moments["P2_HH_BUFFER_YEARS_CONTEXT"]=float(np.median(buffer_years)) if buffer_years else 0.0

    moments["P2_FIRM_SALES_EXPECTATION_GAP_MEAN"]=float(np.mean(np.asarray(sales_gaps)[sl]))
    moments["P2_FIRM_PRICE_EXPECTATION_GAP_MEAN"]=float(np.mean(np.asarray(price_gaps)[sl]))
    inv=np.asarray(inv_changes)[sl]
    moments["P2_FIRM_INVENTORY_CHANGE_LAG1"]=_lag1(inv)
    sr=np.asarray(sales_realized)[sl]; se=np.asarray(sales_expected)[sl]
    pr=np.asarray(price_realized)[sl]; pe=np.asarray(price_expected)[sl]
    moments["P2_FIRM_SALES_REALIZED_EXPECTED_CORR"]=_corr(sr,se)
    moments["P2_FIRM_PRICE_REALIZED_EXPECTED_CORR"]=_corr(pr,pe)
    gross=np.asarray(gross_output_levels,dtype=float)[sl]
    if bool(settings.get("annual_inventory_flow_measurement",False)) and len(inv)>=12:
        nyr=len(inv)//12
        inv_trim=inv[:nyr*12].reshape(nyr,12).sum(axis=1)
        gross_trim=gross[:nyr*12].reshape(nyr,12).sum(axis=1)
        annual_ratio=inv_trim/np.maximum(gross_trim,1e-9)
        annual_macro_scale=max(macro.get("PWT_OUTPUT_2023",1.0),1.0)
        moments["P2_FIRM_INVENTORY_CHANGE_SD"]=float(np.std(annual_ratio*annual_macro_scale,ddof=1)) if len(annual_ratio)>1 else 0.0
    else:
        inv_ratio=inv/np.maximum(gross,1e-9)
        monthly_macro_scale=max(macro.get("PWT_OUTPUT_2023",1.0)/12.0,1.0)
        moments["P2_FIRM_INVENTORY_CHANGE_SD"]=float(np.std(inv_ratio*monthly_macro_scale,ddof=1))

    moments["P2_LABOR_UNEMPLOYED_PER_VACANCY_RECENT_MEAN"]=float(np.mean(np.asarray(uv_ratios)[sl]))
    monthly_hazard=float(np.mean(np.asarray(hazards)[sl]))
    moments["P2_LABOR_U_TO_E_HAZARD_RECENT_MEAN"]=float(1.0-(1.0-monthly_hazard)**3)

    # Implementation-fidelity checks evaluate the frozen event-time law itself,
    # not finite Monte Carlo realization noise. Event scheduling above still samples
    # from this law; these moments are deterministic properties of the implemented law.
    phase=np.asarray(phase_grid,dtype=float)
    probs=np.asarray(phase_probs,dtype=float)
    probs=probs/probs.sum()
    clock_hours=(4.0+24.0*phase)%24.0
    cdf=np.cumsum(probs)
    def wq(q: float) -> float:
        return float(phase[min(int(np.searchsorted(cdf,q,side="left")),len(phase)-1)])
    moments["PAT014_PURCHASE_PHASE_MEAN"]=float(np.sum(phase*probs))
    moments["PAT014_PURCHASE_PHASE_MEDIAN"]=wq(0.50)
    moments["PAT014_PURCHASE_PHASE_Q10"]=wq(0.10)
    moments["PAT014_PURCHASE_PHASE_Q90"]=wq(0.90)
    moments["PAT014_PURCHASE_PHASE_SHARE_MORNING_06_12"]=float(probs[(clock_hours>=6.0)&(clock_hours<12.0)].sum())
    moments["PAT014_PURCHASE_PHASE_SHARE_AFTERNOON_12_18"]=float(probs[(clock_hours>=12.0)&(clock_hours<18.0)].sum())
    moments["PAT014_PURCHASE_PHASE_SHARE_EVENING_18_24"]=float(probs[(clock_hours>=18.0)&(clock_hours<24.0)].sum())
    moments["PAT014_PURCHASE_PHASE_SHARE_NIGHT_00_06"]=float(probs[(clock_hours>=0.0)&(clock_hours<6.0)].sum())
    moments["PAT014_LABOR_MATCHING_MONTHLY_U_TO_E_HAZARD"]=monthly_hazard

    moments["AUX_CES_SHARE_MSE"]=float(np.mean(np.asarray(category_share_errors)[sl]))
    qlevels=np.linspace(0.1,0.9,9)
    model_w=np.quantile(wealth,qlevels)
    model_w=model_w/max(float(np.median(model_w)),1e-12)
    empirical_w=wealth_q/max(float(np.median(wealth_q)),1e-12)
    for q,mv,ev in zip(range(10,100,10),model_w,empirical_w):
        moments[f"AUX_WEALTH_Q{q}"]=float(mv)
        moments[f"AUX_WEALTH_TARGET_Q{q}"]=float(ev)

    return SimulationResult(
        moments=moments,
        diagnostics={
            "final_mean_wealth":float(np.mean(wealth)),
            "final_unemployment_share":float(np.mean(1.0-employment_rate)),
            "final_mean_inventory":float(np.mean(inventory)),
            "final_capital_index":float(capital_stock/max(initial_capital_stock,1e-9)),
            "finite_state":float(np.isfinite(wealth).all() and np.isfinite(inventory).all() and np.isfinite(prices).all()),
            "sector_count":float(n),
            "validation_moment_count":float(len([k for k in moments if k.startswith("PAT") or k.startswith("P2_")])),
        },
    )
