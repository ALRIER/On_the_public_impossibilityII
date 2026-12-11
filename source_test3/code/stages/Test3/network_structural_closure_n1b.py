from __future__ import annotations
import numpy as np
from network_structural_closure import TARGETS, moments_from_payment_matrix, target_intervals

CONTROL_RANGES = {
    "direct_support_quantile": (0.00, 0.90),
    "relative_link_floor": (0.00, 0.25),
    "active_supplier_fraction": (0.05, 1.00),
    "direct_mass_coverage": (0.50, 0.99),
    "indirect_support_quantile": (0.00, 0.99),
    "indirect_mass_share": (0.00, 1.50),
    "pair_value_exponent": (0.50, 3.00),
    "tail_activation_quantile": (0.50, 0.95),
    "tail_power": (1.00, 5.00),
    "buyer_heterogeneity_strength": (0.00, 2.00),
}
CONTROL_NAMES = list(CONTROL_RANGES)

def decode_unit(z):
    if len(z) != len(CONTROL_NAMES):
        raise ValueError(f"Expected {len(CONTROL_NAMES)} controls, got {len(z)}")
    out = {}
    for name, u in zip(CONTROL_NAMES, z):
        lo, hi = CONTROL_RANGES[name]
        u = float(u)
        if not 0.0 <= u <= 1.0:
            raise ValueError(f"{name} outside [0,1]: {u}")
        out[name] = lo + u * (hi - lo)
    return out

def _selected_direct_column(col, controls):
    col = np.maximum(np.asarray(col, dtype=float), 0.0)
    idx = np.flatnonzero(col > 0.0)
    if len(idx) == 0:
        return np.zeros_like(col), 0.0
    vals = col[idx]
    total = float(vals.sum())
    qcut = float(np.quantile(vals, float(controls["direct_support_quantile"])))
    relcut = float(controls["relative_link_floor"]) * float(vals.max())
    threshold = max(qcut, relcut)
    order = np.argsort(vals)[::-1]
    max_active = max(1, int(np.ceil(float(controls["active_supplier_fraction"]) * len(idx))))
    chosen = [int(k) for k in order if vals[k] >= threshold][:max_active]
    if not chosen:
        chosen = [int(order[0])]
    chosen = set(chosen)
    retained = float(sum(vals[k] for k in chosen))
    target = float(controls["direct_mass_coverage"]) * total
    if retained < target:
        for k in order:
            k = int(k)
            if k in chosen:
                continue
            chosen.add(k)
            retained += float(vals[k])
            if retained >= target:
                break
    out = np.zeros_like(col)
    chosen_idx = idx[np.array(sorted(chosen), dtype=int)]
    out[chosen_idx] = col[chosen_idx]
    s = float(out.sum())
    if s > 0.0:
        out *= total / s
    return out, retained / max(total, 1e-15)

def payment_matrix_from_controls(A, controls):
    Apos = np.maximum(np.asarray(A, dtype=float), 0.0)
    base = np.zeros_like(Apos)
    shares = []
    for j in range(Apos.shape[1]):
        base[:, j], share = _selected_direct_column(Apos[:, j], controls)
        if float(Apos[:, j].sum()) > 0.0:
            shares.append(float(share))
    second = Apos @ Apos
    positive = second[second > 0.0]
    q = float(controls["indirect_support_quantile"])
    threshold = float(np.quantile(positive, q)) if len(positive) else np.inf
    support = (second > 0.0) & (second >= threshold)
    mass = float(controls["indirect_mass_share"])
    network = base.copy()
    for j in range(Apos.shape[1]):
        direct_total = float(Apos[:, j].sum())
        raw = np.where(support[:, j], second[:, j], 0.0)
        rs = float(raw.sum())
        if rs > 0.0 and direct_total > 0.0 and mass > 0.0:
            network[:, j] += raw * ((mass * direct_total) / rs)
    rho = float(controls["pair_value_exponent"])
    P = np.where(network > 0.0, network ** rho, 0.0)
    direct_hhi = []
    for j in range(Apos.shape[1]):
        col = Apos[:, j]
        s = float(col.sum())
        direct_hhi.append(float(np.sum((col / s) ** 2)) if s > 0 else 0.0)
    positive_hhi = np.array([x for x in direct_hhi if x > 0.0], dtype=float)
    hmed = max(float(np.median(positive_hhi)), 1e-12) if len(positive_hhi) else 1.0
    tq = float(controls["tail_activation_quantile"])
    cutoff = float(np.quantile(positive_hhi, tq)) if len(positive_hhi) else np.inf
    tail_power = float(controls["tail_power"])
    hetero = float(controls["buyer_heterogeneity_strength"])
    for j, hhi in enumerate(direct_hhi):
        col = P[:, j]
        total = float(col.sum())
        if total <= 0.0 or hhi <= 0.0:
            continue
        local = 1.0 + hetero * (np.sqrt(max(hhi / hmed, 1e-12)) - 1.0)
        local = float(np.clip(local, 0.35, 3.5))
        if hhi >= cutoff:
            local *= tail_power
        transformed = np.where(col > 0.0, col ** local, 0.0)
        s = float(transformed.sum())
        if s > 0.0:
            P[:, j] = transformed * (total / s)
    return P, {
        "DIRECT_ACTIVE_DENSITY": float(np.mean(base > 0.0)),
        "PAYMENT_ACTIVE_DENSITY": float(np.mean(P > 0.0)),
        "MEAN_RETAINED_DIRECT_MASS_SHARE": float(np.mean(shares)) if shares else 0.0,
    }

def evaluate(A, z):
    controls = decode_unit(z)
    P, diagnostics = payment_matrix_from_controls(A, controls)
    vals = moments_from_payment_matrix(P)
    intervals = target_intervals()
    rows, gaps, center_dist = [], [], []
    for t in TARGETS:
        value = float(vals[t])
        empirical, lo, hi = intervals[t]
        passed = lo <= value <= hi
        half = max((hi - lo) / 2.0, 1e-12)
        gap = (lo - value) / half if value < lo else ((value - hi) / half if value > hi else 0.0)
        gaps.append(gap)
        center_dist.append(abs(value - empirical) / half)
        rows.append((t, value, passed, gap))
    return controls, rows, {
        "pass_count": sum(int(x[2]) for x in rows),
        "max_gap": float(max(gaps)),
        "sum_gap": float(sum(gaps)),
        "center_distance": float(sum(center_dist)),
        **diagnostics,
    }
