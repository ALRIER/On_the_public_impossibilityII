"""N4: predeclared paired supplier-network economic transmission experiment.

Separate and prospective: does NOT revise any Test3/N1-N3 result or manuscript.
A payment network changes the downstream supplier-exposure channel only when
the explicit N4 opt-in setting is provided. Legacy simulation is unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/stages/Test3"))

from stages.Test3.test3_data import io_matrix
from stages.Test3.run_test3 import load_config
from stages.Test3.test3_model import PARAMETER_ORDER, simulate
from network_structural_closure import (decode_unit as decode_n1,
    payment_matrix_from_controls as payment_n1,
    moments_from_payment_matrix)
from network_structural_closure_n1b import (decode_unit as decode_n1b,
    payment_matrix_from_controls as payment_n1b)

STAGE = "N4_coupled_payment_networks"
BASE = ROOT / "results" / "Test3" / STAGE
ANCHORS_FILE = ROOT / "results/Test3/global_exploration/wave_07_final_confirmation/confirmed_candidates.csv"
STRUCTURES_FILE = ROOT / "results/Test3/network_closure_n2b/N2B_FROZEN_NETWORK_PANEL.csv"
N1_FILE = ROOT / "results/Test3/network_closure_n1/N1_GLOBAL_SUMMARY.csv"
MODEL_FILE = ROOT / "code/stages/Test3/test3_model.py"
RUNNER_FILE = ROOT / "code/stages/Test3/n4_coupled_payment.py"
SCENARIOS_SCREEN = ("none", "mild", "severe")
SCENARIOS_CONFIRM = ("none", "mild", "severe", "alt_source", "no_labor", "half_exposure")
CONFIRM_STRUCTURE_INDICES = tuple(range(0, 32, 4))
ARMS = ("mandatory", "reconstructed", "density_only", "supplier_identity_placebo")
OUTCOMES = ("N4_PRODUCTION_MEAN", "N4_CONSUMPTION_DELIVERED_MEAN",
            "N4_EMPLOYMENT_MEAN", "N4_INPUT_SHORTFALL_MEAN",
            "N4_SUPPLIER_PAIR_DENSITY", "N4_SUPPLIER_PAYMENT_HHI",
            "PAT007_UNEMPLOYMENT_RATE_MEAN", "PAT007_REAL_GDP_GROWTH_SD")
SOURCE_FILES = (ANCHORS_FILE, STRUCTURES_FILE, N1_FILE, MODEL_FILE, RUNNER_FILE,
                ROOT / "code/stages/Test3/network_structural_closure.py",
                ROOT / "code/stages/Test3/network_structural_closure_n1b.py",
                ROOT / "code/stages/Test3/remediation_cycle_14/config_override.yaml",
                ROOT / "code/stages/Test3/config/test3.yaml",
                ROOT / "apendixes/data/processed/test3_network_coefficients.csv")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def archive_hashes():
    result = {}
    for p in SOURCE_FILES:
        require(p.is_file() and p.stat().st_size > 0, "Missing/empty frozen input: " + str(p))
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        result[str(p.relative_to(ROOT))] = h.hexdigest()
    return result


def density_only(A, target_links):
    """Simple comparator: keep the globally strongest technological edges."""
    A = np.maximum(np.asarray(A, float), 0)
    out = np.zeros_like(A)
    # Force >=1 supplier per nonempty buyer, then fill strongest remaining edges.
    locked = set()
    for j in range(A.shape[1]):
        if np.any(A[:, j] > 0):
            i = int(np.argmax(A[:, j]))
            locked.add((i, j))
    candidates = [(float(A[i, j]), i, j) for i, j in zip(*np.nonzero(A))]
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    count = min(max(int(target_links), len(locked)), len(candidates))
    selected = set(locked)
    for _, i, j in candidates:
        if len(selected) >= count:
            break
        selected.add((i, j))
    for i, j in selected:
        out[i, j] = A[i, j]
    sums = out.sum(axis=0)
    source = A.sum(axis=0)
    out *= np.divide(source, sums, out=np.zeros_like(source), where=sums > 0)[None, :]
    require(np.allclose(out.sum(axis=0), source, atol=1e-10),
            "Density-only filter violates preserved buyer totals")
    return out


def prepare_networks(A, structure, n1_legacy):
    z = np.array([float(structure[f"Z{i:03d}"]) for i in range(1, 11)])
    P1, _ = payment_n1b(A, decode_n1b(z))
    require(np.isfinite(P1).all() and np.all(P1 >= 0), "Invalid reconstructed matrix")
    density_only_P = density_only(A, np.count_nonzero(P1))
    # Placebo: preserve each buyer's flow values, active count, total and HHI;
    # relabel supplier identities, without asserting technological feasibility.
    rng = np.random.default_rng(44000 + int(structure["STRUCTURE_ID"][3:]))
    shuffled = np.zeros_like(P1)
    for j in range(P1.shape[1]):
        shuffled[:, j] = P1[rng.permutation(P1.shape[0]), j]
    require(np.count_nonzero(P1) == np.count_nonzero(shuffled),
            "Placebo does not preserve payment-support density")
    require(np.allclose(P1.sum(axis=0), shuffled.sum(axis=0)),
            "Placebo changed buyer payment totals")
    return {"mandatory": n1_legacy, "reconstructed": P1,
            "density_only": density_only_P, "supplier_identity_placebo": shuffled}


def original_network(A):
    n1 = {r["metric"]: r["value"] for r in read_csv(N1_FILE)}
    idx = int(n1["best_nid"].lstrip("N"))
    sampler = qmc.Sobol(d=6, scramble=True, seed=6032026)
    sampler.fast_forward(idx)
    z = sampler.random(1)[0]
    result = payment_n1(A, decode_n1(z))
    density = moments_from_payment_matrix(result)["PAT008_PAYMENT_POSITIVE_PAIR_DENSITY"]
    require(np.isclose(density, float(n1["best_m001_value"]), atol=1e-12),
            "Original N1 representative does not reproduce frozen density")
    return result


def scenario(name, A, warmup):
    ranking = np.argsort(-np.sum(np.maximum(A, 0), axis=1), kind="stable")
    primary = int(ranking[0])
    alternative = int(ranking[1])
    if name == "none":
        return {"source": primary, "intensity": 0., "duration": 0,
                "beta": .80, "employment": .20}
    if name == "mild":
        return {"source": primary, "intensity": .25, "duration": 6,
                "beta": .80, "employment": .20}
    if name == "severe":
        return {"source": primary, "intensity": .50, "duration": 12,
                "beta": .80, "employment": .20}
    if name == "alt_source":
        return {"source": alternative, "intensity": .50, "duration": 12,
                "beta": .80, "employment": .20}
    if name == "no_labor":
        return {"source": primary, "intensity": .50, "duration": 12,
                "beta": .80, "employment": 0.}
    if name == "half_exposure":
        return {"source": primary, "intensity": .50, "duration": 12,
                "beta": .40, "employment": .20}
    raise ValueError("Unknown frozen scenario: " + name)


def settings_for(base, net, sc):
    st = dict(base)
    st["n4_coupling"] = {
        "payment_weights": net,
        "shock_source": sc["source"],
        "shock_intensity": sc["intensity"],
        "shock_duration": sc["duration"],
        "shock_offset": 12,
        "supplier_exposure_beta": sc["beta"],
        "employment_response": sc["employment"],
    }
    return st


def emit_atomic(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if rows:
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        tmp.write_text("", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "screen", "confirm"), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    structures = read_csv(STRUCTURES_FILE)
    anchors = read_csv(ANCHORS_FILE)
    require(len(structures) == 32 and len(anchors) == 8,
            "Frozen N2b panel or Wave07 candidate count changed")
    A = io_matrix()
    require(A.shape[0] == A.shape[1] and A.shape[0] >= 2, "Invalid input-output array")
    legacy = original_network(A)
    cfg = load_config("remediation_cycle_14", "B")
    periods = int(cfg["simulation"]["periods"])
    warmup = int(cfg["simulation"]["warmup_periods"])
    require(periods > warmup + 36, "N4 requires pre- and post-shock observation periods")
    if args.phase == "pilot":
        require(args.shard == 0, "Pilot has only one shard")
        structure_index, names, selected_anchors, reps, master = 0, SCENARIOS_SCREEN, anchors[:1], 1, 23062026
    elif args.phase == "screen":
        require(0 <= args.shard < 96, "Screen shard outside 0..95")
        structure_index, name = divmod(args.shard, 3)
        names, selected_anchors, reps, master = (SCENARIOS_SCREEN[name],), anchors, 4, 24062026
    else:
        require(0 <= args.shard < 48, "Confirm shard outside 0..47")
        structure_index, name = divmod(args.shard, 6)
        structure_index = CONFIRM_STRUCTURE_INDICES[structure_index]
        names, selected_anchors, reps, master = (SCENARIOS_CONFIRM[name],), anchors, 12, 25062026
    structure = structures[structure_index]
    networks = prepare_networks(A, structure, legacy)
    assert set(networks) == set(ARMS)
    # Never pool the explicitly different pilot, screen and confirm seed families.
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    fingerprint = archive_hashes()
    fingerprint["git_commit"] = os.environ.get("GITHUB_SHA", "local")
    fingerprint["phase"] = args.phase
    fingerprint["shard"] = args.shard
    fingerprint["structure_id"] = structure["STRUCTURE_ID"]
    fingerprint["scenarios"] = list(names)
    fingerprint["anchor_count"] = len(selected_anchors)
    fingerprint["replicates_per_anchor"] = reps
    fingerprint["seed_master"] = master
    fingerprint["status"] = "incomplete"
    (output / "manifest.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    for anchor in selected_anchors:
        params = {name: float(anchor[name]) for name in PARAMETER_ORDER}
        for name in names:
            sc = scenario(name, A, warmup)
            for r in range(reps):
                seed = master + r * 104729
                for arm in ARMS:
                    result = simulate(params, periods, warmup, seed,
                                      settings_for(cfg["simulation"], networks[arm], sc))
                    m = result.moments
                    for key in OUTCOMES:
                        require(key in m and np.isfinite(m[key]),
                                f"Nonfinite or missing N4 outcome {key}")
                    rows.append({
                        "phase": args.phase, "shard": args.shard,
                        "structure_id": structure["STRUCTURE_ID"],
                        "structure_index": structure_index,
                        "economic_anchor": anchor["case_id"],
                        "scenario": name, "seed": seed,
                        "replicate": r, "arm": arm,
                        **{key: repr(float(m[key])) for key in OUTCOMES},
                    })
        # Per-anchor crash-recovery snapshot; manifest stays marked incomplete.
        emit_atomic(output / "observations.csv", rows)
        print(f"Checkpoint {args.phase}/{args.shard}: {anchor['case_id']}, {len(rows)} rows", flush=True)

    expected = len(selected_anchors) * len(names) * reps * len(ARMS)
    require(len(rows) == expected, f"Expected {expected} records; got {len(rows)}")
    fingerprint["status"] = "complete"
    fingerprint["observations"] = len(rows)
    fingerprint["unique_arms"] = list(ARMS)
    fingerprint["outcome_names"] = list(OUTCOMES)
    fingerprint["network_densities"] = {k: float(np.mean(v > 0))
                                         for k, v in networks.items()}
    (output / "manifest.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    print(json.dumps({"status": "complete", "phase": args.phase,
                      "shard": args.shard, "observations": len(rows)}))


if __name__ == "__main__":
    main()
