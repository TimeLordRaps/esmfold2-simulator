"""Multi-start ensemble test on fold-recovery failures.

For each target: recompute trunk logits (large bf16 single-seq; Fast
native+autocast for 1CRN), then K=16 MDS inits with lognormal distance
jitter (sigma=0.15) -> minimize_fast -> per-start energy + TM/RMSDcorr/
corr vs crystal. Reports: best-by-energy, oracle-best, median, success
rate (TMbest>0.5). Distinguishes basin luck (ensemble rescues) from
potential defects (ensemble cannot help).

Helpers imported from scripts/combo_postcutoff.py. Model locations via
env ESM_FAST_PATH / ESM_LARGE_PATH; outputs to ESM_MSA_WORKDIR
(default repo-local postcutoff_work/). Results: ENSEMBLE_RESULTS.md.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_postcutoff import FAST_PATH, LARGE_PATH, calibrate_bins, fetch_entry, tm_score, trunk_logits
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation, rmsd

SESSION = Path(os.environ.get(
    "ESM_MSA_WORKDIR",
    str(Path(__file__).resolve().parents[1] / "postcutoff_work")))
OUTDIR = SESSION / "ensemble_entries"
OUTDIR.mkdir(parents=True, exist_ok=True)
K = 16
SIGMA = 0.15
# (pdb_id, model) — failures from postcutoff/panel runs
TARGETS = [("10AF", "large"), ("10CW", "large"), ("10AM", "large"), ("1CRN", "fast")]


def score(pred, true_ca):
    refl = pred * np.array([-1.0, 1.0, 1.0])
    dm_true = np.linalg.norm(true_ca[:, None] - true_ca[None], axis=-1)
    return {
        "tm_best": round(max(tm_score(pred, true_ca), tm_score(refl, true_ca)), 4),
        "rmsd_corr": round(min(rmsd(pred, true_ca), rmsd(refl, true_ca)), 3),
        "corr": round(distance_matrix_correlation(pred, dm_true), 4),
    }


def main():
    entries = {}
    for pid, _ in TARGETS:
        e = fetch_entry(pid)
        if e is None:
            print(f"{pid}: unsuitable", flush=True)
            continue
        entries[pid] = e
        print(f"{pid} L={len(e['sequence'])} chain={e['chain']}", flush=True)

    # logits per target (load each model once)
    logits_by_id = {}
    for model_kind in ("large", "fast"):
        ids = [p for p, m in TARGETS if m == model_kind and p in entries]
        if not ids:
            continue
        if model_kind == "large":
            model = EsmFold2Model.from_pretrained(LARGE_PATH, torch_dtype=torch.bfloat16).eval().to("cuda")
            autocast = False
        else:
            model = EsmFold2Model.from_pretrained(FAST_PATH).eval().to("cuda")
            autocast = True
        print(f"{model_kind} loaded", flush=True)
        for pid in ids:
            t0 = time.time()
            logits_by_id[pid] = trunk_logits(model, entries[pid]["sequence"], autocast=autocast)
            print(f"{pid} logits in {time.time()-t0:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    rng = np.random.default_rng(20261212)
    for pid, kind in TARGETS:
        if pid not in entries:
            continue
        out_json = OUTDIR / f"{pid}.json"
        if out_json.exists():
            print(f"{pid}: cached", flush=True)
            continue
        t0 = time.time()
        e = entries[pid]
        logits = logits_by_id[pid]
        bins = calibrate_bins(logits)
        pot = PairwiseEnergy(bins, logits)
        z = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        expd = p @ bins
        starts = []
        for k in range(K):
            if k == 0:
                d = expd
            else:
                d = expd * np.exp(rng.normal(scale=SIGMA, size=expd.shape))
                d = 0.5 * (d + d.T)
                np.fill_diagonal(d, 0.0)
            x0 = classical_mds(d)
            xf, trace = minimize_fast(pot, x0, steps=800, lr=0.05, chain_weight=10.0)
            s = score(xf, e["ca_coords"])
            s["energy"] = round(float(trace[-1]), 3)
            s["start"] = k
            starts.append(s)
            print(f"  {pid} start {k:2d}: E={s['energy']:.1f} TMbest={s['tm_best']:.3f} "
                  f"RMSDcorr={s['rmsd_corr']:.2f} corr={s['corr']:.3f}", flush=True)
        by_energy = min(starts, key=lambda s: s["energy"])
        oracle = max(starts, key=lambda s: s["tm_best"])
        res = {
            "id": pid, "length": len(e["sequence"]), "model": kind, "K": K, "sigma": SIGMA,
            "starts": starts,
            "best_by_energy": by_energy,
            "oracle_best": oracle,
            "median_tm": round(float(np.median([s["tm_best"] for s in starts])), 4),
            "success_rate_tm_gt_0.5": round(float(np.mean([s["tm_best"] > 0.5 for s in starts])), 3),
            "wall_seconds": round(time.time() - t0, 1),
        }
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"{pid}: best-by-energy TM={by_energy['tm_best']:.3f} (start {by_energy['start']}), "
              f"oracle TM={oracle['tm_best']:.3f} (start {oracle['start']}), "
              f"median {res['median_tm']:.3f}, success {res['success_rate_tm_gt_0.5']:.2f}", flush=True)
    print("ENSEMBLE DONE", flush=True)


if __name__ == "__main__":
    main()
