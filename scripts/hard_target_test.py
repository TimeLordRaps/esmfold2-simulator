"""Hard-target MSA test (large-only): does MSA conditioning rescue
single-sequence potential failures on post-cutoff entries?

For each target: large_single vs large_msa trunk forwards (bf16),
minimize both, score vs crystal (mapped subset). Also reports the
expected-distance accuracy of each potential vs crystal, which
separates potential defects from minimization failures. Resumable
JSON cache (hard_target_results.json). Fully local: MSAs from
scripts/msa_builder.py (Swiss-Prot), no hosted services.

Usage:
    python scripts/hard_target_test.py [--ids 10FS,10DT,...]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combo_postcutoff import calibrate_bins, minimize_arm, score_arm, trunk_logits
from esmfold2_simulator.energy import PairwiseEnergy
from esmfold2_simulator.geometry import distance_matrix
from msa_builder import build_msa
from validate_postcutoff import fetch_entry

LARGE_PATH = os.environ.get("ESM_LARGE_PATH", "biohub/ESMFold2.1-Cutoff2025")
WORKDIR = ROOT / "postcutoff_work"
OUT = ROOT / "hard_target_results.json"
DEFAULT_TARGETS = ["10FS", "10DT", "10FJ", "10GA", "10FV", "10BR", "10ED", "10GJ", "10CZ"]


def expected_corr(logits, bins, true_ca, idx):
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    E = (p @ bins)[np.ix_(idx, idx)]
    dref = distance_matrix(true_ca)
    iu = np.triu_indices(len(true_ca), 1)
    return round(float(np.corrcoef(E[iu], dref[iu])[0, 1]), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default=None, help="comma-separated PDB ids")
    args = parser.parse_args()
    targets = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else DEFAULT_TARGETS

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    large = EsmFold2Model.from_pretrained(LARGE_PATH, torch_dtype=torch.bfloat16).eval().to("cuda")
    print("large loaded (bf16)", flush=True)
    for pdb_id in targets:
        if pdb_id in results:
            print(f"{pdb_id}: cached, skipping", flush=True)
            continue
        t0 = time.time()
        e = fetch_entry(pdb_id)
        if e is None:
            print(f"{pdb_id}: unsuitable", flush=True)
            continue
        seq, true_ca = e["sequence"], e["ca_coords"]
        L = len(seq)
        resolved_idx = e.get("resolved_idx", np.arange(L))
        a3m_path = WORKDIR / f"{pdb_id}.a3m"
        if a3m_path.exists():
            msa_rows = [ln.strip() for ln in a3m_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip() and not ln.startswith(">")]
        else:
            msa_rows = build_msa(seq, pdb_id)
            a3m_path.write_text("".join(f">{i}\n{r}\n" for i, r in enumerate(msa_rows)), encoding="utf-8")
        print(f"[{pdb_id}] L={L} chain={e['chain']} cov={len(resolved_idx)/L:.2f} msa_depth={len(msa_rows)}", flush=True)
        logits_ls = trunk_logits(large, seq)
        logits_lm = trunk_logits(large, seq, msa_rows=msa_rows if len(msa_rows) > 1 else None)
        bins = calibrate_bins(logits_ls)
        arms = {
            "large_single": PairwiseEnergy(bins, logits_ls),
            "large_msa": PairwiseEnergy(bins, logits_lm),
        }
        res = {"id": pdb_id, "length": L, "chain": e["chain"],
               "coverage": round(len(resolved_idx) / L, 3),
               "msa_depth": len(msa_rows), "arms": {}}
        for name, energy in arms.items():
            xf = minimize_arm(bins, energy.logits)
            res["arms"][name] = score_arm(xf[resolved_idx], true_ca, seq_len=L)
            res["arms"][name]["expected_corr_vs_crystal"] = expected_corr(
                energy.logits, bins, true_ca, resolved_idx)
            a = res["arms"][name]
            print(f"  {name:14s} TM {a['tm_direct']:.3f} (best {a['tm_best_chirality']:.3f}) "
                  f"RMSDcorr {a['rmsd_chirality_corrected']:.2f} corr {a['distmat_corr_vs_crystal']:.3f} "
                  f"Ecorr {a['expected_corr_vs_crystal']:.3f}", flush=True)
        res["wall_seconds"] = round(time.time() - t0, 1)
        results[pdb_id] = res
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{pdb_id} done in {res['wall_seconds']}s", flush=True)
    print("HARD TARGET DONE", flush=True)


if __name__ == "__main__":
    main()
