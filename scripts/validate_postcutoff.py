"""Post-cutoff validation: ESM-Sim potential minima vs experimental structures.

For each candidate PDB entry released after 2025-06-30 (uncontaminated for
ESMFold2.1-Cutoff2025):
  1. Fetch entity sequence + crystal C-alpha trace from RCSB (chain matched
     by length; entries whose entity-1 chain has unresolved residues skip).
  2. Extract the distogram potential from the large checkpoint trunk
     (bf16, num_loops=1, no diffusion sampling; bf16 distograms verified
     against fp32 extraction at corr 0.9998 on ubiquitin).
  3. Minimize (MDS init + analytic-gradient Adam with chain term, CPU).
  4. Score vs crystal: proper TM-score (direct + best chirality),
     RMSD (direct + chirality-corrected), distance-matrix correlation,
     Rg error.

Resumable per-entry cache (postcutoff_results.json). GPU required for
step 2 (bf16 trunk forward is seconds; fp32 is ~200x slower on this
stack and diffusion sampling via infer_protein is slower still).

Usage:
    python scripts/validate_postcutoff.py [--max-entries 12]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation, rmsd

CACHE = ROOT / "postcutoff_results.json"
MODEL_ID = "biohub/ESMFold2.1-Cutoff2025"
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def fetch_entry(pdb_id: str) -> dict | None:
    """Sequence + crystal C-alpha for polymer entity 1 (chain matched by length)."""
    try:
        with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/1", timeout=30) as r:
            poly = json.loads(r.read().decode())
    except Exception as e:
        print(f"  fetch {pdb_id} failed: {e}", flush=True)
        return None
    seq = poly.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "").replace("\n", "").strip()
    if not (50 <= len(seq) <= 300):
        return None
    try:
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60) as r:
            pdb_text = r.read().decode()
    except Exception as e:
        print(f"  pdb download {pdb_id} failed: {e}", flush=True)
        return None
    by_chain: dict[str, list] = {}
    for line in pdb_text.split("\n"):
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                by_chain.setdefault(line[21], []).append(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    for chain in sorted(by_chain):
        if len(by_chain[chain]) == len(seq):
            return {"id": pdb_id, "sequence": seq,
                    "ca_coords": np.array(by_chain[chain]), "chain": chain}
    return None


def trunk_logits(model, seq: str) -> np.ndarray:
    """Distogram logits from one bf16 trunk forward (no diffusion sampling)."""
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2AtomInputs
    from transformers.models.esmfold2.protein_utils import prepare_protein_features

    feats = prepare_protein_features(seq, device=model.device)
    atom_inputs = EsmFold2AtomInputs(
        ref_pos=feats.pop("ref_pos"), ref_charge=feats.pop("ref_charge"),
        atom_attention_mask=feats.pop("atom_attention_mask"),
        ref_element=feats.pop("ref_element"),
        ref_atom_name_chars=feats.pop("ref_atom_name_chars"),
        ref_space_uid=feats.pop("ref_space_uid"),
        atom_to_token=feats.pop("atom_to_token"),
    )
    feats.pop("distogram_atom_idx", None)
    with torch.no_grad():
        out = model(atom_inputs=atom_inputs, num_loops=1, **feats)
    return out.distogram_logits[0].detach().cpu().numpy().astype(np.float64)


def calibrate_bins(logits: np.ndarray) -> np.ndarray:
    """Affine bin calibration from sequential geometry (as in ubiquitin analysis)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    L = logits.shape[0]
    edges01 = np.linspace(0, 1, logits.shape[-1] + 1)
    centers01 = 0.5 * (edges01[:-1] + edges01[1:])
    f = p @ centers01
    f1 = float(np.mean([f[i, i + 1] for i in range(L - 1)]))
    f2 = float(np.mean([f[i, i + 2] for i in range(L - 2)]))
    wdt = (6.0 - 3.8) / max(f2 - f1, 1e-9)
    lo = 3.8 - wdt * f1
    bins = np.linspace(lo, lo + wdt, logits.shape[-1] + 1)
    return 0.5 * (bins[:-1] + bins[1:])


def _kabsch_align(pred: np.ndarray, true: np.ndarray):
    Pc = pred - pred.mean(axis=0)
    Tc = true - true.mean(axis=0)
    H = Pc.T @ Tc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return Pc @ R.T, Tc


def tm_score(pred: np.ndarray, true: np.ndarray) -> float:
    """Proper TM-score (per-residue, Kabsch-aligned)."""
    L = len(pred)
    aligned, Tc = _kabsch_align(pred, true)
    d2 = np.sum((aligned - Tc) ** 2, axis=1)
    d0 = max(1.24 * (max(L - 15, 1) ** (1 / 3)) - 1.8, 0.5)
    return float(np.mean(1.0 / (1.0 + d2 / d0 ** 2)))


def score_entry(pred: np.ndarray, true_ca: np.ndarray) -> dict:
    refl = pred * np.array([-1.0, 1.0, 1.0])
    dm_true = np.linalg.norm(true_ca[:, None] - true_ca[None], axis=-1)
    rg = lambda x: float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1))))
    return {
        "length": len(true_ca),
        "tm_direct": round(tm_score(pred, true_ca), 4),
        "tm_best_chirality": round(max(tm_score(pred, true_ca), tm_score(refl, true_ca)), 4),
        "rmsd_direct": round(rmsd(pred, true_ca), 3),
        "rmsd_chirality_corrected": round(min(rmsd(pred, true_ca), rmsd(refl, true_ca)), 3),
        "distmat_corr_vs_crystal": round(distance_matrix_correlation(pred, dm_true), 4),
        "rg_pred": round(rg(pred), 2),
        "rg_true": round(rg(true_ca), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-entries", type=int, default=12)
    parser.add_argument("--ids", default=None, help="comma-separated PDB ids (default: candidates file order)")
    args = parser.parse_args()

    if args.ids:
        candidates = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        candidates = json.loads((ROOT / "postcutoff_candidates.json").read_text(encoding="utf-8"))["ids"]
    results: dict = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for potential extraction")
    model = EsmFold2Model.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).eval().to("cuda")
    print("model loaded (large, bf16 trunk)", flush=True)

    # Pre-flight: bf16 distogram must match the fp32 extraction (ubiquitin).
    ref_path = ROOT / "delta_potentials.npz"
    if ref_path.exists():
        ref = np.load(ref_path)["logits_large_single"]
        mine = trunk_logits(model, UBIQUITIN)
        corr = float(np.corrcoef(mine.ravel(), ref.ravel())[0, 1])
        print(f"bf16 vs fp32 ubiquitin distogram corr: {corr:.6f}", flush=True)
        if corr < 0.999:
            raise SystemExit(f"bf16 distogram mismatch (corr={corr}); aborting")

    scored = 0
    for pdb_id in candidates:
        if pdb_id in results or scored >= args.max_entries:
            continue
        t0 = time.time()
        entry = fetch_entry(pdb_id)
        if entry is None:
            print(f"  {pdb_id} unsuitable, skipping", flush=True)
            continue
        seq, true_ca = entry["sequence"], entry["ca_coords"]
        print(f"[{pdb_id}] L={len(seq)} chain={entry['chain']} forwarding ...", flush=True)
        try:
            logits = trunk_logits(model, seq)
        except Exception as e:
            print(f"  {pdb_id} forward failed: {type(e).__name__}: {e}", flush=True)
            continue
        centers = calibrate_bins(logits)
        pot = PairwiseEnergy(centers, logits)
        z = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        x0 = classical_mds(p @ centers)
        xf, _ = minimize_fast(pot, x0, steps=800, lr=0.05, chain_weight=10.0)
        res = score_entry(xf, true_ca)
        res["chain"] = entry["chain"]
        res["wall_seconds"] = round(time.time() - t0, 1)
        res["protocol"] = ("large Cutoff2025, bf16 trunk-only (num_loops=1), affine bins, "
                           "MDS+minimize_fast(chain10, Adam, 800 steps)")
        results[pdb_id] = res
        CACHE.write_text(json.dumps(results, indent=2), encoding="utf-8")
        scored += 1
        print(f"  -> TM {res['tm_direct']:.3f} (best {res['tm_best_chirality']:.3f}) "
              f"RMSDcorr {res['rmsd_chirality_corrected']:.2f} corr {res['distmat_corr_vs_crystal']:.3f} "
              f"Rg {res['rg_pred']}/{res['rg_true']}", flush=True)

    if results:
        tms = [v["tm_best_chirality"] for v in results.values()]
        print(f"\nscored {len(results)} entries: mean TM(best-chir)={np.mean(tms):.3f}, median {np.median(tms):.3f}")


if __name__ == "__main__":
    main()
