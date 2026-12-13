"""Combo test post-cutoff, two-phase (VRAM-safe):
Phase A: Fast trunk (native mixed dtype + bf16 autocast) -> logits_fast per entry.
Phase B: large bf16 trunk single + MSA -> delta arms -> minimize -> score vs crystal.
Resumable: per-entry logits npz + result JSON saved incrementally.

Model locations via env ESM_FAST_PATH / ESM_LARGE_PATH (local snapshot
dirs or HF ids). MSAs prebuilt by scripts/msa_builder.py into
<workdir>/<PDB>.a3m (ESM_MSA_WORKDIR, default: repo-local
postcutoff_work/). Fully local: no accounts, API keys, or hosted
services. Results: COMBO_RESULTS.md / postcutoff_combo_results.json.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2AtomInputs, EsmFold2Model
from transformers.models.esmfold2.protein_utils import prepare_protein_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esmfold2_simulator.delta import apply_delta, msa_delta
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation, rmsd
from msa_builder import build_msa

SESSION = Path(os.environ.get(
    "ESM_MSA_WORKDIR",
    str(Path(__file__).resolve().parents[1] / "postcutoff_work")))
OUTDIR = SESSION / "combo_entries"
OUTDIR.mkdir(parents=True, exist_ok=True)
FAST_PATH = os.environ.get("ESM_FAST_PATH", "biohub/ESMFold2.1-Fast-Cutoff2025")
LARGE_PATH = os.environ.get("ESM_LARGE_PATH", "biohub/ESMFold2.1-Cutoff2025")
ENTRIES = ["10BI", "10BH", "10AF", "10CW"]


def fetch_entry(pdb_id):
    with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/1", timeout=30) as r:
        poly = json.loads(r.read().decode())
    seq = poly.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "").replace("\n", "").strip()
    with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60) as r:
        pdb_text = r.read().decode()
    by_chain = {}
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
            return {"id": pdb_id, "sequence": seq, "ca_coords": np.array(by_chain[chain]), "chain": chain}
    return None


def trunk_logits(model, seq, msa_rows=None, autocast=False):
    feats = prepare_protein_features(seq, device=model.device)
    if msa_rows:
        res_type = feats["res_type"][0]
        vocab = {aa: int(res_type[i]) for i, aa in enumerate(seq)}
        unk = int(res_type[0])
        msa_tensor = torch.stack([
            torch.tensor([vocab.get(c, unk) for c in row], dtype=torch.long)
            for row in msa_rows
        ]).to(model.device)
        feats["msa"] = msa_tensor.unsqueeze(0)
        depth = msa_tensor.shape[0]
        feats["msa_attention_mask"] = torch.ones(1, depth, len(seq), dtype=torch.bool, device=model.device)
        feats["has_deletion"] = torch.zeros(1, depth, len(seq), dtype=torch.bool, device=model.device)
        feats["deletion_value"] = torch.zeros(1, depth, len(seq), dtype=torch.float32, device=model.device)
    atom_inputs = EsmFold2AtomInputs(
        ref_pos=feats.pop("ref_pos"), ref_charge=feats.pop("ref_charge"),
        atom_attention_mask=feats.pop("atom_attention_mask"),
        ref_element=feats.pop("ref_element"),
        ref_atom_name_chars=feats.pop("ref_atom_name_chars"),
        ref_space_uid=feats.pop("ref_space_uid"),
        atom_to_token=feats.pop("atom_to_token"),
    )
    feats.pop("distogram_atom_idx", None)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else torch.no_grad()
    with torch.no_grad():
        if autocast:
            with ctx:
                out = model(atom_inputs=atom_inputs, num_loops=1, **feats)
        else:
            out = model(atom_inputs=atom_inputs, num_loops=1, **feats)
    return out.distogram_logits[0].detach().float().cpu().numpy().astype(np.float64)


def calibrate_bins(logits):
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


def kabsch_align(pred, true):
    Pc = pred - pred.mean(axis=0)
    Tc = true - true.mean(axis=0)
    H = Pc.T @ Tc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return Pc @ R.T, Tc


def tm_score(pred, true):
    L = len(pred)
    aligned, Tc = kabsch_align(pred, true)
    d2 = np.sum((aligned - Tc) ** 2, axis=1)
    d0 = max(1.24 * (max(L - 15, 1) ** (1 / 3)) - 1.8, 0.5)
    return float(np.mean(1.0 / (1.0 + d2 / d0 ** 2)))


def score_arm(pred, true_ca):
    refl = pred * np.array([-1.0, 1.0, 1.0])
    dm_true = np.linalg.norm(true_ca[:, None] - true_ca[None], axis=-1)
    rg = lambda x: float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1))))
    return {
        "tm_direct": round(tm_score(pred, true_ca), 4),
        "tm_best_chirality": round(max(tm_score(pred, true_ca), tm_score(refl, true_ca)), 4),
        "rmsd_chirality_corrected": round(min(rmsd(pred, true_ca), rmsd(refl, true_ca)), 3),
        "distmat_corr_vs_crystal": round(distance_matrix_correlation(pred, dm_true), 4),
        "rg_pred": round(rg(pred), 2), "rg_true": round(rg(true_ca), 2),
    }


def minimize_arm(bins, logits):
    pot = PairwiseEnergy(bins, logits)
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    x0 = classical_mds(p @ bins)
    xf, _ = minimize_fast(pot, x0, steps=800, lr=0.05, chain_weight=10.0)
    return xf


def main():
    entries = {}
    for pdb_id in ENTRIES:
        e = fetch_entry(pdb_id)
        if e is None:
            print(f"{pdb_id}: unsuitable", flush=True)
            continue
        entries[pdb_id] = e
        print(f"{pdb_id} L={len(e['sequence'])} chain={e['chain']}", flush=True)

    # Phase A: Fast logits
    fast = EsmFold2Model.from_pretrained(FAST_PATH).eval().to("cuda")
    print("fast loaded (native dtype)", flush=True)
    for pdb_id, e in entries.items():
        out = OUTDIR / f"{pdb_id}_fast.npz"
        if out.exists():
            continue
        t0 = time.time()
        logits = trunk_logits(fast, e["sequence"], autocast=True)
        np.savez_compressed(out, logits=logits)
        print(f"{pdb_id} fast logits {logits.shape} in {time.time()-t0:.1f}s", flush=True)
    del fast
    torch.cuda.empty_cache()

    # Phase B: large single + MSA, delta arms, minimize, score
    large = EsmFold2Model.from_pretrained(LARGE_PATH, torch_dtype=torch.bfloat16).eval().to("cuda")
    print("large loaded (bf16)", flush=True)
    for pdb_id, e in entries.items():
        out_json = OUTDIR / f"{pdb_id}.json"
        if out_json.exists():
            print(f"{pdb_id}: cached, skipping", flush=True)
            continue
        t0 = time.time()
        seq, true_ca, L = e["sequence"], e["ca_coords"], len(e["sequence"])
        a3m_path = SESSION / f"{pdb_id}.a3m"
        if a3m_path.exists():
            msa_rows = [ln.strip() for ln in a3m_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip() and not ln.startswith(">")]
        else:
            msa_rows = build_msa(seq, pdb_id)
            a3m_path.write_text("".join(f">{i}\n{r}\n" for i, r in enumerate(msa_rows)), encoding="utf-8")
        logits_fast = np.load(OUTDIR / f"{pdb_id}_fast.npz")["logits"]
        logits_ls = trunk_logits(large, seq)
        logits_lm = trunk_logits(large, seq, msa_rows=msa_rows if len(msa_rows) > 1 else None)
        bins = calibrate_bins(logits_fast)
        e_fast = PairwiseEnergy(bins, logits_fast)
        e_ls = PairwiseEnergy(bins, logits_ls)
        e_lm = PairwiseEnergy(bins, logits_lm)
        delta = msa_delta(e_lm, e_ls)
        arms = {
            "fast_single": e_fast,
            "large_single": e_ls,
            "large_msa": e_lm,
            "fast_plus_delta_a0.5": apply_delta(e_fast, delta, alpha=0.5),
            "fast_plus_delta_a1": apply_delta(e_fast, delta, alpha=1.0),
        }
        results = {"id": pdb_id, "length": L, "chain": e["chain"],
                   "msa_depth": len(msa_rows), "arms": {}}
        coords = {}
        for name, energy in arms.items():
            xf = minimize_arm(bins, energy.logits)
            results["arms"][name] = score_arm(xf, true_ca)
            coords[name] = xf
            a = results["arms"][name]
            print(f"  {name:22s} TM {a['tm_direct']:.3f} (best {a['tm_best_chirality']:.3f}) "
                  f"RMSDcorr {a['rmsd_chirality_corrected']:.2f} corr {a['distmat_corr_vs_crystal']:.3f}", flush=True)
        results["wall_seconds"] = round(time.time() - t0, 1)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        np.savez_compressed(OUTDIR / f"{pdb_id}_coords.npz", crystal=true_ca, **coords)
        print(f"{pdb_id} done in {results['wall_seconds']}s", flush=True)
    print("COMBO DONE", flush=True)


if __name__ == "__main__":
    main()
