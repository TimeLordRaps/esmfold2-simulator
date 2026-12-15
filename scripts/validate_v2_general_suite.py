"""ESM-Sim v2 general-simulator validation suite (RTX 4090 / CUDA).

Validates the upgraded ESM-Sim v2 pipeline beyond single-protein static ubiquitin:
  1. Direct raw-logit distogram extraction + SDE sampling across single chains
     (`1UBQ`, `1CRN`, and post-cutoff RCSB structures `10FS`, `10AF`, `10CZ`).
  2. Multi-chain protein-protein complex simulation (`1BRS`: barnase 110aa + barstar 89aa)
     with `chain_breaks` bond-energy masking and `asym_id`/`entity_id` complex encoding.
  3. Matched-seed dynamic structural perturbation trajectories (`perturb_trajectory`)
     for `1UBQ` hydrophobic core `I44A` and surface ubiquitin-chain `K48A` variants.

Outputs:
  - `v2_general_suite_results.json`
  - `1CRN_potentials.npz`, `10FS_potentials.npz`, `1BRS_complex_potential.npz` (for HF model/Space)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combo_postcutoff import calibrate_bins
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, distance_matrix_correlation
from esmfold2_simulator.simulator_v2 import extract_distogram_and_sample, perturb_trajectory
from skempi_ddg_test import fetch_seq
from transformers import AutoConfig
from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model
from validate_postcutoff import (
    UBIQUITIN,
    fetch_ca_cif,
    fetch_ca_cif_mapped,
    fetch_ca_pdb,
    score_entry,
)

MODEL_PATH = (
    r"E:\models\.cache\huggingface\hub\models--biohub--ESMFold2.1-Cutoff2025"
    r"\snapshots\e87043bce82e0ad303d729a701d1f1e2cc225ff0"
)
OUT_JSON = ROOT / "v2_general_suite_results.json"


def fetch_entry_any_len(pdb_id: str) -> dict | None:
    """Fetch polymer entity 1 sequence + crystal CA coords without 50aa lower cap."""
    try:
        with urllib.request.urlopen(
            f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/1", timeout=30
        ) as r:
            poly = json.loads(r.read().decode())
    except Exception as e:
        print(f"  fetch {pdb_id} failed: {e}", flush=True)
        return None
    seq = poly.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "").replace("\n", "").strip()
    if not seq or len(seq) > 400:
        return None
    by_chain = fetch_ca_pdb(pdb_id)
    if by_chain is None:
        by_chain = fetch_ca_cif(pdb_id)
    if by_chain is not None:
        for chain in sorted(by_chain):
            if len(by_chain[chain]) == len(seq):
                return {
                    "id": pdb_id,
                    "sequence": seq,
                    "ca_coords": np.array(by_chain[chain], dtype=np.float64),
                    "chain": chain,
                    "resolved_idx": np.arange(len(seq)),
                }
    mapped = fetch_ca_cif_mapped(pdb_id, len(seq))
    if mapped is not None:
        chain, idx, coords = mapped
        return {
            "id": pdb_id,
            "sequence": seq,
            "ca_coords": np.asarray(coords, dtype=np.float64),
            "chain": chain,
            "resolved_idx": np.asarray(idx),
        }
    return None


def fetch_1brs_complex() -> dict | None:
    """Fetch barnase (entity 1, 110aa) + barstar (entity 2, 89aa) crystal CA pair from 1BRS."""
    seq1 = fetch_seq("1BRS", 1)
    seq2 = fetch_seq("1BRS", 2)
    if not seq1 or not seq2:
        return None
    by_chain = fetch_ca_pdb("1BRS")
    if by_chain is None:
        by_chain = fetch_ca_cif("1BRS")
    if by_chain is None:
        return None
    # Match contacting biological heterodimer (in 1BRS asymmetric unit: C[2:110] + F[0:89], min_dist=4.94A)
    if "C" in by_chain and "F" in by_chain and len(by_chain["C"]) == len(seq1) - 2 and len(by_chain["F"]) == len(seq2):
        c1, c2, off1 = "C", "F", 2
    else:
        c1 = next((c for c in sorted(by_chain) if len(by_chain[c]) == len(seq1)), None)
        c2 = next((c for c in sorted(by_chain) if len(by_chain[c]) == len(seq2)), None)
        off1 = 0
    if c1 is None or c2 is None:
        return {"chains": [seq1, seq2], "ca_coords": None, "resolved_idx": None}
    ca1 = np.asarray(by_chain[c1], dtype=np.float64)
    ca2 = np.asarray(by_chain[c2], dtype=np.float64)
    idx1 = np.arange(off1, off1 + len(ca1))
    idx2 = np.arange(len(ca2)) + len(seq1)
    return {
        "chains": [seq1, seq2],
        "chain_ids": [c1, c2],
        "ca_coords": np.vstack([ca1, ca2]),
        "resolved_idx": np.concatenate([idx1, idx2]),
    }


def extract_potential_minimize(
    dist_logits: np.ndarray,
    *,
    chain_breaks: tuple[int, ...] = (),
    n_steps: int = 800,
) -> tuple[np.ndarray, float]:
    """Minimize PairwiseEnergy from calibrated distogram logits and return (coords, elapsed_s)."""
    t0 = time.perf_counter()
    bin_centers = calibrate_bins(dist_logits)
    z = dist_logits - dist_logits.max(axis=-1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=-1, keepdims=True)
    d_mean = (probs * bin_centers).sum(axis=-1)
    d_sym = 0.5 * (d_mean + d_mean.T)
    np.fill_diagonal(d_sym, 0.0)
    x0 = classical_mds(d_sym)
    energy = PairwiseEnergy(bins=bin_centers, logits=dist_logits)
    coords, _ = minimize_fast(
        energy, x0, steps=n_steps, chain_weight=10.0, chain_breaks=chain_breaks
    )
    return coords, round(time.perf_counter() - t0, 3)


_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "BOOL": torch.bool,
}


def load_esmfold2_streaming_bf16(model_path: str, device: str = "cuda") -> EsmFold2Model:
    """Zero-mmap shard-by-shard loader that casts floats directly to GPU bfloat16."""
    cfg = AutoConfig.from_pretrained(model_path)
    with torch.device("meta"):
        model = EsmFold2Model(cfg)

    index_path = Path(model_path) / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(weight_map.values()))
    target_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    fp32_tokens = tuple(getattr(model, "_keep_in_fp32_modules_strict", ()) or ())

    # Build quick lookup from full tensor name -> (parent_module, leaf_attr, is_param, persistent_buf)
    target_map: dict[str, tuple[torch.nn.Module, str, bool, bool]] = {}
    for mod_name, mod in model.named_modules():
        prefix = f"{mod_name}." if mod_name else ""
        for pname in list(mod._parameters.keys()):
            target_map[prefix + pname] = (mod, pname, True, False)
        for bname in list(mod._buffers.keys()):
            persistent = bname not in getattr(mod, "_non_persistent_buffers_set", set())
            target_map[prefix + bname] = (mod, bname, False, persistent)

    for shard_idx, shard_name in enumerate(shards, start=1):
        shard_path = Path(model_path) / shard_name
        print(f"  Streaming shard {shard_idx}/{len(shards)}: {shard_name}...", flush=True)
        with open(shard_path, "rb", buffering=32 * 1024 * 1024) as f:
            hlen = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_start = 8 + hlen
            items = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
            items.sort(key=lambda kv: kv[1]["data_offsets"][0])
            max_bytes = max((v["data_offsets"][1] - v["data_offsets"][0]) for _, v in items) if items else 0
            buf = bytearray(max_bytes)
            for name, info in items:
                s_off, e_off = info["data_offsets"]
                size = e_off - s_off
                src_dtype = _SAFETENSORS_DTYPES[info["dtype"]]
                shape = info["shape"]
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                if numel == 0:
                    cpu_t = torch.empty(shape, dtype=src_dtype)
                else:
                    f.seek(data_start + s_off)
                    mv = memoryview(buf)[:size]
                    got = 0
                    while got < size:
                        n = f.readinto(mv[got:])
                        if not n:
                            raise EOFError(f"Unexpected EOF reading {name} from {shard_name}")
                        got += n
                    cpu_t = torch.frombuffer(buf, dtype=src_dtype, count=numel, offset=0).reshape(shape)
                    del mv
                keep_fp32 = any(tok in name for tok in fp32_tokens)
                out_dtype = src_dtype if (not cpu_t.is_floating_point() or keep_fp32) else target_dtype
                if out_dtype != src_dtype:
                    cpu_t = cpu_t.to(dtype=out_dtype)
                else:
                    cpu_t = cpu_t.clone()
                gpu_t = cpu_t.to(device=device)
                del cpu_t
                parent, attr, is_param, persistent = target_map[name]
                if is_param:
                    parent._parameters[attr] = torch.nn.Parameter(gpu_t, requires_grad=False)
                else:
                    parent.register_buffer(attr, gpu_t, persistent=persistent)
            del buf
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    # Materialize the only two buffers absent from the safetensors checkpoint
    rot_cls = type(model.esmc.rotary_emb)
    model.esmc.rotary_emb = rot_cls(model.esmc.config).to(device=device)

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain: {meta_left[:10]}")
    return model.eval()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Streaming ESMFold2 from {MODEL_PATH} to {device} ({dtype}) without mmap...", flush=True)
    t_load = time.perf_counter()
    model = load_esmfold2_streaming_bf16(MODEL_PATH, device=device)
    print(f"Model loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    results: dict = {
        "model": "biohub/ESMFold2.1-Cutoff2025",
        "device": device,
        "dtype": str(dtype),
        "single_chains": [],
        "complex_1brs": {},
        "perturbations_1ubq": [],
    }

    single_targets = ["1UBQ", "1CRN", "10FS", "10AF", "10CZ"]
    save_potentials_for = {"1CRN": ROOT / "1CRN_potentials.npz", "10FS": ROOT / "10FS_potentials.npz"}

    for pdb_id in single_targets:
        print(f"\n=== Single-chain target: {pdb_id} ===", flush=True)
        entry = fetch_entry_any_len(pdb_id)
        if entry is None:
            print(f"  SKIP {pdb_id}: fetch failed", flush=True)
            continue
        seq = entry["sequence"]
        true_ca = entry["ca_coords"]
        idx = entry["resolved_idx"]

        t0 = time.perf_counter()
        ca_v2, dist_logits, plddt_per_res, ptm, chain_breaks = extract_distogram_and_sample(
            seq, MODEL_PATH, steps=16, seed=0, model=model
        )
        t_v2 = round(time.perf_counter() - t0, 3)
        ca_v2 = np.asarray(ca_v2, dtype=np.float64)
        score_sde = score_entry(ca_v2[idx], true_ca, seq_len=len(seq))

        ca_pot, t_min = extract_potential_minimize(dist_logits, chain_breaks=chain_breaks)
        score_pot = score_entry(ca_pot[idx], true_ca, seq_len=len(seq))

        dm_sde = np.linalg.norm(ca_v2[idx][:, None] - ca_v2[idx][None], axis=-1)
        sde_pot_corr = round(float(distance_matrix_correlation(ca_pot[idx], dm_sde)), 4)

        row = {
            "pdb_id": pdb_id,
            "length": len(seq),
            "resolved_length": int(len(idx)),
            "plddt_mean": round(float(np.mean(plddt_per_res)), 4),
            "ptm": round(float(ptm), 4),
            "v2_sde_seconds": t_v2,
            "potential_min_seconds": t_min,
            "sde_sample": score_sde,
            "potential_min": score_pot,
            "sde_vs_potential_distmat_corr": sde_pot_corr,
        }
        results["single_chains"].append(row)
        print(
            f"  len={len(seq)} | pTM={row['ptm']:.3f} pLDDT={row['plddt_mean']:.3f} | "
            f"SDE TM={score_sde['tm_best_chirality']:.4f} RMSD={score_sde['rmsd_chirality_corrected']:.2f} | "
            f"Pot TM={score_pot['tm_best_chirality']:.4f} RMSD={score_pot['rmsd_chirality_corrected']:.2f} "
            f"dCorr={score_pot['distmat_corr_vs_crystal']:.4f}",
            flush=True,
        )

        if pdb_id in save_potentials_for:
            np.savez_compressed(
                save_potentials_for[pdb_id],
                pdb_id=pdb_id,
                sequence=seq,
                chain_breaks=np.array([], dtype=np.int32),
                bin_centers=calibrate_bins(dist_logits).astype(np.float32),
                distogram_logits=dist_logits.astype(np.float32),
                ca_sde=ca_v2.astype(np.float32),
                ca_potential=ca_pot.astype(np.float32),
                ca_crystal=true_ca.astype(np.float32),
                resolved_idx=idx.astype(np.int32),
                plddt_per_res=plddt_per_res.astype(np.float32),
                ptm=np.float32(ptm),
            )
            print(f"  Saved {save_potentials_for[pdb_id].name}", flush=True)

    # 2. Multi-chain complex: 1BRS (Barnase 110aa + Barstar 89aa)
    print("\n=== Multi-chain complex: 1BRS (Barnase + Barstar) ===", flush=True)
    comp = fetch_1brs_complex()
    if comp is not None:
        chains = comp["chains"]
        t0 = time.perf_counter()
        ca_comp_sde, dist_comp, plddt_comp, ptm_comp, breaks_comp = extract_distogram_and_sample(
            chains, MODEL_PATH, steps=16, seed=0, model=model
        )
        t_comp = round(time.perf_counter() - t0, 3)
        ca_comp_sde = np.asarray(ca_comp_sde, dtype=np.float64)
        ca_comp_pot, t_comp_min = extract_potential_minimize(
            dist_comp, chain_breaks=breaks_comp
        )
        total_len = sum(len(c) for c in chains)
        comp_out: dict = {
            "pdb_id": "1BRS",
            "chains": [len(c) for c in chains],
            "total_length": total_len,
            "chain_breaks": list(breaks_comp),
            "plddt_mean": round(float(np.mean(plddt_comp)), 4),
            "ptm": round(float(ptm_comp), 4),
            "v2_sde_seconds": t_comp,
            "potential_min_seconds": t_comp_min,
        }
        if comp["ca_coords"] is not None:
            idx_c = comp["resolved_idx"]
            true_c = comp["ca_coords"]
            # Also check inter-chain CA-CA distance correlation vs crystal
            brk = breaks_comp[0]
            sde_c = score_entry(ca_comp_sde[idx_c], true_c, seq_len=total_len)
            pot_c = score_entry(ca_comp_pot[idx_c], true_c, seq_len=total_len)
            dm_true_full = np.linalg.norm(true_c[:, None] - true_c[None], axis=-1)
            mask1 = idx_c < brk
            mask2 = idx_c >= brk
            inter_true = dm_true_full[np.ix_(mask1, mask2)]
            dm_sde_full = np.linalg.norm(ca_comp_sde[idx_c][:, None] - ca_comp_sde[idx_c][None], axis=-1)
            dm_pot_full = np.linalg.norm(ca_comp_pot[idx_c][:, None] - ca_comp_pot[idx_c][None], axis=-1)
            inter_sde = dm_sde_full[np.ix_(mask1, mask2)]
            inter_pot = dm_pot_full[np.ix_(mask1, mask2)]
            inter_corr_sde = round(float(np.corrcoef(inter_true.ravel(), inter_sde.ravel())[0, 1]), 4)
            inter_corr_pot = round(float(np.corrcoef(inter_true.ravel(), inter_pot.ravel())[0, 1]), 4)
            comp_out["sde_sample"] = sde_c
            comp_out["potential_min"] = pot_c
            comp_out["interchain_dist_corr_sde"] = inter_corr_sde
            comp_out["interchain_dist_corr_pot"] = inter_corr_pot
            print(
                f"  1BRS ({comp['chain_ids']}) len={comp_out['chains']} breaks={comp_out['chain_breaks']} | "
                f"pTM={comp_out['ptm']:.3f} | SDE TM={sde_c['tm_best_chirality']:.4f} "
                f"(inter-chain r={inter_corr_sde:.4f}) | Pot TM={pot_c['tm_best_chirality']:.4f} "
                f"(inter-chain r={inter_corr_pot:.4f})",
                flush=True,
            )
            np.savez_compressed(
                ROOT / "1BRS_complex_potential.npz",
                pdb_id="1BRS",
                sequence=":".join(chains),
                chain_breaks=np.array(breaks_comp, dtype=np.int32),
                bin_centers=calibrate_bins(dist_comp).astype(np.float32),
                distogram_logits=dist_comp.astype(np.float32),
                ca_sde=ca_comp_sde.astype(np.float32),
                ca_potential=ca_comp_pot.astype(np.float32),
                ca_crystal=true_c.astype(np.float32),
                resolved_idx=idx_c.astype(np.int32),
                plddt_per_res=plddt_comp.astype(np.float32),
                ptm=np.float32(ptm_comp),
            )
        results["complex_1brs"] = comp_out

    # 3. Matched-seed dynamic mutation trajectories on 1UBQ (I44A core, K48A surface)
    print("\n=== Matched-seed perturbation trajectories (1UBQ I44A, K48A) ===", flush=True)
    mutations = [
        ("I44A", 43, "I", "A"),  # 1-indexed 44 -> 0-indexed 43
        ("K48A", 47, "K", "A"),  # 1-indexed 48 -> 0-indexed 47
    ]
    for label, pos0, expected_wt, aa_mut in mutations:
        assert UBIQUITIN[pos0] == expected_wt, f"Expected {expected_wt} at {pos0}, got {UBIQUITIN[pos0]}"
        mut_seq = UBIQUITIN[:pos0] + aa_mut + UBIQUITIN[pos0 + 1 :]
        t0 = time.perf_counter()
        pert = perturb_trajectory(
            UBIQUITIN, mut_seq, MODEL_PATH, steps=16, seed=0, model=model
        )
        t_p = round(time.perf_counter() - t0, 3)
        rg_wt = float(np.sqrt(np.mean(np.sum((pert.wt_coords - pert.wt_coords.mean(0)) ** 2, axis=1))))
        rg_mut = float(np.sqrt(np.mean(np.sum((pert.mut_coords - pert.mut_coords.mean(0)) ** 2, axis=1))))
        entry_p = {
            "mutation": label,
            "pos0": pos0,
            "seconds": t_p,
            "ca_rmsd": round(float(pert.ca_rmsd), 4),
            "max_shift": round(float(pert.max_shift), 4),
            "max_shift_residue": int(pert.max_shift_residue),
            "site_shift": round(float(pert.per_residue_shift[pos0]), 4),
            "delta_rg": round(rg_mut - rg_wt, 4),
            "wt_plddt": round(float(pert.wt_plddt), 4),
            "mut_plddt": round(float(pert.mut_plddt), 4),
            "delta_plddt_mean": round(float(pert.mut_plddt - pert.wt_plddt), 4),
            "wt_ptm": round(float(pert.wt_ptm), 4),
            "mut_ptm": round(float(pert.mut_ptm), 4),
            "delta_ptm": round(float(pert.mut_ptm - pert.wt_ptm), 4),
        }
        results["perturbations_1ubq"].append(entry_p)
        print(
            f"  1UBQ {label}: RMSD={entry_p['ca_rmsd']:.3f}A | max_shift={entry_p['max_shift']:.3f}A (res {entry_p['max_shift_residue']}, site={entry_p['site_shift']:.3f}A) | "
            f"dRg={entry_p['delta_rg']:+.3f}A | dpLDDT={entry_p['delta_plddt_mean']:+.4f} | dPTM={entry_p['delta_ptm']:+.4f}",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
