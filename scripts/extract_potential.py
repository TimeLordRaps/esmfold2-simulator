"""Extract a PairwiseEnergy from ESMFold2.1-Fast-Cutoff2025 for one sequence.

Runs the frozen checkpoint, saves distogram logits + confidence outputs,
and (optionally) builds the PairwiseEnergy and reports its expected-distance
matrix summary. This is step 1 of the pipeline (specification); compilation
and measured-structure validation follow.

Requires CUDA + `esm` + `transformers>=4.56`. The 8192-token CellGemma run
may be using the GPU -- this script will contend for it; run only when the
GPU is free or accept slower inference.

Usage:
    python scripts/extract_potential.py --sequence SEQ --out PATH.npz
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

MODEL_ID = os.environ.get("ESMFOLD2_MODEL_ID", "biohub/ESMFold2.1-Fast-Cutoff2025")
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=UBIQUITIN)
    parser.add_argument("--out", default="potential_ubiquitin.npz")
    parser.add_argument("--num-loops", type=int, default=1)
    parser.add_argument("--num-sampling-steps", type=int, default=5)
    args = parser.parse_args()

    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for the ESMFold2 forward pass")
    model = EsmFold2Model.from_pretrained(MODEL_ID).eval().to("cuda")
    with torch.no_grad():
        output = model.infer_protein(
            args.sequence,
            num_loops=args.num_loops,
            num_sampling_steps=args.num_sampling_steps,
        )
    print(f"pLDDT mean: {float(output['plddt'].mean()):.3f}, pTM: {float(output['ptm'].mean()):.3f}")
    print(f"output keys: {sorted(output.keys())}")

    def to_np(v):
        return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

    arrays = {
        "plddt": to_np(output["plddt"]),
        "ptm": to_np(output["ptm"]),
        "sequence": np.asarray(args.sequence),
    }
    for extra in ("pae", "iptm", "sample_atom_coords"):
        if extra in output:
            arrays[extra] = to_np(output[extra])
    dist_key = None
    for key in ("distogram_logits", "distogram", "logits"):
        if key in output:
            arrays[key] = output[key].detach().cpu().numpy()
            dist_key = key
            print(f"distogram under key {key}: {arrays[key].shape}")
            break
    if dist_key is None:
        print("WARNING: no distogram key in output; potential extraction blocked on API shape. Saved confidence outputs only.")

    out = Path(args.out)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
