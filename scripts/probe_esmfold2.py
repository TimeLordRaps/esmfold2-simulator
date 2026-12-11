"""Probe ESMFold2.1-Fast-Cutoff2025 and dump extraction-relevant outputs.

Runs one sequence (default: ubiquitin, PDB 1UBQ) through the frozen
checkpoint and saves the distogram logits, pLDDT, and pTM to an .npz for
operator extraction. Requires CUDA + `esm` + `transformers>=4.56`.

Usage:
    python scripts/probe_esmfold2.py [--sequence SEQ] [--out PATH]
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
    parser.add_argument("--out", default="probe_output.npz")
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--num-sampling-steps", type=int, default=50)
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

    def to_np(v):
        return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

    arrays = {
        "plddt": to_np(output["plddt"]),
        "ptm": to_np(output["ptm"]),
    }
    # Distogram logits are the extraction target; key name follows the
    # checkpoint's output dict -- probe defensively and report what exists.
    for key in ("distogram_logits", "distogram", "logits"):
        if key in output:
            arrays[key] = to_np(output[key])
            print(f"found distogram output under key: {key} {arrays[key].shape}")
            break
    else:
        print(f"output keys: {sorted(output.keys())} (no distogram key found; see README)")

    out = Path(args.out)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
