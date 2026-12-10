"""Extract the three potentials needed for the MSA-delta correction.

Runs, for one sequence:
  1. Fast model, single sequence        -> logits_fast
  2. Large model, single sequence       -> logits_large_single
  3. Large model, MSA-conditioned       -> logits_large_msa

and saves all three plus the within-large-model delta. The delta is the
scientifically clean object (same architecture/head/binning, MSA is the
only difference); applying it to the Fast logits is the deployment
hypothesis tested by scripts/validate_delta.py.

Requires CUDA + `esm` + `transformers>=4.56` and a GPU window (the
CellGemma 8192-token run may be using it). CPU-only paths (delta math,
trace gates) run anywhere; this script is the only GPU-bound step.

Usage:
    python scripts/extract_delta.py --sequence SEQ --msa PATH.a3m --out delta_out.npz
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

FAST_MODEL_ID = os.environ.get("ESMFOLD2_FAST_MODEL_ID", "biohub/ESMFold2.1-Fast-Cutoff2025")
LARGE_MODEL_ID = os.environ.get("ESMFOLD2_LARGE_MODEL_ID", "biohub/ESMFold2.1-Cutoff2025")
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def _distogram(output: dict) -> np.ndarray:
    for key in ("distogram_logits", "distogram", "logits"):
        if key in output:
            v = output[key]
            arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
            return np.asarray(arr).reshape(-1, *np.asarray(arr).shape[-3:])
    raise KeyError(f"no distogram key in output; keys={sorted(output.keys())}")


def _bins_from_model(model) -> np.ndarray:
    """Distance-bin centers from the model config (required by validate_delta.py)."""
    cfg = getattr(model, "config", None)
    for attr in ("distogram_bins", "distance_bins", "bins"):
        value = getattr(cfg, attr, None)
        if value is not None:
            return np.asarray(value, dtype=np.float64)
    # Fallback: uniform bins over the checkpoint's documented range.
    # validate_delta.py checks Fast/large bin agreement before any delta
    # arithmetic, so a wrong fallback fails loudly rather than silently.
    print("WARNING: no distogram bins found in model config; using uniform fallback")
    return np.linspace(2.0, 22.0, 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=UBIQUITIN)
    parser.add_argument("--msa", default=None, help="path to .a3m MSA file for the large model")
    parser.add_argument("--out", default="delta_potentials.npz")
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--num-sampling-steps", type=int, default=50)
    args = parser.parse_args()

    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for the ESMFold2 forward passes")

    arrays: dict[str, np.ndarray] = {"sequence": np.asarray(args.sequence)}

    fast = EsmFold2Model.from_pretrained(FAST_MODEL_ID).eval().to("cuda")
    with torch.no_grad():
        out_fast = fast.infer_protein(
            args.sequence, num_loops=args.num_loops,
            num_sampling_steps=args.num_sampling_steps,
        )
    arrays["logits_fast"] = _distogram(out_fast)
    arrays["bins"] = _bins_from_model(fast)
    arrays["plddt_fast"] = out_fast["plddt"].detach().cpu().numpy()
    del fast
    torch.cuda.empty_cache()

    large = EsmFold2Model.from_pretrained(LARGE_MODEL_ID).eval().to("cuda")
    with torch.no_grad():
        out_single = large.infer_protein(
            args.sequence, num_loops=args.num_loops,
            num_sampling_steps=args.num_sampling_steps,
        )
        arrays["logits_large_single"] = _distogram(out_single)
        arrays["plddt_large_single"] = out_single["plddt"].detach().cpu().numpy()
        if args.msa:
            msa_text = Path(args.msa).read_text(encoding="utf-8")
            out_msa = large.infer_protein(
                args.sequence, msa=msa_text, num_loops=args.num_loops,
                num_sampling_steps=args.num_sampling_steps,
            )
            arrays["logits_large_msa"] = _distogram(out_msa)
            arrays["plddt_large_msa"] = out_msa["plddt"].detach().cpu().numpy()
            arrays["msa_delta"] = arrays["logits_large_msa"] - arrays["logits_large_single"]
    del large

    out = Path(args.out)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out}")
    for key, value in arrays.items():
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            print(f"  {key}: {value.shape} mean={float(value.mean()):.4f}")


if __name__ == "__main__":
    main()
