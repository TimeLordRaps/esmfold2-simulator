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

Each pass runs in its own subprocess and is saved incrementally, so a
failure in one pass never loses the others and VRAM is fully released
between models. Defaults are light (1 loop, 5 sampling steps): the
distogram logits come from the trunk, and the within-large-model delta
is computed under identical settings for both arms.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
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


def _parse_a3m(text: str, query: str) -> list[str]:
    """Parse .a3m rows aligned to the query (gaps/deletions stripped)."""
    rows: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if current:
                rows.append("".join(current))
            current = []
        elif line:
            current.append(line)
    if current:
        rows.append("".join(current))
    cleaned = []
    for row in rows:
        aligned = "".join(c for c in row if c not in "-.")
        if len(aligned) == len(query):
            cleaned.append(aligned)
    if not cleaned:
        raise ValueError("no .a3m rows align to the query length")
    return cleaned


def _run_pass(model_id: str, sequence: str, msa: str | None,
              num_loops: int, num_sampling_steps: int, out_path: Path) -> None:
    """One model, one forward pass, one file. Runs in this process when
    invoked with --worker; the parent spawns it as a subprocess."""
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for the ESMFold2 forward passes")

    model = EsmFold2Model.from_pretrained(model_id).eval().to("cuda")
    from transformers.models.esmfold2.protein_utils import prepare_protein_features

    features = prepare_protein_features(sequence, device=model.device)
    if msa:
        # infer_protein always injects a depth-1 msa feature, so an MSA
        # must replace that tensor and go through fold() directly.
        rows = _parse_a3m(Path(msa).read_text(encoding="utf-8"), sequence)
        res_type = features["res_type"][0]
        vocab = {aa: int(res_type[i]) for i, aa in enumerate(sequence)}
        unk = int(res_type[0])
        msa_tensor = torch.stack([
            torch.tensor([vocab.get(c, unk) for c in row], dtype=torch.long)
            for row in rows
        ]).to(model.device)
        features["msa"] = msa_tensor.unsqueeze(0)
        depth = msa_tensor.shape[0]
        features["msa_attention_mask"] = torch.ones(1, depth, len(sequence), dtype=torch.bool, device=model.device)
        features["has_deletion"] = torch.zeros(1, depth, len(sequence), dtype=torch.bool, device=model.device)
        features["deletion_value"] = torch.zeros(1, depth, len(sequence), dtype=torch.float32, device=model.device)
    with torch.no_grad():
        output = model.fold(**features, num_loops=num_loops,
                            num_sampling_steps=num_sampling_steps)
    arrays = {
        "logits": _distogram(output),
        "bins": _bins_from_model(model),
        "plddt": output["plddt"].detach().cpu().numpy(),
    }
    np.savez_compressed(out_path, **arrays)
    print(f"wrote {out_path}: logits {arrays['logits'].shape}, "
          f"plddt mean {float(arrays['plddt'].mean()):.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default=UBIQUITIN)
    parser.add_argument("--msa", default=None, help="path to .a3m MSA file for the large model")
    parser.add_argument("--out", default="delta_potentials.npz")
    parser.add_argument("--num-loops", type=int, default=1)
    parser.add_argument("--num-sampling-steps", type=int, default=5)
    parser.add_argument("--worker", default=None,
                        help="internal: run a single pass (model_id|msa|out.npz)")
    args = parser.parse_args()

    if args.worker:
        model_id, msa, out_path = args.worker.split("|", 2)
        _run_pass(model_id, args.sequence, msa or None,
                  args.num_loops, args.num_sampling_steps, Path(out_path))
        return

    out = Path(args.out)
    workdir = out.with_suffix(".parts")
    workdir.mkdir(exist_ok=True)
    passes = [
        ("fast", FAST_MODEL_ID, None),
        ("large_single", LARGE_MODEL_ID, None),
    ]
    if args.msa:
        passes.append(("large_msa", LARGE_MODEL_ID, args.msa))

    arrays: dict[str, np.ndarray] = {"sequence": np.asarray(args.sequence)}
    for name, model_id, msa in passes:
        part = workdir / f"{name}.npz"
        if not part.exists():
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--sequence", args.sequence,
                   "--num-loops", str(args.num_loops),
                   "--num-sampling-steps", str(args.num_sampling_steps),
                   "--worker", f"{model_id}|{msa or ''}|{part}"]
            print(f"pass {name}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
        data = np.load(part)
        arrays[f"logits_{name}"] = data["logits"]
        arrays[f"plddt_{name}"] = data["plddt"]
        if name == "fast":
            arrays["bins"] = data["bins"]
    if "logits_large_msa" in arrays:
        arrays["msa_delta"] = arrays["logits_large_msa"] - arrays["logits_large_single"]

    np.savez_compressed(out, **arrays)
    print(f"wrote {out}")
    for key, value in arrays.items():
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            print(f"  {key}: {value.shape} mean={float(value.mean()):.4f}")


if __name__ == "__main__":
    main()
