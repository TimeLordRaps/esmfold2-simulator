"""ESM-Sim v2 generality validation: sampler-as-simulator across targets.

v1's shipped artifact was ubiquitin-only. v2 must be general: any
sequence in, structure (or fail-closed INDETERMINATE) out. This script
runs the v2 sampler (16 steps, the measured knee) on a diverse panel --
ubiquitin (self-consistency), 10FS (search failure, sampler rescues),
10AF (potential failure, sampler must NOT rescue), 10CZ (v1 success) --
and scores each against crystal. It also runs the fail-closed
sample+certify path on ubiquitin to record the certificate status.

GPU: bf16 trunk (fp32 is 200x slower, measured). One model load.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\esmfold2-simulator")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esmfold2_simulator import PairwiseEnergy, simulate_v2
from esmfold2_simulator.simulator_v2 import sample_structure
from validate_postcutoff import fetch_entry, score_entry

LARGE = r"E:\models\.cache\huggingface\hub\models--biohub--ESMFold2.1-Cutoff2025\snapshots\e87043bce82e0ad303d729a701d1f1e2cc225ff0"
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
PANEL = ["1UBQ", "10FS", "10AF", "10CZ"]


def main():
    from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

    model = EsmFold2Model.from_pretrained(LARGE, torch_dtype=torch.bfloat16).eval().to("cuda")
    print("large loaded", flush=True)

    for pid in PANEL:
        e = fetch_entry(pid)
        if e is None:
            print(f"{pid}: fetch failed", flush=True)
            continue
        seq, true_ca = e["sequence"], e["ca_coords"]
        idx = e.get("resolved_idx", np.arange(len(seq)))
        t0 = time.time()
        ca, plddt, ptm = sample_structure(seq, LARGE, steps=16, seed=0, model=model)
        dt = time.time() - t0
        res = score_entry(ca[idx], true_ca, seq_len=len(seq))
        print(
            f"{pid} L={len(seq)}: v2-sampler(16) TMbest={res['tm_best_chirality']:.3f} "
            f"TMdirect={res['tm_direct']:.3f} corr={res['distmat_corr_vs_crystal']:.3f} "
            f"plddt={plddt:.3f} ptm={ptm:.3f} wall={dt:.1f}s",
            flush=True,
        )

    # Fail-closed path on ubiquitin: sampler proposal + certificate.
    # Needs a PairwiseEnergy; build a coarse one from the sampler coords'
    # own distance distribution is circular -- instead use the shipped
    # ubiquitin potentials if present.
    npz_path = ROOT / "delta_potentials.npz"
    if npz_path.exists():
        z = np.load(npz_path)
        energy = PairwiseEnergy(bins=z["bins"], logits=z["logits_fast"])
        result = simulate_v2(
            UBIQUITIN, energy, model_path=LARGE, mode="sample_then_certify",
            steps=16, seed=0, tol=1.0, model=model,
        )
        print(
            f"1UBQ sample_then_certify: status={result.status} E={result.energy:.1f} "
            f"notes={result.notes}",
            flush=True,
        )
    else:
        print("delta_potentials.npz absent; skipping certificate path", flush=True)

    print("V2 GENERALITY DONE", flush=True)


if __name__ == "__main__":
    main()
