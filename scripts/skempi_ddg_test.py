"""SKEMPI ddG test: true mutant potentials vs experimental ddG_bind.

For 1BRS barnase (entity 1, L=110) and 1R0R ovomucoid (entity 2, L=51):
WT forward once per chain; per sampled mutation a mutant forward
(true mutant potential, not flattening); minimize WT and mutant
potentials from the WT MDS init; record
dE_fixed = E_mut(x_wt) - E_wt(x_wt), dE_relaxed, displacement RMSD.
Correlate with experimental ddG_bind = RT ln(Kd_mut/Kd_wt) from
SKEMPI 2.0 (public CSV, no registration:
https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv).

Mutation positions come from the SKEMPI PDB column (auth numbering),
mapped to entity-sequence positions via the mmCIF label_seq_id table.
Results: SKEMPI_RESULTS.md / skempi_results.json. Fully local.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers.models.esmfold2.modeling_esmfold2 import EsmFold2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combo_postcutoff import calibrate_bins, trunk_logits
from esmfold2_simulator.energy import PairwiseEnergy, minimize_fast
from esmfold2_simulator.geometry import classical_mds, fix_handedness, rmsd

LARGE_PATH = os.environ.get("ESM_LARGE_PATH", "biohub/ESMFold2.1-Cutoff2025")
WORKDIR = ROOT / "postcutoff_work"
SKEMPI = WORKDIR / "skempi_v2.csv"
OUT = ROOT / "skempi_results.json"
COMPLEXES = [("1BRS", 1), ("1R0R", 2)]
N_PER = 20


def fetch_seq(pdb, ent):
    with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{ent}", timeout=30) as r:
        poly = json.loads(r.read().decode())
    return poly.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "").replace("\n", "").strip()


def ddg(r):
    try:
        kd_mut = float(r["Affinity_mut_parsed"]); kd_wt = float(r["Affinity_wt_parsed"])
        if kd_mut > 0 and kd_wt > 0:
            T = float(r["Temperature"]) if r["Temperature"].strip() else 298.15
            return 8.314462618e-3 * T * math.log(kd_mut / kd_wt)
    except (ValueError, TypeError):
        pass
    return None


def auth_to_label_map(pdb):
    """auth_seq_id -> label_seq_id from the mmCIF atom_site loop (first chain)."""
    with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb}.cif", timeout=60) as r:
        text = r.read().decode()
    lines = text.split("\n")
    cols = None
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("_atom_site."):
            cols = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip().split(".")[-1])
                j += 1
            start = j
            break
    ix = {c: k for k, c in enumerate(cols)}
    mapping = {}
    for row in lines[start:]:
        parts = row.strip().split()
        if len(parts) != len(cols):
            continue
        try:
            auth = int(parts[ix["auth_seq_id"]])
            label = int(parts[ix["label_seq_id"]])
        except (ValueError, KeyError):
            continue
        mapping.setdefault(auth, label)
    return mapping


def sample_mutations(pdb, seq, n=N_PER):
    rows = list(csv.DictReader(open(SKEMPI, encoding="utf-8"), delimiter=";"))
    amap = auth_to_label_map(pdb)
    cands = []
    for r in rows:
        if r["#Pdb"].split("_")[0] != pdb:
            continue
        # PDB column: WT + chain + auth_pos + MUT (e.g. KA27A = K27A on chain A)
        m = r["Mutation(s)_PDB"].strip()
        mm = re.fullmatch(r"([A-Z])([A-Z])(\d+)([A-Z])", m)
        if not mm:
            continue
        wt, auth_pos, mut = mm.group(1), int(mm.group(3)), mm.group(4)
        pos = amap.get(auth_pos)
        if pos is None or not (1 <= pos <= len(seq)) or seq[pos - 1] != wt:
            continue
        d = ddg(r)
        if d is None or abs(d) >= 30:
            continue
        cands.append({"mutation": m, "pos": pos, "wt": wt, "mut": mut,
                      "ddg_exp": round(d, 3), "location": r["iMutation_Location(s)"]})
    seen = {}
    for c in cands:
        seen.setdefault(c["mutation"], c)
    cands = sorted(seen.values(), key=lambda c: c["ddg_exp"])
    if len(cands) <= n:
        return cands
    idx = np.linspace(0, len(cands) - 1, n).round().astype(int)
    return [cands[i] for i in sorted(set(idx))]


def energy_at(pot, coords):
    return float(pot.pair_energy(coords).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per", type=int, default=N_PER)
    args = parser.parse_args()

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    large = EsmFold2Model.from_pretrained(LARGE_PATH, torch_dtype=torch.bfloat16).eval().to("cuda")
    print("large loaded (bf16)", flush=True)
    for pdb, ent in COMPLEXES:
        key = f"{pdb}_e{ent}"
        if key in results:
            print(f"{key}: cached, skipping", flush=True)
            continue
        t0 = time.time()
        seq = fetch_seq(pdb, ent)
        muts = sample_mutations(pdb, seq, n=args.n_per)
        print(f"[{key}] L={len(seq)} sampled {len(muts)} mutations", flush=True)
        logits_wt = trunk_logits(large, seq)
        bins = calibrate_bins(logits_wt)
        pot_wt = PairwiseEnergy(bins, logits_wt)
        z = logits_wt - logits_wt.max(axis=-1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=-1, keepdims=True)
        expected = p @ bins
        x0 = classical_mds(expected)
        x0, _ = fix_handedness(x0, expected)
        x_wt, _ = minimize_fast(pot_wt, x0, steps=800, lr=0.05, chain_weight=10.0)
        e_wt_at_wt = energy_at(pot_wt, x_wt)
        recs = []
        for c in muts:
            mut_seq = seq[:c["pos"] - 1] + c["mut"] + seq[c["pos"]:]
            logits_mut = trunk_logits(large, mut_seq)
            pot_mut = PairwiseEnergy(bins, logits_mut)
            x_mut, _ = minimize_fast(pot_mut, x_wt, steps=800, lr=0.05, chain_weight=10.0)
            rec = dict(c)
            rec["dE_fixed"] = round(energy_at(pot_mut, x_wt) - e_wt_at_wt, 3)
            rec["dE_relaxed"] = round(energy_at(pot_mut, x_mut) - e_wt_at_wt, 3)
            rec["displacement_rmsd"] = round(rmsd(x_mut, x_wt), 3)
            recs.append(rec)
            print(f"  {c['mutation']:8s} loc={c['location']:3s} ddGexp={c['ddg_exp']:+7.2f} "
                  f"dEfix={rec['dE_fixed']:+9.2f} dErel={rec['dE_relaxed']:+9.2f} disp={rec['displacement_rmsd']:.3f}", flush=True)
        results[key] = {"pdb": pdb, "entity": ent, "length": len(seq),
                        "n_mutations": len(recs), "mutations": recs,
                        "wall_seconds": round(time.time() - t0, 1)}
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{key} done in {results[key]['wall_seconds']}s", flush=True)
    print("SKEMPI DONE", flush=True)


if __name__ == "__main__":
    main()
