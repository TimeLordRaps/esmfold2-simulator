"""Build an a3m MSA for a query sequence via local mmseqs2 + Swiss-Prot.

Pipeline (native mmseqs steps only; the Windows build's shell wrappers
cannot exec here): prefilter -> align -> convertalis (hits) -> fetch hit
sequences from the Swiss-Prot fasta -> Biopython pairwise alignment of
each hit to the query -> projection onto query coordinates -> a3m rows
(query first, '-' gaps, length == len(query)).

Paths via env: ESM_MMSEQS_BIN, ESM_SPROT_DB, ESM_SPROT_FASTA. Defaults
are repo-local under postcutoff_work/ (gitignored; ~600 MB). One-time
setup (no accounts or API keys anywhere in this pipeline):
  1. Download mmseqs2 Windows build (mmseqs-win64.zip from
     https://github.com/soedinglab/MMseqs2/releases) and extract to
     postcutoff_work/mmseqs/ (expects mmseqs/bin/mmseqs.exe inside).
  2. Download Swiss-Prot fasta from
     https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
     to postcutoff_work/uniprot_sprot.fasta (gunzip it).
  3. `mmseqs createdb uniprot_sprot.fasta sprotdb` in postcutoff_work/.
"""
import os
import subprocess
import sys
from pathlib import Path

from Bio import Align

REPO = Path(__file__).resolve().parents[1]
SESSION = Path(os.environ.get("ESM_MSA_WORKDIR", str(REPO / "postcutoff_work")))
MM = Path(os.environ.get("ESM_MMSEQS_BIN", str(SESSION / "mmseqs" / "mmseqs" / "bin" / "mmseqs.exe")))
SPROT_DB = Path(os.environ.get("ESM_SPROT_DB", str(SESSION / "sprotdb")))
SPROT_FASTA = Path(os.environ.get("ESM_SPROT_FASTA", str(SESSION / "uniprot_sprot.fasta")))

_aligner = Align.PairwiseAligner()
_aligner.mode = "global"
_aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
_aligner.open_gap_score = -11
_aligner.extend_gap_score = -1


def _load_sprot(wanted=None):
    """Load fasta sequences by ID. With ``wanted`` (set of IDs), only those
    sequences are kept — required for large DBs (UniRef30 subset) where
    loading every sequence would exhaust RAM."""
    seqs = {}
    name = None
    buf = []
    for line in open(SPROT_FASTA):
        if line.startswith(">"):
            if name and (wanted is None or name in wanted):
                seqs[name] = "".join(buf)
            name = line[1:].split("|")[1] if "|" in line[1:] else line[1:].split()[0]
            buf = []
        else:
            buf.append(line.strip())
    if name and (wanted is None or name in wanted):
        seqs[name] = "".join(buf)
    return seqs


def build_msa(query: str, tag: str, max_hits: int = 256, evalue: float = 1e-3) -> list[str]:
    work = SESSION / f"msa_{tag}"
    work.mkdir(exist_ok=True)
    qfa = work / "q.fasta"
    qfa.write_text(f">q\n{query}\n")
    def run(*args):
        r = subprocess.run([str(MM), *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"mmseqs {' '.join(args[:1])} failed: {r.stderr[-400:]}")
    run("createdb", str(qfa), str(work / "qdb"))
    run("prefilter", str(work / "qdb"), str(SPROT_DB), str(work / "prefdb"))
    run("align", str(work / "qdb"), str(SPROT_DB), str(work / "prefdb"), str(work / "aligndb"))
    run("convertalis", str(work / "qdb"), str(SPROT_DB), str(work / "aligndb"),
        str(work / "hits.m8"), "--format-output", "query,target,evalue,bits,pident,alnlen")
    hits = []
    for line in open(work / "hits.m8"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 3 and float(f[2]) <= evalue:
            hits.append(f[1])
    hits = hits[:max_hits]
    sprot = _load_sprot(wanted=set(hits))
    rows = [query]
    for acc in hits:
        hseq = sprot.get(acc)
        if not hseq:
            continue
        aln = _aligner.align(query, hseq)[0]
        # project hit onto query coordinates by walking aligned strings
        row = ["-"] * len(query)
        qa, ha = aln[0], aln[1]
        qi = 0
        for qc, hc in zip(qa, ha):
            if qc != "-":
                row[qi] = hc if hc != "-" else "-"
                qi += 1
        rows.append("".join(row))
    return rows


if __name__ == "__main__":
    seq = sys.argv[1]
    tag = sys.argv[2]
    rows = build_msa(seq, tag)
    print(f"MSA depth: {len(rows)}")
    for r in rows[:3]:
        print(r)
