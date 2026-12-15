---
title: ESM-Sim v2 Demo
emoji: 🌖
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
models:
  - TimeLordRaps/esm-sim
short_description: ESM-Sim v2 sampler + live 3D ubiquitin minimizer
---

# ESM-Sim v2 — Sampler-as-Simulator & Live Potential Explorer

Interactive demonstration of **ESM-Sim** (`TimeLordRaps/esm-sim`), extracting executable energy landscapes and diffusion-sampler dynamics from frozen Biohub ESMFold2.1 weights (`biohub/ESMFold2.1-Fast-Cutoff2025` and `biohub/ESMFold2.1-Cutoff2025`).

- **Live in-browser v1 minimization:** Fetches `ubiquitin_potentials.npz` from [`TimeLordRaps/esm-sim`](https://huggingface.co/TimeLordRaps/esm-sim), initializes via classical MDS, minimizes pairwise distogram energy $E(x) = \sum_{ij} -\log p_{ij}(d_{ij}(x))$ across selectable arms (`Fast`, `Large Single`, `Large MSA`, `Fast + Δ`), and renders an interactive 3D Cα trace.
- **Measured v2 sampler results:** Shows precomputed 16-step sampler head-to-head measurements and fail-closed SDP certificate status (`CERTIFIED` vs `INDETERMINATE`) from [`esmfold2-simulator`](https://github.com/TimeLordRaps/esmfold2-simulator).
