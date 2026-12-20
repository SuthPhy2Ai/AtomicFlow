# AtomicFlow

> **Quotient-Manifold Riemannian Flow for Direct Crystal Relaxation and Stability Discovery**

**AtomicFlow** is a generative flow model for crystal structure relaxation and thermodynamic stability prediction on [Matbench Discovery](https://matbench-discovery.materialsproject.org) (`test_task: IS2RE-SR`, `targets: E`). Rather than relaxing crystals through dozens to hundreds of gradient-based force and stress steps (such as FIRE or L-BFGS), AtomicFlow learns a direct geometric transport operator on the crystal quotient manifold—mapping unrelaxed structures to mechanical equilibrium in **5 forward-only flow steps** followed by **1 energy readout** (`6` forward passes total).

## Method & Training

- **Shared Equivariant Architecture (`62.2M` parameters)**: A single 10-layer $\mathrm{O}(3)$-equivariant `Seq-ASVD` backbone (`7.0 Å` radial cutoff) is shared in memory across two lightweight flow adapters and the terminal energy head:
  - **Macro Quotient-Manifold Flow ($K=2$)**: Coarse geometric transport on the periodic zero-CoM coordinate and log-Euclidean cell-strain quotient manifold.
  - **SPD Riemannian Micro-Refinement Flow ($K=3$)**: Unrolled Riemannian refinement that contracts residual atomic displacements and lattice strain into local equilibrium basins.
- **Decoupled Progressive Training**: Initialized from the public [Prophet-OAME-MBD](https://github.com/kairos-materials/prophet) backbone (pre-trained on `OMat24`, `ELEMENTA`, `MPtrj`, and `sAlex`), training proceeds in two decoupled phases:
  1. **Energy Trunk Fine-Tuning**: Adapt the shared `Seq-ASVD` trunk with localized 5-point anharmonic supervision and anti-overbinding regularization, then freeze trunk weights so subsequent flow training preserves energy readout accuracy.
  2. **Offline Flow Distillation**: Train the macro ($K=2$) and micro ($K=3$) flow adapters on offline `Prophet-OAME-MBD` relaxation trajectories and synthetic multi-element transmuted trajectories. The teacher model is used strictly offline during training and is not loaded at inference.
- **Leakage Prevention**: All pre-training, distillation, and calibration splits are filtered against WBM chemical formulas and Moyo/`spglib` structural prototypes to ensure zero test-set prototype overlap.

## Matbench Discovery Results (WBM 256,963 Crystals, MP2020)

| Subset | F1 | DAF | Precision | Recall | Accuracy | MAE (eV/atom) | RMSE (eV/atom) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unique Prototypes** | **0.921** | **6.195** | **0.943** | **0.899** | **0.976** | **0.020** | **0.071** | **0.852** |
| **Full Test Set** | **0.899** | **5.411** | **0.926** | **0.875** | **0.967** | **0.020** | **0.071** | **0.845** |

- **Geometry Optimization**: `RMSD AUC (@0.05 Å) = 0.7408`; `moyo` symmetry match `81.35%` (`symprec=1e-2`) and `46.98%` (`symprec=1e-5`).
- **Compute**: Trained for `29.5 h/GPU` (`2` GPUs) and evaluated across all `256,963` WBM crystals in `1,670.26 GPU-s` (`6.50 ms/crystal` per GPU, `float32`) on `NVIDIA RTX PRO 6000 Blackwell`.

## Quickstart

### 1. Installation

```bash
git clone https://github.com/SuthPhy2Ai/AtomicFlow.git
cd AtomicFlow
pip install -r requirements.txt && pip install --no-deps -e .
```

### 2. Download Checkpoint

Download `autonomous_champion.pt` from [Figshare (`doi:10.6084/m9.figshare.35321887.v1`)](https://doi.org/10.6084/m9.figshare.35321887.v1):

```bash
mkdir -p checkpoints
curl -L https://ndownloader.figshare.com/files/72590194 -o checkpoints/autonomous_champion.pt
```

### 3. Inference & Benchmark Evaluation

```bash
# Single-crystal relaxation & energy readout (defaults to a perturbed Si cell, or pass --input structure.cif)
python scripts/run_single_crystal_demo.py \
  --checkpoint ./checkpoints/autonomous_champion.pt \
  --device auto

# Full WBM (256,963 crystals) evaluation (supports multi-GPU sharding via --num-shards N --shard-id i)
python scripts/65_eval_v50_wbm_autonomous.py \
  --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out \
  --device cuda:0 --resume
```

## Checkpoint & Benchmark Archive

All release artifacts are archived on Figshare at [`doi:10.6084/m9.figshare.35321887.v1`](https://doi.org/10.6084/m9.figshare.35321887.v1):

| File | Description | Size | MD5 | Link |
| :--- | :--- | ---: | :--- | :--- |
| `autonomous_champion.pt` | Standalone model checkpoint | 248.5 MB | `f16a9e1ec8e505c4aceb30005f921d8d` | [Download](https://ndownloader.figshare.com/files/72590194) |
| `2026-12-14-discovery.csv.gz` | WBM formation energy predictions | 1.32 MB | `7626d4cb99740090089cdd10b9cbb0f3` | [Download](https://ndownloader.figshare.com/files/72590185) |
| `2026-12-14-geo-opt.jsonl.gz` | WBM relaxed crystal structures | 155.2 MB | `858222fa0b6d7d7464f76f64c8dcb504` | [Download](https://ndownloader.figshare.com/files/72590191) |
| `2026-12-14-discovery-run-info.json` | Evaluation environment & runtime metadata | 1.18 KB | `dc5541555615ee0c9cc5d15f9cdb3585` | [Download](https://ndownloader.figshare.com/files/72590188) |
| `AtomicFlow_WBM_2026-12-14_MGI.pdf` | Technical summary report | 184.1 KB | `c7d9925a1b2991e0f667c827cc8df162` | [Download](https://ndownloader.figshare.com/files/72590179) |

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code is released under [MIT](LICENSE); model weights under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives in [`third_party/prophet/`](third_party/prophet/) under MIT (see [`LICENSE-THIRD-PARTY`](third_party/prophet/LICENSE-THIRD-PARTY)).
