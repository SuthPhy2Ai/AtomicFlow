# AtomicFlow

> **Quotient-Manifold Riemannian Flow for Direct Crystal Relaxation and Stability Discovery**

**AtomicFlow** is a generative flow model for crystal structure relaxation and thermodynamic stability prediction on [Matbench Discovery](https://matbench-discovery.materialsproject.org) (`test_task: IS2RE-SR`, `targets: E`). Rather than relaxing crystals through dozens to hundreds of gradient-based force and stress steps (such as FIRE or L-BFGS), AtomicFlow learns a direct geometric transport operator on the crystal quotient manifold—mapping unrelaxed structures to mechanical equilibrium in **5 forward-only flow steps** followed by **1 energy readout** (`6` forward passes total).

![AtomicFlow Force-Free Quotient-Manifold Flow and Shared Equivariant Trunk Architecture](assets/Fig_ForceFree_Paradigm.png)

*Unified shared-trunk architecture: a frozen 10-layer O(3)-equivariant `Seq-ASVD` backbone (`6` of `10` layers shared zero-copy, `58` scalar `0e` SVD blocks) drives 5-pass force-free quotient-manifold relaxation (Macro `K = 2` + SPD Riemannian Micro `K = 3`) followed by `1` terminal energy readout $`E_{\phi^*}(\hat{G}^*)`$ (`AtomicFlow`), while the same trunk also exposes analytical conservative gradients $`-\nabla_{\mathbf{r}}E_{\phi^*}`$ (`AtomicFlow-F`).*

## Method, Four-Stage Progressive Distillation & Trajectory Construction

### 1. Four-Stage Progressive Parent-Model Distillation (`Stages 1–4`)

![Four-Stage Progressive Parent-Model Distillation and Three-Mode Unified Deployment](assets/Fig_FourStage_Progressive_Distillation.png)

- **Shared Equivariant Architecture**: A single 10-layer O(3)-equivariant `Seq-ASVD` energy-functional backbone (`7.0 Å` radial cutoff) is shared directly across `312` parameter tensors (`6` frozen layers `[0, 2, 4, 6, 7, 8]`) with two lightweight geometric flow adapters inside one self-contained model: **Macro Quotient-Manifold Flow (`K = 2`)** on $`\mathcal{M}_N = (\mathbb{T}^{3N}/\mathbb{T}^3)\times\mathrm{Sym}^+(3)`$ and **SPD Riemannian Micro-Refinement Flow (`K = 3`)** with anisotropic stiffness, Kelvin/Mandel compliance, and neural secant memory.
- **Four Progressive Stages** (initialized from [Prophet-OAME-MBD](https://github.com/kairos-materials/prophet); no external teacher calls at inference):
  1. **Stage 1 (`L0 + L1`, 34k steps)**: Layer-wise reduced-rank SVD on **58 pure-`0e` matrices** (keeping all **90 O(3) operators intact**), calibrated on 40% near-equilibrium `MPtrj` DFT energies (`Pass A`) and `(2, 2, 2)` supercell 5-point `(0, ±δ, ±2δ)` anharmonic curvature (`FC2 + FC3 + FC4`, $`C_{ijkl}`$, `Pass B`) via **FP64 PCGrad** (`phonon F cosine = 0.9859`, `E MAE = 1.17 meV/atom`).
  2. **Stage 2 (`L2`, Permanent Freeze)**: Permanently freezes $`E_{\phi^*}`$ (`1.15 meV/atom` fixed-geometry validation MAE) and shares `312` equivariant backbone tensors directly with downstream flow adapters.
  3. **Stage 3 (`L3`, Macro `K = 2`, 6k steps)**: Trains Macro LoRA adapters with representation alignment (`REPA` `2→4, 4→8`), velocity/thermodynamic distillation, and short-bond Pauli/EOS barriers (`RMSD: 64.4 → 56.2 mÅ` on `N = 2,560`).
  4. **Stage 4 (`L4`, Micro `K = 3`, 10k steps)**: Trains SPD Riemannian Micro LoRA adapters inside the 16 mÅ O(3) DFT reconciliation tube with pre-distilled $`\hat{\mathbf{F}}_k, \hat{\boldsymbol{\sigma}}_k`$, $`\mathbf{M}_i^{-1}\in\mathrm{Sym}^+(3)`$, $`\mathbf{S}_6\in\mathrm{Sym}^+(6)`$, and secant memory $`\mathcal{H}_{k-1}`$ (`RMSD = 53.2 mÅ` on `N = 4,066`, `6/6` candidates improved).

### 2. Parent-Model Off-Equilibrium Trajectory Construction & Geodesic Dual-Basin DFT Splicing

![Parent-Model Off-Equilibrium Trajectory Construction and Geodesic Dual-Basin DFT Tail Splicing](assets/Fig_Trajectory_DualBasin_Construction.png)

- **Off-Equilibrium Perturbations**: Inverse climbing, `300–1000 K` thermal rattling (`60.8k` active `omat24_train_spliced` trajectories: `34.4k` OMat24 rattled + `26.3k` sAlex-val rattled), and `k = 1..5` cross-prototype elemental substitutions (`65.2k` trajectories) are relaxed offline under parent $`-\nabla E_{\mathrm{ref}}`$ and unwrapped onto $`\mathcal{M}_N`$.
- **Geodesic Dual-Basin DFT Tail Splicing**: Replaces terminal frames ($`\tau = 1`$) on $`\mathcal{M}_N`$ in the DFT stream ($`\mathcal{I}_{\mathrm{DFT}}`$, `72.8k`) with polar-aligned DFT minima $`(\mathbf{X}_{\mathrm{DFT}}^*, \mathbf{L}_0\mathbf{U}_{\mathrm{DFT}}^*)`$ inside a 16 mÅ O(3) reconciliation tube alongside teacher trajectories ($`\mathcal{I}_{\mathrm{teach}}`$, `136k`) and DFT static anchors (`864k`), eliminating surrogate–DFT basin drift (`1.07M` active records → `725,317` unique public DFT parents).

## Matbench Discovery Results (WBM 256,963 Crystals, MP2020)

| Subset | F1 | DAF | Precision | Recall | Accuracy | MAE (eV/atom) | RMSE (eV/atom) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unique Prototypes** | **0.922** | **6.192** | **0.943** | **0.903** | **0.977** | **0.020** | **0.071** | **0.852** |
| **Full Test Set** | **0.903** | **5.556** | **0.923** | **0.884** | **0.969** | **0.020** | **0.071** | **0.846** |

- **Geometry Optimization**: `RMSD AUC (@0.05 Å) = 0.742` (`0.7415`); `moyopy` symmetry match `81.35%` (`symprec=1e-2`) and `45.24%` (`symprec=1e-5`).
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

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Jie Xiong, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code is released under [MIT](LICENSE); model weights under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives in [`third_party/prophet/`](third_party/prophet/) under MIT (see [`LICENSE-THIRD-PARTY`](third_party/prophet/LICENSE-THIRD-PARTY)).
