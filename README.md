# AtomicFlow

> **Force-Free Crystal Relaxation via Quotient-Manifold Riemannian Flow** （Not a Traditional Iterative Force Field）

**AtomicFlow** is a standalone **generative flow model** (`62,248,732` unique parameters, single `238 MB` checkpoint) for crystal structure relaxation and thermodynamic stability discovery on **Matbench Discovery** (`test_task: IS2RE-SR`, `targets: E`).

**Why Flow Instead of Traditional MLIPs?** Traditional machine-learning interatomic potentials (MLIPs) relax crystals by repeatedly differentiating energy for forces and stresses ($-\nabla E$) across dozens to hundreds of iterative FIRE/LBFGS steps. **AtomicFlow requires zero forces for structure relaxation**: it learns a direct geometric flow operator on the crystal quotient manifold that transports unrelaxed structures straight to mechanical equilibrium in **5 forward-only flow passes** (`0` force evaluations, `0` FIRE steps, `0` autograd passes), followed by **1 terminal autonomous energy readout** (`6` forward passes total, `6.50 ms/crystal` on a single NVIDIA RTX PRO 6000 GPU; `3.25 ms/crystal` across 2 GPUs).

## Architecture, Teacher & Training

- **Teacher & Initialization**: Initialized from the public **[Prophet-OAME-MBD](https://github.com/kairos-materials/prophet)** backbone (pre-trained on `OMat24`, `ELEMENTA`, `MPtrj`, and `sAlex`, with WBM overlap removed from `ELEMENTA`). `Prophet-OAME-MBD` serves as the offline relaxation trajectory teacher during training; **at inference, zero teacher weights are loaded and zero teacher/force calls are made** (enforced by `ZeroTeacherFirewall(strict=True)`).
- **Shared-Trunk Design**: A single 10-layer $\mathrm{O}(3)$-equivariant `Seq-ASVD` energy trunk is shared zero-copy in memory across two lightweight flow adapters and the terminal energy readout (`62.25M` deduplicated parameters total).
- **4-Stage Progressive Decoupled Training** (`2× NVIDIA RTX PRO 6000 Blackwell`, `29.5 h/GPU`):
  1. **Energy Trunk Healing**: Fine-tune the 10-layer `Seq-ASVD` energy trunk on non-WBM structures with localized 5-point anharmonic supervision and anti-overbinding regularization.
  2. **Zero-ULP Trunk Lock**: Freeze and lock the shared trunk weights so downstream flow training never degrades energy readout accuracy.
  3. **Macro Quotient-Manifold Flow ($K=2$)**: Distill a 2-step coarse geometric transport adapter on the periodic zero-CoM and log-Euclidean cell-strain quotient manifold from non-WBM `Prophet-OAME-MBD` relaxation trajectories and synthetic multi-element transmuted trajectories.
  4. **SPD Riemannian Micro-Refinement Flow ($K=3$)**: Train a 3-step unrolled SPD Riemannian refinement adapter to contract residual atomic displacements and cell strain into local equilibrium basins.
- **Zero WBM Leakage**: All training trajectories and calibration splits are verified on disk against WBM formula and Moyo/spglib prototype filters (zero WBM prototype overlap).

## Matbench Discovery Results (WBM 256,963 Crystals, MP2020)

| Subset | F1 | DAF | Precision | Recall | Accuracy | MAE (eV/atom) | RMSE (eV/atom) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unique Prototypes** | **0.921** | **6.195** | **0.943** | **0.899** | **0.976** | **0.020** | **0.071** | **0.852** |
| **Full Test Set** | **0.899** | **5.411** | **0.926** | **0.875** | **0.967** | **0.020** | **0.071** | **0.845** |

- **Geometry Optimization**: `RMSD AUC (@0.05 Å) = 0.7408`, `moyo (symprec=1e-2) = 81.35%`, `moyo (symprec=1e-5) = 46.98%`.
- **Runtime**: `1670.26 s` for all 256,963 WBM crystals on 2× RTX PRO 6000 GPUs (`float32`, 0 FIRE steps).

## Quickstart

```bash
git clone https://github.com/SuthPhy2Ai/AtomicFlow.git
cd AtomicFlow
pip install -r requirements.txt && pip install --no-deps -e .
```

Download `autonomous_champion.pt` (`238 MB`) from [Figshare (`doi:10.6084/m9.figshare.35321887`)](https://doi.org/10.6084/m9.figshare.35321887.v1) into `./checkpoints/`:

```bash
# Single-crystal relaxation & energy readout demo
python scripts/run_single_crystal_demo.py --checkpoint ./checkpoints/autonomous_champion.pt --device auto

# Full WBM (256,963 crystals) autonomous evaluation
PYTHONPATH=.:third_party/prophet python scripts/65_eval_v50_wbm_autonomous.py \
  --mode autonomous --autonomous-bundle ./checkpoints/autonomous_champion.pt \
  --output-dir ./wbm_eval_out --device cuda:0 --num-shards 2 --shard-id 0 --resume
```

### Companion Figshare Deposit ([`10.6084/m9.figshare.35321887`](https://doi.org/10.6084/m9.figshare.35321887))

| File | Size | MD5 | Direct Download |
| :--- | ---: | :--- | :--- |
| `autonomous_champion.pt` | 248,547,877 B | `f16a9e1ec8e505c4aceb30005f921d8d` | [Download](https://ndownloader.figshare.com/files/72590194) |
| `2026-12-14-discovery.csv.gz` | 1,324,404 B | `7626d4cb99740090089cdd10b9cbb0f3` | [Download](https://ndownloader.figshare.com/files/72590185) |
| `2026-12-14-discovery-run-info.json` | 1,179 B | `dc5541555615ee0c9cc5d15f9cdb3585` | [Download](https://ndownloader.figshare.com/files/72590188) |
| `2026-12-14-geo-opt.jsonl.gz` | 155,231,766 B | `858222fa0b6d7d7464f76f64c8dcb504` | [Download](https://ndownloader.figshare.com/files/72590191) |
| `AtomicFlow_WBM_2026-12-14_MGI.pdf` | 184,148 B | `c7d9925a1b2991e0f667c827cc8df162` | [Download](https://ndownloader.figshare.com/files/72590179) |

## Authors & License

**Authors**: Tianhao Su (`thsu0407@gmail.com`), Musen Li, Zeyun Gao, Shunbo Hu, Tong-Yi Zhang — *Materials Genome Institute, Shanghai University*.

**License**: Code under [MIT](LICENSE); model checkpoint under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode); vendored `prophet` primitives in [`third_party/prophet/`](third_party/prophet/) under MIT (see [`LICENSE-THIRD-PARTY`](third_party/prophet/LICENSE-THIRD-PARTY)).
