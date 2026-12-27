# WBFD: Wiener-Bridge Flow Distillation — E1 (ImageNet-256) & E3 (ImageNet-512) H200 Benchmark

Official production experiment suite comparing **Wiener-Bridge Flow Distillation (`WBFD`)** against strong 1-step Flow Matching distillation baselines under the **official OpenAI ADM evaluation protocol** on **ImageNet-256 (E1)** and **ImageNet-512 (E3)**.

## 1. Benchmark Suite & Teachers

| Suite | Dataset | Teacher (Published Reference) | Student (Isomorphic Warm-Start) | Methods / Variants Run |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | ImageNet 256×256 | Official `SiT-XL/2` (675M, Linear OT-CFM, CFG=1.5, ADM FID=2.06) + Frozen `sd-vae-ft-ema` *(identical teacher to FreeFlow-XL/2 & MeanFlow-XL/2)* | 675M `SiT-XL/2` | `wbfd`, `rectified_flow2`, `dmd2`, `mfd`, `diff_instruct` (100K steps = 20 ep @ BS=256) |
| **E3** | ImageNet 512×512 | Official NVlabs `EDM2-S*` (`edm2-img512-s-2147483-0.130.pkl` 280M + `edm2-img512-xs-0134217-0.125.pkl` 125M, Autoguidance=2.0, ADM FID=1.34) + Embedded StabilityVAE *(identical teacher to AYF-S in AYF Table 2 & FreeFlow Table 2)* | 280M `EDM2IsomorphicStudent` | `wbfd`, `rectified_flow2`, `dmd2`, `mfd`, `diff_instruct` (100K steps = 20 ep @ BS=256) |
| **Table 1 Ablation** | ImageNet 256×256 | Official `SiT-B/2` (130.5M, Linear OT-CFM, CFG=1.5) + Frozen `sd-vae-ft-ema` *(mirrors FreeFlow Table 1)* | 130.5M `SiT-B/2` | 14 unique WBFD variants across Panels (a)-(d) (30K steps @ BS=256) |

### Published Reference Numbers (FreeFlow CVPR 2026 Table 2 & AYF Table 2)
- **ImageNet-256 (1-NFE, 675M `SiT-XL/2` Teacher FID = 2.06)**:
  - `FreeFlow-XL/2`: **2.24** (20 ep / ~100K steps), **1.69** (300 ep)
  - Distillation (same `SiT-XL/2` teacher): `SDEI`: **2.46** (8-NFE) | `FACM`: **2.07** (2-NFE)
  - Trained from scratch / pretrained init: `MeanFlow-XL/2`: **3.43** (240 ep) | `DMF-XL/2`: **2.16** (880 ep) | `STEI`: **7.12** | `IMM-XL/2`: **7.77** (1x2 NFE) | `Shortcut-XL/2`: **10.60**
- **ImageNet-512 (1-NFE)**:
  - `AYF-S` (`EDM2-S*`, Teacher FID = 1.34): **3.32** (1-NFE), **1.70** (4-NFE)
  - `FreeFlow-XL/2` (`SiT-XL/2`, Teacher FID = 2.62): **3.01** (20 ep), **2.25** (200 ep)
  - `sCD-XXL` (`EDM2-XXL`, Teacher FID = 1.40): **2.28** | `sCD-XXL+VSD`: **2.16**

## 2. Official ADM Evaluation Protocol (Applied Uniformly to All 5 Methods & Teacher Oracle)

All methods on both E1 and E3 are evaluated under the exact same, scientifically standard top-tier protocol:
1. **Official OpenAI ADM Reference Statistics (`use_adm_ref: true`)**: Primary `fid` is computed against official 1.28M ImageNet-1K train statistics (`VIRTUAL_imagenet256_labeled.npz` for E1 and `VIRTUAL_imagenet512.npz` for E3), while `fid_val50k`, `clean_fid`, `sfid`, `fd_dinov2`, `cmmd`, `precision/recall`, `density/coverage`, and spectral fidelity are simultaneously reported against the 50K validation bundle.
2. **Exact Class-Balanced Sampling (`class_balanced: true`)**: Exactly **50 samples × 1,000 classes = 50,000 images** per evaluation seed (zero multinomial class-count variance).
3. **FP32 Final Inference & VAE Decoding (`eval_fp32: true`)**: Training runs at full H200 throughput (`bf16` + `torch.compile` on E1, `tf32` on E3), while final 50K evaluation runs strictly in `FP32` to eliminate quantization noise.
4. **Multi-EMA & Post-Hoc EMA Selection (`select_best_ema: true`)**: Maintains primary EMA (`0.9999`) alongside `0.999` and `0.9995` tracks (plus a Karras-style 50/50 Post-Hoc EMA synthesis candidate), screens all candidates on 10,000 class-balanced FP32 samples, saves `best_ema.pt`, and evaluates the selected model on full 50K samples.
5. **3-Seed ADM-FID Verification (`num_eval_seeds: 3`)**: Following `EDM`/`EDM2`/`sCM`, reports `fid` (seed 0), `fid_mean ± fid_std`, and `fid_best` across 3 independent class-balanced 50K seeds (`2026`, `2027`, `2028`).

## 3. Method Upgrades in This Release

- **`WBFD` ([wbfd.py](experiment/baselines/wbfd.py))**:
  - Full 100K-step (20-epoch @ BS=256, exact 1:1 FreeFlow 20-epoch budget) schedule on both E1 (`SiT-XL/2`, CFG=1.5) and E3 (`EDM2-S*`, Autoguidance=2.0).
  - Added native **Autoguidance cosine tapering** in `_eval_teacher_tapered` for E3 (`EDM2-S*`), preserving full guidance (`2.0`) across Stage 1 and smoothly tapering to `1.0` on the high-$s$ Stage 2 tail `[0.85, 0.95]`.
  - Exact unit-energy isotropic Wiener–Fisher spectral preconditioning (`wiener_preserve_energy: true`), unbiased `batch_std` normalization, and 50-step auxiliary pre-alignment.
- **`2-Rectified Flow` ([rectified_flow2.py](experiment/baselines/rectified_flow2.py))**:
  - Class-balanced **2nd-order Heun** teacher coupling pool (`100,000` pairs on E1 = 100/class; `50,000` pairs on E3 = 50/class, cached to disk in fp16).
  - **Logit-Normal timestep sampling** + **Pseudo-Huber loss** during Stage 1 Reflow (Lee et al., NeurIPS 2024).
  - **True Online Stage-2 2-RF Distillation** (Liu et al., ICLR 2023 Sec. 3.4): freezes the straightened Stage-1 `ema_student` and distills it online with infinite fresh prior noise $z_0 \sim \mathcal{N}(0, I)$ via 6-step 2nd-order Midpoint ODE integration, eliminating finite-pool memorization.
- **`EDM2` Precision Safety ([edm2.py](experiment/models/edm2.py))**:
  - Forces FP32/TF32 (`use_fp16 = False`, `force_fp32 = True`) inside NVlabs pickled EDM2 denoisers to eliminate FP16 gradient underflow during training and quantization artifacts during evaluation.

## 4. Quick Start on H200 SLURM Cluster

### Step 1: Prefetch Assets on a Login Node (with Internet)
```bash
conda activate haloattn
python slurm/prefetch.py --suite all
```

### Step 2: Submit All 10 Runs (5 E1 + 5 E3) with One Command
```bash
bash commands.txt
```

See [slurm/README.md](slurm/README.md) for dry-run verification, individual job commands, and checkpoint resume details.
