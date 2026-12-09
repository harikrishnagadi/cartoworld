# Fake Worlds of World Models
### Cartographic Dual-Memory Grounding for Real-World Video Simulation (`CartoWorld`)

> **Zero-Hallucination, Metric-Scale, GIS-Editable Real-World Video Generation from 100% Open Data**  
> *Working Paper & Research Prototype — Hari Krishna Gadi (Chair of Cartography & Visual Analytics, Technical University of Munich)*

[![Target Venues](https://img.shields.io/badge/Targets-ICML%202027%20%7C%20ICCV%202027-blue)](docs/COLLABORATOR_PROPOSAL.md)
[![Paper Draft PDF](https://img.shields.io/badge/Paper%20Draft-PDF-red)](paper/fake_worlds_of_world_models.pdf)
[![Proposal Slides PDF](https://img.shields.io/badge/Proposal%20Slides-PDF-purple)](slides/project_proposal_slides.pdf)
[![Backbone](https://img.shields.io/badge/Backbone-Wan2.1--VACE--1.3B%20%2B%20ZeroRICE-green)](docs/ARCHITECTURE.md)
[![Data](https://img.shields.io/badge/Data-100%25%20Open%20(OSM%20%2F%20LoD2%20%2B%20Open%20Video)-orange)](#open-data-pipeline)

> **Quick Links for Collaborators:**
> - **Working Paper Draft (PDF + LaTeX):** [`paper/fake_worlds_of_world_models.pdf`](paper/fake_worlds_of_world_models.pdf) ([`.tex`](paper/fake_worlds_of_world_models.tex))
> - **Project Proposal & Compute-Ask Slide Deck (9-Slide 16:9 PDF):** [`slides/project_proposal_slides.pdf`](slides/project_proposal_slides.pdf)
> - **Detailed Research Plan & Ablation Matrix:** [`docs/COLLABORATOR_PROPOSAL.md`](docs/COLLABORATOR_PROPOSAL.md)

---

## 1. The Research Problem

Modern generative video world models generate *plausible* streets, **not *the* real world**: whenever camera viewpoints diverge or covisibility drops, they hallucinate fictional roads and buildings and suffer from arbitrary monocular scale. Conversely, explicit 3D reconstruction methods (3D Gaussian Splatting, proprietary AV HD maps) preserve metric geometry where densely scanned, **but break down under sparse views, fail to generalize zero-shot to unseen cities, and cannot be dynamically simulated or GIS-edited.**

**CartoWorld bridges this exact gap** — functioning as **Spatial RAG for World Models** using **zero LiDAR, zero proprietary HD maps, and zero per-scene 3DGS optimization**:

| Paradigm | Metric Scale & Real Place | Zero-Shot Unseen City | Sparse Views / `90°–180°` Turns | Dynamic Video & GIS Map Editing |
|---|:---:|:---:|:---:|:---:|
| Pure Generative Video World Models *(e.g. Atlas)* | No | Visual prior only | Hallucinates unseen streets | Video only (no GIS editability) |
| Explicit 3DGS / Proprietary HD Maps *(e.g. Vega / AV)* | Yes (where scanned) | No | Brittle warping artifacts | Static geometry (manual mesh edit) |
| **CartoWorld (Ours)** | **Yes (WGS84 / ENU)** | **Yes (100% Open Data)** | **Yes (`ZeroRICE` + 3D Map)** | **Yes (12-FPS HD + GIS Edits)** |

---

## 2. Core Method: Dual-Memory Cartographic Grounding + `ZeroRICE`

CartoWorld adapts a frozen pretrained video diffusion transformer (`Wan2.1-VACE-1.3B`, **14.87M trainable parameters**) to fuse two complementary memories of a real physical place:

1. **Symbolic Metric Prior (Open 3D Cartography):** Perspective-projected 3D OpenStreetMap (and CityGML LoD2 where available) rendered into the exact metric target camera trajectory — providing global topology, scale, zero-covisibility fallback, and direct **GIS vector editability** (demolish/infill buildings, shift lanes).
2. **Static Episodic Visual Memory (`R_1..R_k`):** Wide-baseline posed street views retrieved from *disjoint* captures/timestamps (`0%` target-frame copy shortcuts). A frozen `SegFormer-B2` masks out transient dynamic agents (cars, trucks, buses, cyclists, pedestrians) in latent space while **preserving permanent static street furniture** (facades, poles, traffic lights, signs, trees).
3. **Zero-Init `SE(3)` Ray-Frame Attention (`ZeroRICE`):** Inspired by World Labs' RICE, we attach lightweight zero-initialized geometric Q/K projections (`4.64M` params across 21 self-attention blocks) computing exact `SE(3)`-invariant per-patch ray transforms `q_i T_i^{-1} T_j k_j^T` with per-camera intrinsics `K` inside native `144`-dim FlashSDPA — achieving **zero Step-0 disruption** to the pretrained video backbone.
4. **Decoupled Geometry / Memory CFG:** Using an orthogonal reflection null camera `S = diag(1, 1, 1, -1)` (`det = -1`) plus joint map/memory dropout during training enables independent inference guidance over **3D cartographic geometry (`w_geo`)** and **real-place visual appearance (`w_ref`)**.

```mermaid
flowchart LR
    A["Open 3D Cartography\n(OSM / CityGML LoD2)"] -->|"Metric Projection\n(Exact K, SE(3)) "| C["Wan2.1-VACE-1.3B\n(Frozen Backbone + LoRA)"]
    B["Wide-Baseline Street Views\n(R_1..R_k, Zero I_0)"] -->|"SegFormer Dynamic\nAgent Masking"| C
    P["Metric Camera Trajectory\n& Per-View Intrinsics K"] -->|"21-Layer ZeroRICE\nSE(3) Ray-Frame Attn"| C
    C -->|"Decoupled\n(w_geo, w_ref) CFG"| D["Clean 12-FPS 832x480\nReal-Place Video"]
    A -.->|"GIS Vector Edit\n(Demolish / Infill)"| C
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full mathematical details.

---

## 3. Preliminary Single-L4 Proof-of-Concept Results

Even at **early prototype scale (only 25–50 optimizer steps on a single 24 GB Colab L4 GPU, `141` training clips, native `832×480` 16:9 @ `12 FPS`, zero `I_0` given)**, CartoWorld demonstrates crisp geometry lock, zero horizontal motion smearing, and clean dynamic-agent separation on **strictly held-out scenes** (`Boston Seaport scene-0103` & `Singapore Queenstown scene-0796`):

### 3.1 Held-Out Quantitative Trajectory (Boston Seaport + Singapore Queenstown)

| Checkpoint (Single L4 GPU) | Held-Out `val_fm` ↓ | Mean PSNR ↑ | VGG-LPIPS ↓ | Color ΔE ↓ | Mean mIoU ↑ (Boston Clips 1–3) |
|---|:---:|:---:|:---:|:---:|:---:|
| Step 0 (`ZeroRICE` init) | `0.3624` | — | — | — | — |
| **Step 25 (~7 min train)** | `0.1249` | `15.49 dB` | `1.4186` | `9.96` | `61.2%` (`73.0–89.1%`) |
| **Step 50 (~15 min train)** | **`0.1163`** | `15.43 dB` | **`1.4077`** | **`9.41`** | **`63.7%` (`75.8–91.7%`)** |

### 3.2 `1:1` Native `832×480` Held-Out Boston Seaport Generation (Step 50, Zero `I_0`)
*Left: Pure Overpass 3D OSM input · Middle: CartoWorld `ZeroRICE` output (native `832×480`) · Right: Real `12-FPS` GT (never given)*

![Held-out Boston Seaport 832x480 Generation](assets/boston_seaport_832x480.jpg)

### 3.3 Pipeline Verification: `<5 cm` Pose-to-OSM Lock & SegFormer Dynamic Masking
*Top: 50/50 SLAM-to-3D OSM alignment across Boston & Singapore · Bottom: SegFormer masking transient vehicles/pedestrians (red → latent `0`) while keeping static buildings, curbs, poles, and trees.*

![SLAM to OSM Alignment QA](assets/slam_osm_alignment_qa.jpg)
![SegFormer Dynamic Masking QA](assets/segformer_dynmask_qa.jpg)

### 3.4 Counterfactual Camera Control & GIS Map-Editable Urban Simulation (Held-Out Boston Seaport)
*Row 1: Original held-out trajectory (`0` `I_0`) · Row 2: Counterfactual `+3.5 m` lateral lane shift (`L1 = 15.2`) · Row 3: Counterfactual `+25°` smooth right turn (`L1 = 25.9`) · Row 4: **GIS Map Edit — inserting a new `28 m` building polygon into OSM** (`L1 = 25.4`), synthesized coherently in Boston red-brick style via native latent-zero reference masking.*

![Boston Counterfactuals & GIS Map Edit](assets/boston_counterfactuals_and_mapedit.jpg)

### 3.5 Proof-of-Concept `12-FPS` Videos (H.264 MP4)

| Demo Video (12-FPS H.264, `0` `I_0`) | Description | Link |
|---|---|---|
| **2×2 Counterfactual & GIS Map-Edit Reel** | Original · `+3.5 m` Lane Shift · `+25°` Right Turn · Insert `28 m` Building (Boston Seaport) | [`boston_counterfactuals_and_mapedit_2x2.mp4`](assets/videos/boston_counterfactuals_and_mapedit_2x2.mp4) |
| **Held-Out Boston Clip 3 vs. Real GT** | Side-by-side (`CartoWorld Left` \| `Real GT Right`), `18.90 dB` PSNR, `91.7%` mIoU | [`boston_seaport_clip3_vs_gt.mp4`](assets/videos/boston_seaport_clip3_vs_gt.mp4) |
| **Held-Out Boston Clip 1 vs. Real GT** | Side-by-side archway corridor (`Step 75`), `76.1%` mIoU, zero ghost cars | [`boston_seaport_clip1_vs_gt.mp4`](assets/videos/boston_seaport_clip1_vs_gt.mp4) |
| **Held-Out Singapore Queenstown vs. Real GT** | Tree-lined avenue with zero OSM buildings reconstructed via `ZeroRICE` + refs | [`singapore_queenstown_vs_gt.mp4`](assets/videos/singapore_queenstown_vs_gt.mp4) |

### 3.6 Multi-Clip Held-Out Storyboard (Boston Seaport + Singapore Queenstown)
![Held-out 6-clip Storyboard](assets/heldout_storyboard.jpg)

---

## 4. Honest Current Limitations & Immediate Roadmap

This repo intentionally reflects our **current clean architecture only** (earlier exploratory baselines/ablations will be added cleanly as reproducible ablation configs). Two concrete engineering improvements are already queued for our next iteration:

1. **Explicit VACE Validity Masks for Dynamic Reference Pixels:** Currently, masked cars/pedestrians are zeroed in reference latents (`z_ref[dyn] = 0`) while leaving VACE's binary mask at `0`, which can create small fuzzy patches near masked curbs (visible on the right curb in the Step-50 Boston frame). Setting `mask = 1` on dynamic ref pixels lets the model explicitly ignore occluded areas and pull static background from other views or 3D OSM.
2. **Soft Cartographic Prior (Preventing Noisy OSM From Overriding Real Views):** Pure Overpass OSM lacks exact building heights (`LoD1` defaults) and can have `0.5–2 m` footprint drift. Adding **map-tier dropout (CityGML LoD2 / LoD1 OSM / map-off) + map jitter** ensures `ZeroRICE` visual memory overrides coarse OSM errors wherever real photos exist, while 3D maps govern unseen corners and GIS edits. *(Note: the spherical-vs-meridional `M_PER_DEG_LAT` projection discrepancy observed in the first run is already fixed in `cartoworld/geometry.py`.)*

---

## 5. Looking for Collaborators & Compute Partners

We are targeting **ICML 2027 / ICCV 2027** and looking for academic/industry collaborators and GPU compute (`4–8× A100/H100` for ~1 week) to scale this clean prototype into a landmark open-data benchmark (`nuScenes` + `KITTI-360` + Bavaria LoD2 + Boston BPDA 3D) with full controlled ablations (`Views-only` vs. `Map-only` vs. `3DGS-warped` vs. `CartoWorld`, `Plücker` vs. `ZeroRICE`).

See **[docs/COLLABORATOR_PROPOSAL.md](docs/COLLABORATOR_PROPOSAL.md)** for the full paper structure, ablation matrix, and compute plan.

---

## 6. Repository Structure & Quickstart

```text
cartoworld/
├── cartoworld/
│   ├── geometry.py        # Exact metric ENU/WGS84 camera poses + per-camera K + ZeroRICE ray frames
│   ├── rice_attention.py  # Zero-Init SE(3) Ray-Frame Attention (144-dim FlashSDPA)
│   ├── cartography.py     # Pure open 3D OSM perspective renderer + GIS infill/edit utilities
│   ├── masking.py         # SegFormer dynamic-agent reference masker + 5-class static layout mIoU
│   └── metrics.py         # VGG perceptual distance, PSNR, Color ΔE, Laplacian sharpness
├── scripts/
│   ├── prepare_nuscenes_osm.py   # Open 12-FPS nuScenes + Overpass OSM dataset builder
│   └── train_cartoworld.py       # Resumable training & checkpointing on Wan2.1-VACE-1.3B
├── docs/
│   ├── ARCHITECTURE.md
│   └── COLLABORATOR_PROPOSAL.md
└── assets/                # Verified 832x480 visual proofs & QA sheets
```

### Quickstart

```bash
pip install -e .

# 1. Download & prepare 12-FPS HD nuScenes clips + pure Overpass 3D OSM
python scripts/prepare_nuscenes_osm.py --data-dir ./data/nuscenes_mini

# 2. Train CartoWorld (resumable, ~7-11 GB VRAM on a single 24 GB GPU)
python scripts/train_cartoworld.py \
  --data-dir ./data/nuscenes_mini \
  --cache-dir ./cache/cartoworld \
  --out-dir ./outputs/cartoworld \
  --steps 300 --val-every 50 --batch-size 1 --grad-accum 4
```

### Contact
**Hari Krishna Gadi** — Chair of Cartography & Visual Analytics, TUM (`gadiharikrishna@gmail.com`)
