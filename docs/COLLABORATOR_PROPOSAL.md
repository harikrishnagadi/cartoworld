# Research & Collaboration Proposal: *Fake Worlds of World Models* (`CartoWorld`)

**Working Title:** *Fake Worlds of World Models: Cartographic Dual-Memory Grounding for Real-World Video Simulation*  
**Principal Researcher:** Hari Krishna Gadi (PhD Candidate, Chair of Cartography & Visual Analytics, TUM)  
**Target Venues:** **ICML 2027** *(ML framing: Dual-Memory Spatial RAG for World Models)* & **ICCV 2027** *(Vision/3D framing: Cartographically Grounded Urban World Models)*

---

## 1. Pitch in One Paragraph

Generative video world models (*Atlas*, *Cosmos*, *Genie*) generate plausible worlds but hallucinate fake roads/buildings and lack metric scale; explicit 3D reconstruction (*3DGS*, *Niantic Vega*, AV HD maps) has metric geometry where scanned but breaks on sparse views, cannot generalize zero-shot, and cannot be dynamically simulated or GIS-edited. **CartoWorld** introduces **Dual-Memory Spatial Grounding** — fusing **100% open 3D cartography (OSM / CityGML LoD2)** with **dynamic-masked static visual memory (`R_1..R_k`)** through **Zero-Init `SE(3)` Ray-Frame Attention (`ZeroRICE`)**. On a single 24 GB L4 GPU, our early prototype already reaches `15.5–18.9 dB PSNR`, `75.8–91.7%` Boston layout mIoU, and `99.7%` temporal motion fidelity at native `832×480` 12-FPS after just 25–50 steps. We are seeking **collaborators and multi-GPU compute** to scale multi-city open video training and complete the controlled ablation suite for ICML/ICCV 2027.

---

## 2. Controlled Experimental Plan (Paper Tables)

Every ablation runs on the **exact same frozen `Wan2.1-VACE-1.3B` backbone, smooth 12-FPS datasets, and compute budget**:

| Paper Table | Controlled Comparison | Key Scientific Hypothesis Tested |
|---|---|---|
| **Table 1: Core Grounding** | `Views-only (Atlas-style)` vs. `Map-only` vs. `Explicit 3DGS-Warped` vs. **`CartoWorld (Map + Views)`** | Views-only hallucinates under low covisibility / `90°–180°` turns; Map-only loses real-place identity; 3DGS breaks on sparse baselines; **CartoWorld wins both place fidelity (`Geo R@1`, `LPIPS`, `FVD`) and structural layout (`mIoU`).** |
| **Table 2: Cartography Tier & Noisy Priors** | `No Map` vs. `LoD1 OSM` vs. `CityGML LoD2` vs. **`Dual-Tier LoD2 + OSM (with map jitter/dropout)`** | Shows how soft map training allows `ZeroRICE` visual memory to override coarse `LoD1` OSM height/offset errors while preserving zero-shot unseen-city grounding and `LoD2` precision. |
| **Table 3: Mechanism Ablations** | `Plücker Raymaps` vs. **`ZeroRICE`**, Dynamic Ref Masking (`off` / `latent-zero` / **`latent-zero + VACE mask=1`**), Anti-Shortcut (`I_0` vs. `0% I_0`) | Proves `ZeroRICE` improves metric pose control (`+3.5 m` shifts, `+25°` turns) and explicit `mask=1` dynamic masking removes both ghost vehicles and empty-patch artifacts. |
| **Table 4: Zero-Shot Unseen City & GIS Editing** | Strictly held-out unseen city (e.g., Zurich / Karlsruhe / Singapore) + **Building Demolition / Infill / Lane-Shift** edits | Demonstrates capabilities impossible for either pure video world models or static 3DGS reconstructions. |

---

## 3. Multi-City Open Data Plan (100% Open, Zero Proprietary HD Maps)

1. **nuScenes (Boston Seaport + Singapore):** Smooth `12-FPS` `1600×900` multi-cam HD video + `<5 cm` SLAM poses paired with open **Overpass OSM** and open **Boston BPDA 3D LoD2** buildings.
2. **KITTI-360 (Karlsruhe, Germany):** Smooth posed HD stereo + fisheye street video in European urban streets paired with open **OSM / Baden-Württemberg LoD2**.
3. **Bavaria / Munich + Multi-City Open Europe (Zero-Shot Eval):** Open **Bavaria CityGML LoD2** + Panoramax/Mapillary for strict unseen-city & `180°` TurnBack evaluation.

---

## 4. Compute Budget Ask & Timeline

Our prototype trains at `~7–11 GB` VRAM per micro-batch (`832×480 × 13` frames), scaling linearly with DDP across GPUs:

| Workload | Single Colab L4 (Current Bottleneck) | Target Cluster (`8× A100 80GB` or `4× H100`) |
|---|---|---|
| Full `1,500`-step multi-city training (`eff_bs=32`) | ~30+ hours (interrupted by session limits) | **~2.5–3.5 hours** |
| Full 4-way controlled ablation suite (Tables 1–3, ~8 runs) | Infeasible on Colab | **~24–30 GPU-node hours (~1.5 days)** |
| `FVD` / `LPIPS` / `Geo R@1` / `mIoU` + HD Map-Edit Demo Suite | ~2 hours/model | **~15 minutes/model** |

**Requested compute:** ~`250–400` A100/H100 GPU-hours total (easily fits a single week on a 4–8 GPU academic node).

---

## 5. Open Collaboration Tracks

We welcome collaborators interested in co-authoring across any of these tracks:
1. **Compute & Distributed Scaling:** Multi-GPU DDP/FSDP training on `nuScenes + KITTI-360` + `Wan2.1-14B` or 2D-VAE backbone exploration.
2. **3D Cartography & LoD2 Pipelines:** Integrating open CityGML LoD2 (Bavaria, Boston BPDA, Berlin, PLATEAU) and soft uncertainty-aware map conditioning.
3. **Evaluation & Benchmarks:** Standardized `GeoWorld-Bench` evaluation (`FVD`, `LPIPS`, `DINOv2 Geo R@1`, `VGGT`/`DUSt3R` pose consistency, and GIS map-edit fidelity).
4. **Interactive GIS-to-World Simulation Demo:** Real-time / few-step distilled (e.g., DMD / consistency) inference for interactive map-editable urban digital twins.
