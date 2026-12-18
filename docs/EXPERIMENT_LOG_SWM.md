# CartoSWM Experiment Log (Cosmos-Predict2 / SWM Backbone)

Honest engineering and experimental record tracking our transition from `Wan2.1-VACE` (`CartoWorld` v1) to **`Seoul World Model` (`Cosmos-Predict2 2B`)** grounded on public GIS maps (`OSM` + cloud-free Aerial Orthophotos).

---

## 1. Gate-1 (`v1`) & Zero-Shot Marienplatz Audit (Root Causes Found)
- **What we tested:** Dual-stream `CartoGate` (OSM) + `BEV-RayAttn` (`DINOv2`) + 12-block LoRA trained on 140 southern Boreas (Toronto) clips, evaluated on unseen northern Boreas 90° blind turns and zero-shot Munich Marienplatz.
- **Honest Failure Diagnosis:**
  1. Hardcoded OSM road widths (`4.0 m`) painted synthetic curbs inside wide 4-lane boulevards.
  2. Default Esri `World_Imagery` had white clouds over northern Boreas.
  3. 12-block LoRA overfitted to narrow residential streets and utility poles.
  4. Pinning `I_0` as future lookahead (`la_mask=1.0` at `t=24`) fought blind turns; official open-world single-image exploration requires `la_mask=0, ref_mask=0`.

---

## 2. Clean `v2` (`DINOv3-SAT-493M` + Zero-LoRA + Clean OSM + `la_mask=0`)
- **Changes:** Removed fake OSM road widths (`cartoworld/cartoswm/render_osm_clean_v2.py`), switched to 100% cloud-free Esri Clarity / Bavaria `DOP20`, upgraded BEV encoder to `facebook/dinov3-vitl16-pretrain-sat493m` (`80×80×1024`) + `196×196` fine stem + analytical ground-plane epipolar bias (`K=24`), removed all LoRA (`100%` frozen `SWM` DiT), and enforced `la_mask=0, ref_mask=0`.
- **Results (`100` joint steps, `assets/cartoswm/v2_passfail_metrics.json`):**
  - Fixing `la_mask=0` dramatically strengthened `SWM_Base` itself (`VAL-FM`: `0.1023 → 0.0697`).
  - `Early (t=01..24)` improved across perceptual metrics (`PSNR-S 15.01 vs 14.39`, `SSIM-S 0.438 vs 0.421`, `Bldg IoU 54.8% vs 52.4%`), and `Road IoU` on `spring_sun_05230` recovered from `66.3%` (v1) to `84.5%` (beating `SWM_Base` `81.9%`).
  - **Honest Visual Verdict: FAIL on Blind-Turn Grounding.** Mean blind-turn perceptual quality lagged slightly (`PSNR-S 10.53 vs 10.91`), `VAL-FM` barely moved (`0.0668 → 0.0667`), and visually both `SWM_Base` and `Dual_v2` still hallucinated narrow 2-lane residential streets with overhead power lines instead of the real 4-lane boulevard.
- **Root Causes Isolated:**
  1. **`I_0` Shortcut Collapse:** `I_0` was present 100% of the time during training, allowing frozen `SWM` to extrapolate `I_0` and ignore map conditioning.
  2. **CFG Cancellation Bug:** Map hooks remained active for both `v_pos` and `v_neg` at inference, cancelling map guidance inside `(v_pos - v_neg)` while text received `7×` CFG.
  3. **Low-`σ` Shutoff:** `sigma_gate` turned off map control below `σ < 0.35`, right when curbs, lane markings, and fences form.
  4. **Shallow Clumped Depth:** Injecting a small randomly initialized adapter at early blocks `[0, 3, 6]` gets washed out by layers `7–27`.

---

## 3. `v3` Head-to-Head A/B Grounding Benchmark (`scripts/cartoswm/train_v3_ab.py`)
Both **Option A** and **Option B** share all 5 grounding fixes (`45% I_0 dropout`, `10% Map dropout + True Dual-CFG s_map`, distributed full-depth injection `[0, 7, 14, 21]` following `Cosmos-Transfer2.5`, no low-`σ` shutoff, and exact optimizer/LR resume) and are evaluated on both unseen blind turns and a **3-Way Counterfactual Swap Test** (`Real 4-Lane Boulevard` vs `Dense Tall Canyon` vs `Open Green Park` with identical `I_0`):

- **Option A (`opt_a_ctrlnet`):** `Cosmos-Transfer2.5`-style Distributed ControlNet (4 cloned pre-trained `SWM` DiT blocks at `[0, 7, 14, 21]`) conditioned on `WanVAE`-encoded **Decomposed 2.5D Cartographic Proxy** (`cartoworld/cartoswm/render_proxy_25d.py`: exact `z=0` cloud-free orthophoto roads/lanes/curbs + z-buffered 3D OSM buildings & 3D tree canopy volumes).
- **Option B (`opt_b_unproj_bev`):** Pure Unprojected `DINOv3-SAT-493M` + Clean OSM Distributed Epipolar Cross-Attention (`[0, 7, 14, 21]`).

### Visual QA Artifacts Checked In
- `assets/cartoswm/PROXY_25D_QA_summer_sun_06190_77f.jpg` & `PROXY_25D_QA_spring_sun_05230_77f.jpg` (pixel-exact alignment of 4-lane boulevard, bike-lane buffer stripes, stop bar, and 3D buildings).
- `assets/cartoswm/COUNTERFACTUAL_3WAY_PROXY_QA.jpg` (3-way counterfactual swap inputs).
- `assets/cartoswm/SHOWDOWN_V2_*.jpg` (honest v2 visual audit).
- `assets/cartoswm/av2_pit_v2_qa.jpg` (multi-city Argoverse 2 Pittsburgh alignment QA).
