# CartoWorld Architecture Specification

## 1. Problem Formulation

Given:
- A target metric camera trajectory $\mathcal{P}_{\text{tgt}} = \{(T_t, K_t)\}_{t=0}^{T-1}$ in local metric ENU coordinates (anchored at WGS84 origin),
- A corresponding **symbolic 3D cartographic rendering** $\mathcal{M}_{\text{tgt}} = \{M_t\}_{t=0}^{T-1}$ projected from pure open vector GIS (OpenStreetMap / CityGML LoD2), and
- $K$ wide-baseline posed reference views $\mathcal{R} = \{(I_r, M_r, T_r, K_r)\}_{r=1}^{K}$ retrieved from *disjoint* captures/timestamps (never including target frame $I_0$),

CartoWorld predicts a temporally coherent, metric-scale video $\hat{V} \in \mathbb{R}^{T \times H \times W \times 3}$ grounded in the real physical place while supporting metric counterfactual camera trajectories (lane shifts, turns, turnbacks).

---

## 2. Temporal & Spatial Latent Alignment

We build on **Wan2.1-VACE-1.3B** (`3D Causal VAE` with $8\times$ spatial and $4\times$ temporal compression):
- Native resolution: **`832 × 480`** (16:9) $\rightarrow$ latent grid `(lh=60, lw=104)` $\rightarrow$ DiT patch grid `(hp=30, wp=52)` (`1,560` tokens/view).
- Target video: **`13` smooth `12-FPS` frames** (~1.0 s real motion, `<0.6 m/frame`) $\rightarrow$ `T_lat = 4` causal target latents.
- Visual memory: **`K = 2..4` wide-baseline reference latents** prepended along the temporal axis $\rightarrow$ `N_lat = K + 4` total latent views (`9,360` tokens for `K=2`).

Matching `12-FPS` smooth source video to Wan2.1's `4×` 3D VAE eliminates the horizontal smearing caused by compressing multi-meter crowdsourced photo jumps.

---

## 3. Static Visual Episodic Memory (Dynamic-Agent Masking)

Crowdsourced or multi-pass street references contain transient vehicles and pedestrians that do *not* belong to the persistent physical place.
1. During caching, `SegFormer-B2 (Cityscapes)` segments each reference view $I_r$.
2. Only **dynamic classes** (`IDs 11–18`: `person, rider, car, truck, bus, train, motorcycle, bicycle`) are dilated (`11×11` kernel) and masked to `0` in reference latent space `z_ref` (`cartoworld/masking.py`).
3. **Static street furniture** (`pole=5, traffic_light=6, traffic_sign=7, vegetation=8, building=2, road=0, sidewalk=1`) is preserved intact so the model retrieves real-place identity without ghost traffic.
4. During training, an additional `20%` random rectangular **reference-region occlusion dropout** trains the model to handle partially occluded or sparse wide-baseline references gracefully by falling back to alternate views and the 3D cartographic prior.

---

## 4. Zero-Init `SE(3)` Ray-Frame Attention (`ZeroRICE`)

Implemented in `cartoworld/geometry.py` and `cartoworld/rice_attention.py`:
- For every patch token $i$ in view $n$ with exact per-camera intrinsics $K_n$ and clip-local pose $T_n \in SE(3)$, we construct a patch-local right-handed ray frame $T_i = [R_i \mid c_n] \in SE(3)$ where $z_i = d_i$ (unit world ray), $x_i = \text{norm}(\text{down}_n \times d_i)$, $y_i = d_i \times x_i$.
- Inside `attn1` self-attention (attached to all 15 `vace_blocks` + evenly spaced main DiT blocks), a low-rank MLP (`rank=64`, `4` groups $\times$ `4` dims = `16` geometric channels/head) produces geometric queries and RMS-normalized keys:
  $$\tilde{q}_i = q_i T_i^{-1}, \qquad \tilde{k}_j = k_j T_j^\top \implies \langle \tilde{q}_i, \tilde{k}_j \rangle = q_i (T_i^{-1} T_j) k_j^\top$$
- Because `q_out` is **zero-initialized**, Step-0 attention logits are 100% identical to pretrained `Wan2.1-VACE`.
- We concatenate the `16` RICE channels onto `Q, K` (`128 → 144`) and zero-pad `V` (`128 → 144`) so PyTorch dispatches native FlashSDPA, then slice output back to `128`.

---

## 5. Flow Matching, Pure-Noise Supervision & Decoupled CFG

- **Flow Matching with `p(t=1.0) = 0.10`:** Following rectified flow with shift `3.0` and `10%` pure-noise endpoint supervision (`sigma = 1.0`), loss is `L_tgt + 0.10 * L_ref`.
- **Null Camera `S = diag(1, 1, 1, -1)`:** With `10%` probability during training, we jointly drop camera poses (setting $T_i^{-1}=I_4, T_j=S$, which has $\det=-1$ and is unreachable by any valid $SE(3)$ camera), 3D maps, references, and text.
- **Inference Guidance:**
  $$v_{\text{out}} = v_{00} + w_{\text{geo}}(v_{0m} - v_{00}) + w_{\text{ref}}(v_{rm} - v_{0m})$$
  separately controlling **metric 3D cartography + camera motion (`w_geo`)** and **real-place visual memory (`w_ref`)**.
