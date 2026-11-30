# DINO-VIII v2 Error Review & Round 6 Hypotheses

Baseline audited: [script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py) (`train 0.9321`, `rot 0.9297`, `fp16 train 0.9202`, `fp16 rot 0.9190`, `2-fold CV 0.8794`) against [viii2_errors.txt](file:///C:/Users/zcban/siitec-work/analysis/viii2_errors.txt) (35 fp32 errors: 18 `train`, 17 `rot`), [viii2_errors16.txt](file:///C:/Users/zcban/siitec-work/analysis/viii2_errors16.txt) (41 fp16 errors: 21 `train16`, 20 `rot16`), [decisions.tsv](file:///C:/Users/zcban/siitec-work/decisions.tsv), [neon_round5.md](file:///C:/Users/zcban/siitec-work/hyp/neon_round5.md), [user_comments_v2.json](file:///C:/Users/zcban/siitec-work/analysis/user_comments_v2.json), [cands_d927dfea3d.json](file:///C:/Users/zcban/siitec-work/analysis/cands_d927dfea3d.json), and [cands_d927dfea3d_16.json](file:///C:/Users/zcban/siitec-work/analysis/cands_d927dfea3d_16.json).

> **Metric calibration:** From Round 5 deltas in [decisions.tsv](file:///C:/Users/zcban/siitec-work/decisions.tsv) (`t6_darklip` fixed 2 FNs on `train` for `+0.0085`; fixed 2 FNs + added 1 FA on `rot` for `+0.0049`; `t2_holespot` fixed 1 FN on `rot16` for `+0.0048`), each resolved FN yields `~+0.0043`, each removed FA yields `~+0.0036`, and each resolved FA+FN swap on the same image yields `~+0.0079`.

---

## 1. Per-Picture Review (`viii2_errors.txt` & `viii2_errors16.txt`)

FP16-only cliffs are reviewed first, followed by non-cliff pictures whose diagnosis or status changed after Round 5. Pictures already covered in [neon_round5.md](file:///C:/Users/zcban/siitec-work/hyp/neon_round5.md) with unchanged diagnosis are summarized in a compact audit table at the end of this section.

### train_0076.jpg (train fp16)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0076.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0076.jpg)
- **(a) What is seen:** Completely intact, empty amber glass bottle. The outer amber shoulder ring and dark textured matte lip are clean and unbroken. Inside the empty pitch-black bore (`r < 0.21`), slightly off-center at `[344, 432, 517, 579]`, sits only an ultra-faint, blurry, completely out-of-focus dark grey circular ghost reflection of the bottle base (`L` rises gently by ~6–10 units with zero sharp edges or high-frequency texture).
- **(b) Why DINO-VIII v2 gets it wrong:** Candidate `bottle_contamination #2` `[344.1, 431.6, 517.2, 579.1]` (`area = 0.0315`, `r_center = 0.065`) drifts from `0.0269` (fp32) to **`0.0278`** (fp16), crossing `THRESHOLD["bottle_contamination"] = 0.027` in `_rule_need` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L59), [L1205](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1205)). In `_rule_plausible` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1233-L1245)), `area = 0.0315` barely clears `SIZE_RANGE["bottle_contamination"] = (0.03, 0.5)`, and `ANOM_MIN` ([L87](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L87)) only guards `metal_nut_color` and `metal_nut_scratch`—`bottle_contamination` has **no visual evidence gate at all**.
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Inside the dark bore, an out-of-focus bottom ghost reflection has near-zero spatial gradient magnitude `|∇L|` and low polar asymmetry (`bottle_anomaly`), whereas every real interior-bore contamination has either crisp edges/high contrast—[train_0033.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0033.jpg) (torn pale fibrous paper flap), [train_0035.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0035.jpg) (clear liquid with razor-sharp black camera-lens circle + bright specular ceiling reflection at `[380, 341, 572, 493]`, score `0.0367`), [train_0075.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0075.jpg) (high-contrast dark S-shaped rubber piece)—or warm uniform bore inversion—[train_0064.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0064.jpg) and `0092` (murky liquid, rescued at Step 6.7 `_rule_liquid_bore` with `inv_dL >= 1.0`). A bore-interior smoothness + low-anomaly gate (exempting `inv_dL >= LIQ_INV_DL`) removes `0076` without touching `0033`, `0035`, `0064`, `0075`, or `0092` (**H4**).
- **(d) Verdict:** `fixable`.

### train_0098.jpg (train fp16)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0098.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0098.jpg)
- **(a) What is seen:** Half of the brown hazelnut shell is completely broken away on the right side, exposing the entire rounded, rough-textured reddish-brown kernel (`L` nearly matching the brown outer shell). Surrounding the exposed kernel is a thick, bright pale-cream/beige broken woody shell wall dotted with dark cross-section pores along the fracture edge, plus a sharp, narrow pitch-black crevice wrapping the perimeter between shell wall and kernel.
- **(b) Why DINO-VIII v2 gets it wrong:** Whole-nut candidate `hazelnut_crack #1` `[170.0, 194.5, 852.5, 848.5]` (`area = 0.425`, IoU `0.52` with GT `[392, 216, 854, 720]`) drops from `0.2815` (fp32) to **`0.2772`** (fp16), slipping `0.0028` below `THRESHOLD["hazelnut_crack"] = 0.28` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L60); `rot` fp16 stays at `0.2869`). Below `0.28`, `_rule_need` ([L1211-L1214](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1211-L1214)) falls into `CRACK_GATE = (0.21, 0.10)` ([L90](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L90)), which demands `dark_map >= 0.10` across the whole-nut box. Because `0098` passed fp32 `_rule_plausible` (`CRACK_DARK = (0.3, 0.0, 0.07)` and `CRACK_LOC_MIN = 0.009`, [L93-L95](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L93-L95)), its global `dark_map` fraction lies in `[0.07, 0.10)`—the exposed brown kernel replaces dark interior shadow with mid-brown tissue, leaving only the narrow black rim crevice.
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Adding a near-threshold `CRACK_GATE` bridge (`score >= 0.25`) using `dark_map >= 0.07` combined with strong localized fissure contrast (`local_dark_map >= 0.022`, already computed in [L432-L441](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L432-L441)) and/or exposed pale broken-wood wall rescues `0098` and insulates similar exposed-kernel cracks ([train_0007.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0007.jpg), [train_0044.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0044.jpg), [train_0050.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0050.jpg)). Smooth-shelled intact nuts ([train_0070.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0070.jpg)) still fail `CRACK_LOC_MIN` in `_rule_plausible`, and `0026 rot` (`crack 0.216` FA) is well below `0.25` (**H3**).
- **(d) Verdict:** `fixable`.

### train_0121.jpg (train, rot fp16)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0121.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0121.jpg)
- **(a) What is seen:** Intact continuous outer amber shoulder ring (`r ∈ [0.31, 0.37]`). Across a wide ~100° contiguous arc (upper-right in `train`, lower-right in `rot`), the entire dark textured matte lip (`r ∈ [0.225, 0.295]`) and the dark circular groove separating lip from amber (`r ≈ 0.295–0.31`) are sheared completely off, exposing a broad, smooth, cool slate-grey fractured glass crescent punctuated by two bright white specular fracture glints.
- **(b) Why DINO-VIII v2 gets it wrong (updated with `rot fp16` cliff + `t1` post-mortem):**
  - **`rot fp16` (double cliff: contam FA + bs miss):** Candidate `bs #1` `[355.2, 424.3, 721.5, 747.3]` (`area = 0.146`, IoU `0.83`) slips from `0.1780` (fp32) to **`0.1758`** (fp16), just `0.0002` below `THRESHOLD["bottle_broken_small"] = 0.176` ([L58](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L58)), and fails `TWO_TIER` (`p90 < 10.1` over the wide smooth crescent). Critically, same-anchor `bottle_contamination #2 = 0.0460 >= 0.027` stays alive in `by_class`, which causes an extra FA **and blocks all empty-bottle fallbacks** (`if any(by_class.values()): return` in `_rule_polar_fallback` [L1115](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1115) and `_rule_lip_fracture_fallback` [L1153](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1153)).
  - **`train` (fp32/fp16 FA+miss):** Whole-rim `bs #1` `[167.0, 154.2, 744.4, 754.5]` (`0.1164`, IoU `0.31`) fails `RADIUS["bottle_broken_small"] = (0.12, 0.45)` ([L122](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L122)) and `TWO_TIER`; Step 6.5 `_rule_polar_fallback` then selects partial corner `#2 = 0.0984` (`[499, 190, 685, 315]`, FA+miss).
  - **Why Round 5 `t1_lipcrescent` had zero effect:** (1) `WIDE_LIP_R = (0.17, 0.25)` mostly sampled the empty black bore (`r < 0.22`) instead of the true lip-and-outer-groove annulus `(0.23, 0.31)`; (2) whole-circle MAD was inflated by the 100° break itself; (3) `WIDE_BL_LO` demanded `iou(bl, bs) >= 0.7`, which fails on `0121 rot16` where `bl #1` is whole-rim and `bs #1` is half-rim (`IoU = 0.36`).
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Detecting the contiguous `>= 65°` sheared lip-and-groove arc in `r ∈ [0.23, 0.31]` against the intact lower-half baseline (`p35`), requiring embedded fracture glint + intact amber ring, selecting the `bs` box covering `>= 70%` of the damaged arc (exempt from `RADIUS r_lo = 0.12`), and allowing it to run even when only a rim-centered `bottle_contamination` is present (so Step 7 `YIELD_TO` [L217](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L217) deletes `0121 rot16`'s `0.046` FA) fixes both `0121` and `0150` across all 4 sets without disturbing intact bottles (`0076`), narrow lip chips (`0036`, `0042`, `0059`, `0095`), or shattered `broken_large` bottles (`0027`) (**H1**).
- **(d) Verdict:** `fixable`.

### train_0138.jpg (rot, rot fp16)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0138.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0138.jpg)
- **(a) What is seen:** Long, straight, smooth, velvety-matte charcoal-black felt-tip marker stripe painted across the left side of a green-zinc metal nut (`[143, 177, 288, 625]` in `rot`), cleanly covering the underlying concentric stamping grooves with a nearly achromatic dark band.
- **(b) Why DINO-VIII v2 gets it wrong (updated with `rot fp16` double cliff):**
  - Because charcoal ink is neutral dark grey (`a* ≈ 128–132`, low chroma), it fails both `DARK_INK_DA = 8.0` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L104), [L619](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L619)) and `CHROMA_SYM_MIN = 16.0` ([L107](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L107), [L641](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L641)), so Step 4.5 `_rule_stain_rescue` ([L1340-L1351](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1340-L1351)) returns `None`.
  - In `rot fp16`, the exact stripe box `[158.7, 187.3, 288.7, 624.8]` (IoU `0.87`) jumps to `metal_nut_scratch #1 = 0.1329 >= 0.0762`, creating a **false-alarm `scratch`** on top of the missed `color` (`color #1 = 0.0302 < 0.052`). Notably, `_rule_stain_rescue` ([L1348-L1351](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1348-L1351)) selects across **all** classes (`score >= 0.0125`) and relabels the winning box `metal_nut_color`—so rescuing `0138` at Step 4.5 fixes `rot` (fp32+fp16) **and automatically deletes the `0.1329` `scratch` FA on `rot fp16` via `YIELD_TO["metal_nut_scratch"]`** ([L216](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L216))!
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Round 4's `s1_color` failed by using only raw luminance `dl/L`, firing on lug shadows and scratches. Adding four simultaneous physics gates in `nut_stain_bbox`—flange-annulus confinement (`r_norm ∈ [0.22, 0.44]`), 90°-asymmetric darkening, **groove-smoothing attenuation** (matte ink suppresses high-frequency concentric texture relative to rotated lugs, unlike shadows or rough scratches), straight elongated stripe geometry (`elong >= 3.0`), and zero bent `silhouette_blobs`—isolates `0138` cleanly without firing on good nuts (`0112`, `0130`, `0143`, `0146`), scratches (`0067`, `0105`, `0144`, `0165`, `0172`), or bent lugs (**H6**).
- **(d) Verdict:** `fixable`.

### train_0143.jpg (train fp16)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0143.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0143.jpg)
- **(a) What is seen:** Completely intact, good zinc-plated metal nut with uniform pale yellow-green plating (`G > R, B`) across all four lugs and unbroken concentric circular stamping grooves. Inside the FA box `[189, 567, 434, 663]` (lower lug edge and bright outer bevel), there is zero abrasion or steel exposure—only intact curved grooves and a gentle specular bevel highlight preserving the identical yellow-green zinc hue as the other three lugs.
- **(b) Why DINO-VIII v2 gets it wrong:** Candidate `metal_nut_scratch #1` `[189.1, 566.7, 434.3, 663.1]` drifts from `0.0760` (fp32) to **`0.0767`** (fp16), crossing `THRESHOLD["metal_nut_scratch"] = 0.0762` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L65)). Because `nut_anomaly` ([L591-L601](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L591-L601)) compares unnormalized Lab values across 90° rotations, mild directional bevel lighting clears `ANOM_MIN["metal_nut_scratch"] = 1.2` ([L87](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L87), [L1244](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1244)).
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Identical failure mechanism to `0112`, `0130`, and `0146`. Shading-invariant zinc de-greening `g_norm = G / (R + G + B)` (**H2**) and polar tangential-vs-radial gradient orientation (**H8**) stay near zero on intact green concentric-grooved lugs (`0143`, `0112`, `0130`, `0146`) while spiking strongly on genuine bare-steel cross-groove scratches ([train_0067.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0067.jpg), [train_0105.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0105.jpg), [train_0144.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0144.jpg), [train_0165.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0165.jpg), [train_0172.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0172.jpg)).
- **(d) Verdict:** `fixable`.

---

### Non-Cliff Pictures With Updated Views Since Round 5

### train_0150.jpg (train, rot)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0150.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0150.jpg)
- **(a) What is seen:** Same physical defect family as `0121`: intact outer amber shoulder ring, with an even wider ~125° sheared-off crescent (`r ∈ [0.225, 0.315]`, bottom in `train`, left in `rot`) of smooth slate-grey fractured glass erasing both matte lip and outer lip groove, plus a bright white specular reflection cluster.
- **(b) Why DINO-VIII v2 gets it wrong (changed: NEW `rot` FA added by Round 5 H6):**
  - `train`: Wide half-rim `bs #1` (`0.111`, `[135, 429, 738, 761]`, IoU `0.50`) falls below `THRESHOLD = 0.176` and `TWO_TIER = (0.119, 10.1)`; Step 6.5 `_rule_polar_fallback` ([L1113](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1113)) then picks corner `#2 = 0.062` (`[188, 430, 345, 646]`) around the glare peak (FA+miss).
  - `rot`: Whole-rim `bs #1` (`0.105`, `[127, 138, 736, 758]`, `area = 0.47`, IoU `0.51`) is blocked by `RADIUS r_lo = 0.12` ([L122](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L122)) **and** by `_rule_lip_fracture_fallback`'s `area <= 0.15` cap ([L1161](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1161)). Round 5's Step 6.8 `_rule_lip_fracture_fallback` ([L1151-L1191](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1151-L1191)) then locked onto one sharp fracture step (`G_θ` peak) and emitted the **new FA `bs #4 = 0.039` (`[180, 521, 275, 634]`)**.
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Running **H1** (`_rule_wide_lip_crescent`) at Step 6.45—**before** `_rule_polar_fallback` and `_rule_lip_fracture_fallback`—selects `#1` on both `train` and `rot`, fixing both misses AND removing both the `0.062` `train` FA and the new `0.039` `rot` FA while leaving narrow-chip bottles (`0059`, `0095`, `0036`, `0042`) untouched.
- **(d) Verdict:** `fixable`.

### train_0131.jpg (train, rot)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0131.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0131.jpg)
- **(a) What is seen:** Crisp circular dark drilled hole (`r ≈ 22 px`) surrounded by a ragged pale chipped woody halo (`~90×110 px`), with a razor-thin (~1–2 px) dark hairline crack running downward to the tip and a fainter hairline branch running upward toward the rough cap.
- **(b) Why DINO-VIII v2 gets it wrong (changed: Round 5 H3 fixed `0089` but missed `0131`):** Tight hole `#1` (`0.217 train` / `0.195 rot`) is below `HOLE_SPOT_LO = 0.2565` ([L140](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L140)), though it already passes `_rule_hole_suppresses_crack` (`>= 0.17` + `HOLE_SUPPRESS_SPOT`). Step 7.1 `_rule_hole_hairline_rescue` ([L1383-L1415](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1383-L1415)) then fails for two exact code reasons:
  1. In `_trace_hole_hairline` ([L514](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L514)), `rad_dil = r + max(18.0, 0.5 * r)` is only `~40 px` around the dark bore center, which **fails to reach across `0131`'s wider pale chipped halo (`~45–65 px`)** to where the dark hairline emerges on the intact brown shell.
  2. At `HOLE_BH_HIGH = 25.0`, `HOLE_BH_LOW = 13.5`, and `7×7` bridge dilation ([L495-L500](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L495-L500)), the ultra-fine 1 px upper crack branch breaks/misses, so even a one-sided trace drops `IoU(b_ext, #5)` (`#5` is `[303, 358, 520, 861]` `train` IoU `0.64`; `[174, 309, 678, 517]` `rot` IoU `0.63`) below `HOLE_EXT_IOU = 0.45` ([L147](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L147)).
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Seeding the geodesic trace from the **confirmed tight OWL hole box `d["box"]` expanded by `HOLE_SEED_PAD`** (instead of `r + 18`), widening the hairline bridge kernel slightly, and modestly relaxing hysteresis/IoU under the already-strict `HOLE_SUPPRESS_SPOT` gate (**H5a**) fixes `0131` across all 4 sets while preserving `0089` and never triggering on single-hole nuts (`0041`) or good nuts (`0070`).
- **(d) Verdict:** `fixable`.

### train_0073.jpg (train, rot)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0073.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0073.jpg)
- **(a) What is seen:** Ragged puncture on the lower-left shell exposing medium-brown kernel tissue framed by a thick, bright pale-cream broken woody collar (no pitch-black circular hole spot), with dark hairline cracks radiating outward across the smooth shell (`train` GT `[175, 399, 586, 811]`, `hole #7 = 0.052` IoU `0.87`—the exact same anchor as `cut #1 = 0.179`; `rot` `hole #9 = 0.033` IoU `0.91`).
- **(b) Why DINO-VIII v2 gets it wrong (changed: dormant `HOLE_KERNEL_ANCHOR` exists in `script.py`):** Step 3 fails (`#1 = 0.162 / 0.156 < 0.2565`, no circular `hole_spot`). Step 7.1 already contains a kernel-anchor branch ([L1417-L1456](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1417-L1456)), switched off via `HOLE_KERNEL_ANCHOR = False` ([L148](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L148)). In addition, L1447–1451 seeds `_trace_hole_hairline` from the centroid of `dark` pixels inside `d["box"]` rather than from the expanded `d["box"]` perimeter, risking missing cracks exiting outside the pale collar.
- **(c) Rotation-independent fix & similar correct pictures:** Yes, with careful gating. Refining and activating `HOLE_KERNEL_ANCHOR` (**H5b**) using expanded `d["box"]` seeding, compact aspect ratio (`[0.5, 2.0]`), pale collar + dark puncture cavity, and long radiating hairlines (`ext_px >= 150`) fixes `0073` across all 4 sets; must be premise-tested against blade-cut nuts (`0026`, `0053`), cracks (`0007`, `0044`, `0050`), and good nuts (`0070`).
- **(d) Verdict:** `fixable` (moderate risk).

### train_0085.jpg (train, rot)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0085.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0085.jpg)
- **(a) What is seen:** Wide, deep, pitch-black jagged chasm cleaving straight through the bright pale-tan fibrous cap (`L_cap ≈ 115–135`) and extending onto the adjacent smooth brown shell (`train` `#1 = 0.122` IoU `0.39`; `rot` `#2 = 0.080` IoU `0.70`).
- **(b) Why DINO-VIII v2 gets it wrong (changed: `t8_chasm` post-mortem):** Both candidates fall far below `CRACK_GATE[0] = 0.21` ([L90](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L90)). Round 5's `t8_chasm` ([sweep.txt](file:///C:/Users/zcban/siitec-work/try/t8_chasm/sweep.txt)) produced zero effect at `CHASM_DL = 52` (and hurt `train` at `44`) for two concrete bugs in [t8_chasm/script.py](file:///C:/Users/zcban/siitec-work/try/t8_chasm/script.py): (1) it measured darkness relative to the darker brown `shell_med` (`L ≈ 75`) instead of the bright fibrous cap (`L_cap ≈ 125`), throwing away ~50 Lab units of contrast; (2) `erode(shell, 11×11)` at `384px` (`~30 px` at full resolution) clipped the cap-edge opening of `0085`'s chasm below `min_px = 120` / `min_len_frac = 0.18`.
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Measuring dark chasm contrast **relative to the bright unfiltered rough cap zone** (`L_cap_p75 - L >= 65` AND `L < 55`) with minimal shell erosion (`5×5` at 384px) and requiring an elongated dark valley penetrating/bisecting the rough cap (zero `hole_spots`, empty nut only) rescues `0085` on all 4 sets without firing on intact rough caps (`0070`) or smooth curved shading (**H7**).
- **(d) Verdict:** `fixable`.

### train_0067.jpg (train, rot)
- **Images:** [train](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0067.jpg) · [rot](file:///C:/Users/zcban/siitec-work/siitec_round1_rot/images/train_0067.jpg)
- **(a) What is seen:** Broad diagonal abraded/wire-brushed scratch band crossing the dark inner collar and one lug (`train` lower-right, `rot` upper-left), stripping away the yellow-green zinc plating to expose **neutral silvery-grey bare steel** and cutting sharply across the concentric circular stamping grooves.
- **(b) Why DINO-VIII v2 gets it wrong (changed: `t4_zncc` post-mortem):** Both candidates (`#2 = 0.075 train` IoU `0.56`; `#4/#2 = 0.072 rot` IoU `0.32`) fall just `0.001–0.004` below `THRESHOLD["metal_nut_scratch"] = 0.0762` ([L65](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L65)). Round 5's `t4_zncc` ([sweep.txt](file:///C:/Users/zcban/siitec-work/try/t4_zncc/sweep.txt)) failed because whole-box `L` ZNCC is dominated by the concentric bore-ring-to-lug radial intensity step (and [t4_zncc/script.py](file:///C:/Users/zcban/siitec-work/try/t4_zncc/script.py) used unrefined `_centroid(filled)`), so real scratches still correlated strongly with intact lugs.
- **(c) Rotation-independent fix & similar correct pictures:** Yes. Two untested, shading-invariant physics channels separate bare-steel cross-groove scratches (`0067`, `0105`, `0144`, `0165`, `0172`) from intact yellow-green concentric-grooved lugs (`0112`, `0130`, `0143`, `0146`): **zinc de-greening `g_norm = G / (R + G + B)`** (**H2**) and **polar tangential-vs-radial gradient orientation** (**H8**).
- **(d) Verdict:** `fixable`.

---

### Audit Table: Pictures Already Reviewed in Round 5 (Unchanged Visual/Root-Cause Analysis)

| Picture | Sets in `viii2_errors*.txt` | Error(s) | Round 5 Verdict & Round 6 Status |
|---|---|---|---|
| [train_0112.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0112.jpg) | `train, rot` | `scratch` FA `0.086 / 0.081` | `fixable` — fix shifts from rejected ZNCC to **H2 (`g_norm`) / H8 (polar gradient)** |
| [train_0130.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0130.jpg) | `train` | `scratch` FA `0.080` | `fixable` — fix shifts from rejected ZNCC to **H2 / H8** |
| [train_0146.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0146.jpg) | `train` | `scratch` FA `0.078` | `fixable` — fix shifts from rejected ZNCC to **H2 / H8** |
| [train_0026.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0026.jpg) | `train, rot` | `cut` miss (`0.195 / 0.153`) + `rot` `crack` FA `0.217` | `fixable` (moderate risk) — targeted by untested **H9** (crack-guarded linear dipole) |
| [train_0053.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0053.jpg) | `train, rot` | `#1` `rot` `cut` miss `0.129`; `#2` tiny `cut` miss both | `#1 rot`: `fixable` (**H9**); `#2` both: `leave` (tiny low-contrast 2nd nick; `C` rejected) |
| [train_0127.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0127.jpg) | `train, rot` | `broken_large` miss (`0.005` / no box) | `leave` — no usable OWLv2 box on `rot`; `0.005` on `train` |
| [train_0140.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0140.jpg) | `train, rot` | `scratch` miss (no box `train`, `#5 0.058` `rot`) | `leave` — no OWLv2 box on `train`; faint inner-collar scratch on `rot` |
| [train_0148.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0148.jpg) | `train, rot` | tiny `broken_small` miss (`25×23 px`, `0.024 / 0.030`) | `leave` — sub-0.1% hairline chip below noise floor of good rims |
| [train_0171.jpg](file:///C:/Users/zcban/siitec-work/siitec_round1_train/images/train_0171.jpg) | `train, rot` | `bent` FA+miss (no box with IoU `>= 0.3`) | `leave` — GT merges two bent features; no matching OWLv2 box |

*(All 35 errors in [viii2_errors.txt](file:///C:/Users/zcban/siitec-work/analysis/viii2_errors.txt) and all 41 errors in [viii2_errors16.txt](file:///C:/Users/zcban/siitec-work/analysis/viii2_errors16.txt) across all 19 distinct pictures are accounted for.)*

---

## 2. New Hypotheses (Ranked by Expected Gain per Effort)

All hypotheses return **strictly unmodified OWLv2 boxes**, use **strictly rotation/flip-independent measurements**, pass all parameters explicitly into `cached(...)`, avoid fp16-sensitive score margins, and avoid repeating any rejected mechanism in [decisions.tsv](file:///C:/Users/zcban/siitec-work/decisions.tsv).

---

### H1 True-Lip-Band Wide-Crescent Arc Rescue with Rim-Contamination Superseding
- **Targets & expected gain:** `0121 train` (FA+FN), `0121 rot16` (contam FA + bs FN), `0150 train` (FA+FN), `0150 rot` (new `0.039` FA + FN) — **8 errors across 4 views**.
  - Expected gain: `train +0.0156` · `rot +0.0079` · `fp16 train +0.0156` · `fp16 rot +0.0158`.
- **Mechanism:** Fixes all three bugs that caused Round 5's `t1_lipcrescent` to do nothing:
  1. **True lip-and-outer-groove annulus `r ∈ [0.23, 0.31]`** (instead of `0.17–0.25`, which sampled mostly empty dark bore). In `0121` and `0150`, the sheared crescent erases both the dark textured lip (`0.225–0.295`) and the dark outer lip trough (`0.295–0.31`), replacing them with smooth, brighter slate-grey fractured glass (`L` rises across `[0.23, 0.31]`).
  2. **Intact lower-half baseline (`p35` per radius column)** instead of whole-circle MAD (which a 100°–125° break self-inflates!). Since `<= 36%` of the rim is broken, the intact 64% cleanly anchors `L_base(r) = percentile(L[:, r], 35)`.
  3. **No `bl`/`bs` IoU requirement** (`0121 rot16` has `iou(bl, bs) = 0.36`), **run BEFORE Steps 6.5 and 6.8**, and **allow firing when `by_class` holds only a non-shoulder, rim-located `bottle_contamination` box (`r_center >= 0.10`)**—so `0121 rot16`'s `bs #1` (`0.1758`, IoU `0.83`) is rescued and Step 7's existing `YIELD_TO["bottle_contamination"] = ["bottle_broken_small"]` ([L217](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L217)) automatically deletes the `0.046` contamination FA!
- **Precise spec:**
  - New cached helper `bottle_wide_crescent(image, r_band, dl_min, glint_l_min, close_deg, size=384)`:
    - Reuse `s, c, R, pol = cached(_bottle_polar_lab, image, size)`.
    - Slice `L_band = pol[:, r1:r2, 0]` for `r_band = WIDE_LIP_R`.
    - Compute per-radius intact baseline `L_base = np.percentile(L_band, 35, axis=0, keepdims=True)`.
    - Per-angle excess `ex = np.mean(np.maximum(0.0, L_band - L_base), axis=1)` (and `max_L = L_band.max(axis=1)`).
    - Mask `damaged = ex >= dl_min`; circular morphological close by `close_deg` (`6.0°`, bridging small dark speckles inside the crescent).
    - Find longest contiguous circular run -> `(arc_deg, arc_mask_720, arc_max_L, arc_bbox)`.
  - New rule `_rule_wide_lip_crescent(by_class, detections, ev, w, h)` called in `my_filter` at **Step 6.45** (right after `_rule_amber_prune` [L1755](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1755), **before** `_rule_polar_fallback` [L1756](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1756) and `_rule_lip_fracture_fallback` [L1758](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1758)):
    - Bail if `WIDE_ARC_MIN is None` or `ev["amber"] is not None and ev["amber"][0] >= BL_AMBER_MIN_DEG`.
    - Eligible `by_class` states: empty, OR `set(by_class.keys()) == {"bottle_contamination"}` where every kept contamination box has `r_center >= 0.10` and `not _rule_has_shoulder_bridge(d, ev, w, h)`.
    - Trigger if `arc_deg >= WIDE_ARC_MIN` AND `arc_max_L >= WIDE_GLINT_L`.
    - Candidate `bottle_broken_small` boxes: `score >= WIDE_BS_LO`, `0.10 <= area <= 0.50` (**exempt from `RADIUS r_lo = 0.12`**!), and angular coverage of `arc_mask_720` (`arc_cov = arc_mask[box_bins].sum() / arc_mask.sum()`) `>= WIDE_ARC_COV`. Pick highest `(iou(box, arc_bbox), score)` (or highest `score` among `arc_cov >= WIDE_ARC_COV`—note `#1` wins on all 4 views!).
  - **Settings & sweep:**
    - `WIDE_ARC_MIN = 65.0` (sweep `55.0–85.0`; **`None` = OFF**)
    - `WIDE_LIP_R = (0.23, 0.31)` (sweep `(0.22, 0.30)` to `(0.24, 0.32)`)
    - `WIDE_DL_MIN = 12.0` (sweep `8.0–18.0`)
    - `WIDE_GLINT_L = 135.0` (sweep `110.0–170.0`)
    - `WIDE_BS_LO = 0.095` (sweep `0.080–0.105`)
    - `WIDE_ARC_COV = 0.70` (sweep `0.60–0.85`)
- **Premise test BEFORE coding:** Compute `(arc_deg, arc_max_L, top_bs_score, bs_arc_cov)` across ALL bottles in `train` and `rot`. Check that `0121` and `0150` (both sets) achieve `arc_deg >= 75°`, `arc_max_L >= 140`, and `#1` has `arc_cov >= 0.85`, while ALL good bottles and all rim-contamination bottles (`0033`, `0035`, `0048`, `0075`, wire/shoulder bottles) stay strictly below `(65°, 135)` or fail `bs_score >= 0.095`. **Kill criterion:** If any good bottle or true `bottle_contamination` bottle triggers `arc_deg >= 60°` AND `arc_max_L >= 120` AND has a `bs` box `>= 0.09` with `arc_cov >= 0.70`, or if `0121`/`0150` `arc_deg` fails to separate from intact bottles by `>= 20°`.
- **Risk:** Low. Narrow-chip bottles (`0036`, `0042`, `0059`, `0095`) already have `arc_deg < 45°` (or already pass Step 3); shattered bottles (`0027`) are blocked by `ev["amber"][0] >= BL_AMBER_MIN_DEG`.

---

### H2 Zinc-Plating De-Greening (`g_norm`) 90°-Symmetry Veto & Bare-Steel Rescue
- **Targets & expected gain:** Veto `0112` (both), `0130` (`train`), `0146` (`train`), **`0143` (`train16` cliff)**; rescue `0067` (both).
  - Expected gain: `train +0.0151` · `rot +0.0079` · `fp16 train +0.0187` · `fp16 rot +0.0079` (veto-only subset alone: `+0.0108 / +0.0036 / +0.0144 / +0.0036`).
- **Mechanism:** Untested in Round 5 (unlike luminance ZNCC `t4_zncc`, which was dominated by the radial bore-to-lug step). Every metal nut is coated in pale yellow-green zinc plating (`G > R, B`). Multiplicative lighting, lug shadows, and specular bevels scale `(R, G, B) -> k·(R, G, B)`, leaving chromaticity `g_norm = G / (R + G + B + 1.0)` **strictly invariant**. Intact shaded or beveled lugs (`0112`, `0130`, `0143`, `0146`) retain the exact same `g_norm` as their rotated siblings (`dg_sym ≈ 0`). Genuine wire-brushed/machined scratches (`0067`, `0105`, `0144`, `0165`, `0172`) cut through the zinc plating to neutral silvery-grey bare steel, causing a sharp drop in `g_norm` relative to rotated siblings. Using the **median** (not `min`) across `{90°, 180°, 270°}` ensures even two-lug scratches (`0144`, `0172`) compare against intact zinc-plated siblings!
- **Precise spec:**
  - New cached helper `nut_degreen_map(image, size=512)`:
    - Shrink to `size`, obtain `filled` via `_fill_largest(_otsu(gray, 9))`, `inner = erode(filled, 7×7) > 0`.
    - Refine center `c = _refine_center(L, _centroid(filled), inner, 90, (2, 1, 0.5))` (fixing `t4_zncc`'s unrefined center!).
    - Smooth RGB (`GaussianBlur sigma=1.0`), compute `g_norm = G / (R + G + B + 1.0)` (float32). Mask out dark bore (`L < 28`) and clipped specular highlights (`max(R,G,B) > 248`) via `valid = inner & (L >= 28) & (rgb.max(-1) <= 248)`.
    - Compute `dg_sym = np.median([_rot(g_norm, c, a) - g_norm for a in (90, 180, 270)], axis=0)` (zeroed outside `valid`).
  - Integration in `_rule_plausible` ([L1244](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1244)) and `_rule_need` ([L1205](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1205)):
    - **Sub-rule H2a (borderline FP veto in `_rule_plausible`):** If `SCRATCH_DG_MIN is not None`, `c == "metal_nut_scratch"`, and `d["score"] < SCRATCH_DG_VETO_HI`: compute `p95` of `dg_sym` inside `valid & box`; reject if `< SCRATCH_DG_MIN`.
    - **Sub-rule H2b (bare-steel rescue in `_rule_need`):** If `SCRATCH_DG_LO is not None`, `c == "metal_nut_scratch"`, and `SCRATCH_DG_LO <= score < THRESHOLD["metal_nut_scratch"]`: if `p95(dg_sym) >= SCRATCH_DG_STRONG` and `box_anomaly >= 1.5`, lower `need = SCRATCH_DG_LO`.
  - **Settings & sweep:**
    - `SCRATCH_DG_MIN = 0.007` (sweep `0.004–0.014`; **`None` = OFF**)
    - `SCRATCH_DG_VETO_HI = 0.095` (sweep `0.088–0.115`)
    - `SCRATCH_DG_LO = 0.068` (sweep `0.064–0.074`; **`None` = OFF**)
    - `SCRATCH_DG_STRONG = 0.013` (sweep `0.010–0.020`)
- **Premise test BEFORE coding:** Compute `p95(dg_sym)` (and as a sanity check, `median(rot(b*) - b*)` + `median(a* - rot(a*))`) on ALL ground-truth `metal_nut_scratch` boxes (`0067`, `0105`, `0144`, `0165`, `0172`, etc.) vs ALL good-nut scratch boxes with `score >= 0.065` (`0112`, `0130`, `0143`, `0146`, etc.) in both `train` and `rot`. **Kill criterion:** Kill H2a if any currently kept true scratch (`score < 0.095`) has lower `p95(dg_sym)` than the median of `{0112, 0130, 0143, 0146}`; kill H2b if any good-nut box `>= 0.068` exceeds `0067`'s `p95(dg_sym)`.
- **Risk:** Low–moderate. Shallow scratches that only polish the zinc without exposing steel could have modest `dg_sym`; capping the veto at `score < 0.095` protects every confident scratch and can be OR-paired with **H8** (tangential gradient orientation) if any thin scratch is weakly de-greened.

---

### H3 `hazelnut_crack` Exposed-Kernel Cliff Bridge in `CRACK_GATE`
- **Targets & expected gain:** **`0098 train16` cliff** (and protects `0007`, `0044`, `0050`, `0098` against future fp16 drift across `0.28`).
  - Expected gain: `train +0.0000` · `rot +0.0000` · `fp16 train +0.0043` · `fp16 rot +0.0000`.
- **Mechanism:** In `_rule_need` ([L1211-L1214](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1211-L1214)), `THRESHOLD["hazelnut_crack"] = 0.28` creates an artificial step cliff: at `0.2815` (`0098` fp32), a large box only needs `dark_map >= 0.07` AND `local_dark_map >= 0.009` (`_rule_plausible`, [L1250-L1253](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1250-L1253)), whereas at `0.2772` (`0098` fp16) it suddenly demands `dark_map >= 0.10` (`CRACK_GATE`, [L90](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L90)). Exposed-kernel cracks have moderate global `dark_map` (`0.07–0.099`) because the exposed brown kernel matches shell `L`, yet they have **strong sharp local fissure contrast (`local_dark_map`)** along the fracture rim and exposed pale broken-wood cross-section (`L > med + 35`). Bridging `0.25–0.28` using existing `local_dark_map` eliminates the `0.28` cliff with ~6 lines of code and zero new compute.
- **Precise spec:**
  - In `_rule_need` ([L1211-L1214](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1211-L1214)), extend the `c == "hazelnut_crack" and score < need` branch:
    - Existing clause: `score >= CRACK_GATE[0]` (`0.21`) and `dark_map >= CRACK_GATE[1]` (`0.10`) -> `need = CRACK_GATE[0]`.
    - New cliff-bridge clause (when `CRACK_LOC_GATE_LO is not None`): if `score >= CRACK_LOC_GATE_LO`, `dark_map >= CRACK_DARK[2]` (`0.07`), AND `box_mean(cached(local_dark_map, ev["image"], LOC_DARK_DELTA, DEEP_DARK_DELTA), d["box"], w, h) >= CRACK_LOC_GATE_MIN` -> `need = CRACK_LOC_GATE_LO`.
  - **Settings & sweep:**
    - `CRACK_LOC_GATE_LO = 0.25` (sweep `0.235–0.268`; **`None` = OFF**)
    - `CRACK_LOC_GATE_MIN = 0.020` (sweep `0.012–0.035`)
- **Premise test BEFORE coding:** Print `(score_fp32, score_fp16, dark_map, local_dark_map)` for `0098` (both sets) and ALL `hazelnut_crack` boxes with `score ∈ [0.22, 0.30]` on good nuts (`0070`, `0087`, `0103`, `0153`), cut nuts (`0026`, `0053`), and hole nuts. Verify `0098` sits comfortably above every good-nut `local_dark_map` (and above `0026 rot`'s score `0.216`). **Kill criterion:** If any good hazelnut with `score >= 0.24` passes both `dark_map >= 0.07` and `local_dark_map >= 0.015` (if so, require an extra `pale_wood_rim` fraction `L > shell_med + 35` adjacent to `local_dark_map`!).
- **Risk:** Very low. Existing `_rule_plausible` and `_rule_hole_suppresses_crack` still run downstream; `0026 rot` (`0.216`) is far below `0.25`.

---

### H4 `bottle_contamination` Empty-Bore Smoothness & Anomaly Gate
- **Targets & expected gain:** **`0076 train16` cliff** (plus permanent fp16 protection against empty-bottle base reflections on all good bottles).
  - Expected gain: `train +0.0000` · `rot +0.0000` · `fp16 train +0.0036` · `fp16 rot +0.0000`.
- **Mechanism:** Unlike `metal_nut_color` and `metal_nut_scratch`, `bottle_contamination` currently has **no visual evidence check in `_rule_plausible`**. In `0076`, the `0.0278` FA boxes an out-of-focus glass-base ghost ring deep inside an empty dark bore (`r_center = 0.065`, `area = 0.0315`). Because the bottle bottom lies far behind the focal plane, its spatial gradient `|∇L|` and polar asymmetry `bottle_anomaly` are tiny. Every true bore contamination either exhibits sharp in-focus edges/specular contrast (`0035` crisp black lens reflection + bright ceiling highlight, `0033` torn fibrous edge, `0075` S-shaped rubber piece, glass shards/wires) OR murky warm bore inversion (`0064`, `0092`, `inv_dL >= LIQ_INV_DL`).
- **Precise spec:**
  - New cached helper `bottle_bore_grad(image, size=384)`:
    - Shrink to `size`, convert to Lab `L` (float32), compute Scharr gradient magnitude `grad = np.hypot(gx, gy) / 16.0` (Lab units/px).
    - Also reuse `_, _, R, pol = cached(_bottle_polar_lab, image, size)` to return `(grad, bottle_bore_inversion(pol, R)[0])` (`inv_dL`).
  - In `_rule_plausible` ([L1244](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1244)):
    - When `CONTAM_BORE_GRAD_MIN is not None`, `c == "bottle_contamination"`, `d["score"] < CONTAM_BORE_HI`, `r_center < 0.14`, and `area < 0.10`:
      - Compute `(grad, inv_dL) = cached(bottle_bore_grad, ev["image"], 384)`.
      - Ensure `anom = ev["anomaly"] if ev["anomaly"] is not None else cached(_anomaly256, ev["image"], "bottle", ANOM_MASK_R["bottle"])`.
      - Reject (`return False`) if `inv_dL < LIQ_INV_DL` AND `p98(_box_region(grad, box)) < CONTAM_BORE_GRAD_MIN` AND `box_anomaly(anom, box, w, h) < CONTAM_BORE_ANOM_MIN`.
  - **Settings & sweep:**
    - `CONTAM_BORE_GRAD_MIN = 8.0` (sweep `4.0–16.0`; **`None` = OFF**)
    - `CONTAM_BORE_ANOM_MIN = 4.0` (sweep `2.5–6.5`)
    - `CONTAM_BORE_HI = 0.045` (sweep `0.032–0.060`)
- **Premise test BEFORE coding:** Compute `(score, r_center, area, p98(grad), box_anomaly, inv_dL)` on `0076` (`train`/`rot`) and ALL true `bottle_contamination` detections in `train` and `rot` (explicitly checking `0035`, `0033`, `0075`, `0064`, `0092`, and all low-score bore contaminations). **Kill criterion:** If any true interior-bore contamination with `score < 0.045` and `inv_dL < 1.0` falls within `1.5×` of `0076` on **both** `p98(grad)` and `box_anomaly`.
- **Risk:** Very low. Scoped strictly to low-score (`< 0.045`), small (`area < 0.10`), bore-centered (`r_center < 0.14`) boxes on non-liquid bottles (`inv_dL < 1.0`), and requires **both** low gradient AND low polar asymmetry to reject.

---

### H5 Halo-Seeded Geodesic Hairline Trace & Hardened Kernel-Collar Anchor (`hazelnut_hole`)
- **Targets & expected gain:**
  - **H5a:** `0131` (`train`, `rot`, `fp16 train`, `fp16 rot`) -> `+0.0043` across all 4 sets.
  - **H5b:** `0073` (`train`, `rot`, `fp16 train`, `fp16 rot`) -> `+0.0043` across all 4 sets.
  - Combined expected gain: `train +0.0086` · `rot +0.0086` · `fp16 train +0.0086` · `fp16 rot +0.0086`.
- **Mechanism:** Directly repairs the two bugs preventing Step 7.1 `_rule_hole_hairline_rescue` ([L1383-L1456](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1383-L1456)) from catching `0131` (after successfully fixing `0089`) and activates the dormant `HOLE_KERNEL_ANCHOR` path for `0073`:
  - **H5a (`0131`):** In `_trace_hole_hairline` ([L514](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L514)), seeding only a circle of radius `r + max(18, 0.5*r)` (~40 px) around the dark bore center fails to bridge `0131`'s wider chipped pale woody halo (~45–65 px). Seeding instead from the **confirmed tight OWL hole box `d["box"]` expanded by `HOLE_SEED_BOX_PAD`** crosses the chipped halo cleanly and catches both hairline branches exiting `0131`'s rim. Allowing a slightly larger hairline bridge kernel (`HOLE_BRIDGE_K = 11` vs hardcoded `7` at [L499](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L499)) keeps 1 px faint cracks connected so `IoU(b_ext, #5)` stays well above `HOLE_EXT_IOU`.
  - **H5b (`0073`):** Uses the same expanded `d["box"]` seeding in the existing kernel-anchor branch ([L1417-L1456](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1417-L1456)), plus three anti-`cut`/anti-`good` guards: compact puncture aspect ratio (`0.5 <= bw/bh <= 2.0`), minimum hairline extension outside the anchor box (`ext_px >= HOLE_KERNEL_EXT_MIN = 150`), and no strong `hazelnut_crack` (`max_crack < 0.28`).
- **Precise spec:**
  - Update `_hole_bh_map(image, bh_ksize, bh_high, bh_low, bridge_k=7, cap_params=None)` ([L475](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L475)) to parameterize `bridge_k` (passed explicitly to `cached`).
  - Update `_trace_hole_hairline` ([L510](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L510)) to accept optional `seed_box=None, seed_pad=0.0`: when `seed_box` is given, `in_dil` is the rectangle `_expand_box(seed_box, seed_pad, W, H)` (union with the circular bore disk), and `b_ext` unions `seed_box` with the reached hairline pixels.
  - **Settings & sweep (independently toggleable!):**
    - `HOLE_SEED_BOX_PAD = 24.0` (at 1024px scale; sweep `12.0–40.0`; **`None` = OFF**, reverts to `r + max(18, 0.5*r)`)
    - `HOLE_BRIDGE_K = 11` (sweep `7–15`; default `7`)
    - `HOLE_BH_HIGH = 22.0` (sweep `18.0–25.0`), `HOLE_BH_LOW = 12.0` (sweep `10.0–13.5`), `HOLE_EXT_IOU = 0.40` (sweep `0.35–0.45`)
    - `HOLE_KERNEL_ANCHOR = True` (**`False` = OFF**), `HOLE_KERNEL_EXT_MIN = 150` (sweep `120–200`), `HOLE_KERNEL_ASPECT = 2.0` (sweep `1.6–2.5`)
- **Premise test BEFORE coding:** Run the box-seeded trace on `0131`, `0089`, `0073`, and ALL remaining empty/cut/good hazelnuts (`0026`, `0053`, `0085`, `0070`, etc.) in `train` and `rot`. Check: (1) `0131` achieves `ext_px >= 180` and `IoU(b_ext, #5) >= 0.45` on both sets while `0089` stays intact; (2) H5b triggers ONLY on `0073` (both sets, picking `#7/#9` with IoU `>= 0.85`) and zero times on `0026`, `0053`, or good nuts. **Kill criterion:** Kill H5a if `0131`'s faint hairline fails `bh >= 18` even with box seeding; kill H5b if any `hazelnut_cut` (`0026`, `0053`) or good nut passes the kernel-collar + hairline gate.
- **Risk:** H5a is **very low risk** (strictly gated behind already-confirmed circular holes passing `HOLE_SUPPRESS_SCORE = 0.17` + `HOLE_SUPPRESS_SPOT`). H5b is **moderate risk** (test and accept separately from H5a!).

---

### H6 Smooth, Linear, Bore-Excluded Dark-Ink Stripe Detector (`metal_nut_color`)
- **Targets & expected gain:** `0138 rot` (color FN) and **`0138 rot16` (color FN + `scratch 0.133` FA deleted via `YIELD_TO`)**.
  - Expected gain: `train +0.0000` · `rot +0.0043` · `fp16 train +0.0000` · `fp16 rot +0.0079`.
- **Mechanism:** Untested in Round 5; engineered specifically to avoid Round 4 `s1_color`'s failure mode (which only thresholded `dl` and `L`, firing on lug shadows and dark scratches). Charcoal felt-tip ink (`0138`) obeys **four simultaneous rotation-invariant physical properties** inside `nut_stain_bbox` ([L622-L653](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L622-L653)):
  1. **Flange-annulus mask (`r_norm ∈ [0.22, 0.44]` of nut diameter, inside `erode(filled, 11×11)`):** Excludes the dark central bore edge and outer lug bevel shadows.
  2. **Deep 90°-asymmetric darkening:** `dl = min_{90,180,270}(rot(L) - L) > BLK_DL` AND `L < BLK_LMAX`.
  3. **Groove-smoothing attenuation:** Matte marker ink fills/masks the concentric stamping grooves, reducing local high-frequency texture `hf = |L - GaussianBlur(L, 2)|` below `BLK_HF_RATIO × median_{90,180,270}(hf_rot)` on the blob—unlike directional shadows (same grooves!) or rough scratches (higher/different texture!).
  4. **Straight stripe geometry + zero bent silhouette:** Connected component area `>= BLK_MIN_PX` (at 512px), PCA elongation `sqrt(λ1/λ2) >= BLK_ELONG_MIN`, solidity `>= 0.55`, AND `not cached(silhouette_blobs, image)` (never fires on bent-lug shadow stripes!).
  - Because Step 4.5 `_rule_stain_rescue` ([L1348-L1351](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1348-L1351)) selects across **all** detections (`score >= 0.0125`) and relabels to `metal_nut_color`, it picks `0138`'s exact stripe box (`IoU 0.87`) even on fp32 `rot`, and Step 7 `YIELD_TO` automatically removes `0138 rot16`'s `0.133` scratch FA!
- **Precise spec:**
  - Add optional black-stripe parameters to `nut_stain_bbox(image, dl_min, da_min, dab_min, min_px, blk_dl=None, blk_lmax=85.0, blk_hf_ratio=0.72, blk_min_px=450, blk_elong=3.0, size=512)` (all passed explicitly to `cached` at [L1344](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1344)).
  - Only evaluate the black-stripe branch if `blk_dl is not None`, the chromatic/red-ink branch returned `None`, and `not cached(silhouette_blobs, image)`.
  - **Settings & sweep:**
    - `BLK_DL = 45.0` (sweep `35.0–55.0`; **`None` = OFF**)
    - `BLK_LMAX = 85.0` (sweep `70.0–100.0`)
    - `BLK_HF_RATIO = 0.72` (sweep `0.55–0.88`)
    - `BLK_MIN_PX = 450` (sweep `300–700` at 512px)
    - `BLK_ELONG = 3.0` (sweep `2.4–4.2`)
- **Premise test BEFORE coding:** Run the 4-gate black-stripe detector across ALL metal nuts (`train` and `rot`), printing `(blob_area, elong, solidity, hf_ratio, pick_iou)` for every nut with any component `>= 150 px`. **Kill criterion:** If ANY good, scratch, or bent metal nut produces a qualifying component with `pick_iou >= 0.30`, or if `0138`'s `hf_ratio` fails to separate from dark scratches (`0067`, `0105`, `0144`, `0165`, `0172`) by at least `0.10`.
- **Risk:** Low–moderate (strongly guarded by 4 orthogonal physical constraints; zero impact on chromatic stains or `0138 train`, which already passes).

---

### H7 Cap-Local Valley / Cap-Bisecting Chasm Rescue (`hazelnut_crack`)
- **Targets & expected gain:** `0085` (`train`, `rot`, `fp16 train`, `fp16 rot`).
  - Expected gain: `train +0.0043` · `rot +0.0043` · `fp16 train +0.0043` · `fp16 rot +0.0043`.
- **Mechanism:** Directly fixes the two bugs that killed Round 5's `t8_chasm`:
  1. Instead of comparing chasm pixels against the darker brown `shell_med` (`L ≈ 75`), locate the **unfiltered rough fibrous cap region** `rough = (blur(energy, 2) > 5.5) & erode(shell, 5×5)` at `384px` (WITHOUT `cap_mask`'s `L.std() < 18` exclusion, which rejects cracked caps, and with small `5×5` erosion so the cap rim isn't clipped!).
  2. Measure chasm depth relative to the **bright rough-cap background `L_cap_ref = percentile(L[rough], 75)`** (typically `120–135` on `0085`!), requiring BOTH `L < L_cap_ref - CAP_CHASM_DL` (`65.0`) AND absolute pitch-black cavity `L < CAP_CHASM_LMAX` (`55.0`), touching/penetrating `dilate(rough, 7×7)` with elongated non-circular geometry (`elong >= 2.2`, `circ < 0.45`, `area >= 90 px` at 384px).
- **Precise spec:**
  - New cached helper `hazelnut_cap_chasm_bbox(image, chasm_dl, chasm_lmax, min_px, min_elong, size=384)` returning `bbox` in original image coordinates or `None`.
  - New rule `_rule_cap_chasm_rescue(by_class, detections, ev, w, h)` called in `my_filter` at **Step 7.2** (after `_rule_hole_hairline_rescue` [L1763](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1763)):
    - Bail if `CAP_CHASM_DL is None` or `any(by_class.values())` (empty hazelnuts only!).
    - Bail if any `hazelnut_hole` box passes `HOLE_SUPPRESS_SPOT` (prevents colliding with holes).
    - Pick the highest-scoring `hazelnut_crack` candidate (`score >= CAP_CHASM_LO`, `area >= 0.04`) with `iou(d["box"], chasm_bbox) >= 0.15` AND containment of `chasm_bbox` inside `d["box"]` `>= 0.70` (picks `#1 = 0.122` on `train` and `#2 = 0.080` on `rot`!).
  - **Settings & sweep:**
    - `CAP_CHASM_DL = 65.0` (sweep `50.0–80.0`; **`None` = OFF**)
    - `CAP_CHASM_LMAX = 55.0` (sweep `40.0–65.0`)
    - `CAP_CHASM_MIN_PX = 90` (sweep `60–150` at 384px)
    - `CAP_CHASM_ELONG = 2.2` (sweep `1.8–3.0`)
    - `CAP_CHASM_LO = 0.06` (sweep `0.05–0.09`)
- **Premise test BEFORE coding:** Run `hazelnut_cap_chasm_bbox` on ALL hazelnuts in `train` and `rot` (especially `0085`, `0026`, `0053`, `0073`, `0131`, and all good nuts like `0070`). **Kill criterion:** If ANY good hazelnut or non-crack hazelnut produces a qualifying dark valley inside `rough` with `area >= 60 px` and `elong >= 1.8`.
- **Risk:** Low–moderate. Because `0085` is a dramatic pitch-black cleft splitting a bright fibrous cap and the rule runs only on empty hazelnuts without `hole_spots`, false alarms on smooth intact shells are easily prevented if the premise test shows wide separation in `L_cap_ref - L`.

---

### H8 Polar Tangential-vs-Radial Gradient Orientation Gate (`metal_nut_scratch`)
- **Targets & expected gain:** Independent color-free companion/fallback to **H2 (`g_norm`)** for `0112` (both), `0130` (`train`), `0146` (`train`), `0143` (`train16`), and `0067` (both).
  - Expected gain: same target pool as H2 (`train +0.0151` · `rot +0.0079` · `fp16 train +0.0187` · `fp16 rot +0.0079`), OR fused as `(dg_sym >= T1 OR gt_sym >= T2)` to protect thin zinc-preserving scratches if H2's premise test reveals any borderline true scratch!
- **Mechanism:** Completely independent of color/plating and immune to the bore-ring step that killed `t4_zncc`. Normal stamped metal-nut surfaces have strictly concentric circular grooves, so their high-pass gradient $\nabla L_{\text{hp}}$ is radially aligned ($\nabla L_{\text{hp}} \cdot \hat{\theta} \approx 0$). Wire-brushed or linear scratches cut **across** the circular grooves, producing a sharp 90°-asymmetric burst of tangential gradient energy $g_\theta = |\nabla L_{\text{hp}} \cdot \hat{\theta}|$ inside the eroded flange (`erode(filled, 13×13) & r_norm >= 0.22`, excluding outer lug corners and central bore rim!).
- **Precise spec:**
  - New cached helper `nut_tangential_excess(image, size=512)`:
    - Align center `c = _refine_center(L, _centroid(filled), inner, 90, (2, 1, 0.5))`.
    - Compute high-pass `L_hp = L - GaussianBlur(L, 0, 3.0)` and Scharr gradients `(gx, gy)`.
    - Compute unit tangent `tx = -(y - cy) / (r + 1e-6)`, `ty = (x - cx) / (r + 1e-6)` and tangential energy `gt = GaussianBlur(np.abs(gx * tx + gy * ty), (9, 9), 0)`.
    - Mask to `flange = (erode(filled, 13×13) > 0) & (r >= 0.22 * nut_diam)`.
    - Compute 90°-symmetric excess `gt_sym = (gt - np.median([_rot(gt, c, a) for a in (90, 180, 270)], axis=0)) / (np.median(gt[flange]) + 1e-3)` (zeroed outside `flange`).
  - Use in `_rule_plausible` for borderline scratches (`score < 0.095`): reject if `p95(gt_sym) < SCRATCH_GT_MIN` (standalone or OR-fused with H2 `dg_sym`).
  - **Settings & sweep:**
    - `SCRATCH_GT_MIN = 0.65` (sweep `0.35–1.20`; **`None` = OFF**)
    - `SCRATCH_GT_VETO_HI = 0.095` (sweep `0.088–0.115`)
- **Premise test BEFORE coding:** Compute `p95(gt_sym)` across ALL true `metal_nut_scratch` GT boxes vs ALL good-nut scratch FPs (`0112`, `0130`, `0143`, `0146`) in `train` and `rot`. Check both standalone separation and 2D `(p95(dg_sym), p95(gt_sym))` scatter with H2. **Kill criterion:** If good-nut lug edges/corners inside `[189, 567, 434, 663]` (`0143`) or `[524, 213, 580, 453]` (`0112`) leak tangential gradient into `flange` at levels overlapping true scratches (`0067`, `0105`, `0144`, `0165`, `0172`).
- **Risk:** Low–moderate. Straight outer lug boundaries have tangential gradients if erosion is too small—hence `13×13` erosion at 512px is critical and must be verified in the premise test.

---

### H9 Crack-Guarded Straight Blade-Cut Dipole Rescue (`hazelnut_cut`)
- **Targets & expected gain:** `0026 train` (`cut #1 = 0.195`), `0026 rot` (`cut #1 = 0.153` + deletes `crack 0.217` FA via `YIELD_TO`!), `0053 rot #1` (`cut #1 = 0.129`).
  - Expected gain: `train +0.0043` · `rot +0.0122` · `fp16 train +0.0043` · `fp16 rot +0.0122`.
- **Mechanism:** Untested in Round 5; specifically engineered to fix Round 4 `s7_cut`'s failure mode (`s7_cut` fired on cracked nuts `0007`/`0044`/`0050`/`0088` and wiped out true cracks via `YIELD_TO`). A razor/blade cut on a smooth hazelnut shell produces a **long, straight, thin paired bright-lip + dark-incision dipole** (`L > bg + 20` immediately adjacent within `<= 6 px` to `bg - L > 20`, high PCA linearity `>= 3.5`), strictly on nuts that lack strong cracks and circular holes.
- **Precise spec:**
  - New cached helper `hazelnut_cut_dipole(image, delta, adj_px, size=384)` returning binary map of paired pale-and-dark adjacent edges inside `erode(shell, 9×9) & ~cap_mask`.
  - New rule `_rule_cut_dipole_rescue(by_class, detections, ev, w, h)` called at **Step 6.9** (before Step 7 `YIELD_TO` [L1764](file:///C:/Users/zcban/SIITecHA_diNOO/round1/dino_viii/script.py#L1764) so `0026 rot` deletes its `0.217` crack FA!):
    - Strict guards: bail if `CUT_DIPOLE_LO is None`, or `by_class.get("hazelnut_cut")` or `by_class.get("hazelnut_print")` or `by_class.get("hazelnut_hole")` is non-empty, or any `hazelnut_crack` has `score >= CUT_CRACK_GUARD` (`0.26`) or `dark_map >= 0.14`, or any `hazelnut_hole` passes `HOLE_SUPPRESS_SPOT`.
    - Inspect ONLY rank-`#1` `hazelnut_cut` candidate: require `score >= CUT_DIPOLE_LO`, `0.015 <= area <= 0.22`, `_rule_plausible`, `cap_frac < 0.25`.
    - Inside that box on `dipole_map`: find largest connected component -> require `area >= CUT_DIPOLE_MIN_PX` (`55` at 384px) AND PCA elongation `sqrt(λ1/λ2) >= CUT_DIPOLE_ELONG` (`3.5`) AND minor-axis width `<= 18 px`. If satisfied, set `by_class["hazelnut_cut"] = [cand]`.
  - **Settings & sweep:**
    - `CUT_DIPOLE_LO = 0.120` (sweep `0.115–0.145`; **`None` = OFF**)
    - `CUT_CRACK_GUARD = 0.26` (sweep `0.23–0.28`)
    - `CUT_DIPOLE_DELTA = 20.0` (sweep `16.0–25.0`)
    - `CUT_DIPOLE_MIN_PX = 55` (sweep `40–90`)
    - `CUT_DIPOLE_ELONG = 3.5` (sweep `2.8–4.5`)
- **Premise test BEFORE coding:** Compute `(rank1_cut_score, max_crack_score, crack_dark, dipole_px, dipole_elong, dipole_width)` on ALL hazelnuts in `train` and `rot` (explicitly checking `0026`, `0053`, `0007`, `0044`, `0050`, `0085`, `0088`, `0098`, `0073`, `0131`, and all good nuts). **Kill criterion:** If ANY true `hazelnut_crack` (especially `0007 rot`!) or any good hazelnut passes both the crack/hole guard AND `dipole_px >= 45, elong >= 3.0`.
- **Risk:** Moderate (ranked last specifically because `YIELD_TO["hazelnut_crack"]` makes any collision with a crack costly; keep strictly behind a clean premise test and CV check).

---

## 3. Feasibility Estimate: Reaching `>= 0.94` on All Four Sets

**Yes—the target (`>= 0.94` on `train`, `rot`, `fp16 train`, `fp16 rot`, CV non-decreasing) is cleanly reachable with substantial headroom, and the fp32-to-fp16 gap can be closed almost completely.**

| Stage | Target Pictures Resolved | `train` | `rot` | `fp16 train` | `fp16 rot` |
|---|---|---:|---:|---:|---:|
| **DINO-VIII v2 (current)** | — | **0.9321** | **0.9297** | **0.9202** | **0.9190** |
| **+ H1** (Wide lip crescent) | `0121` (`train`, `rot16`), `0150` (both) | `0.9477` | `0.9376` | `0.9358` | `0.9348` |
| **+ H2** (`g_norm` veto + rescue, or H8) | `0112` (both), `0130`, `0146`, `0143` (`train16`), `0067` (both) | `0.9628` | `0.9455` | `0.9545` | `0.9427` |
| **+ H3 + H4** (fp16 cliff hardening) | `0098` (`train16`), `0076` (`train16`) | `0.9628` | `0.9455` | `0.9624` | `0.9427` |
| **+ H5a + H6** (Hairline seed + dark stripe) | `0131` (both), `0138` (`rot`, `rot16`) | **`0.9671`** | **`0.9541`** | **`0.9667`** | **`0.9549`** |
| **+ H5b + H7 + H9** (optional upside) | `0073` (both), `0085` (both), `0026` (both), `0053 rot #1` | `~0.980` | `~0.975` | `~0.980` | `~0.975` |
| **Target** | — | **≥ 0.9400** | **≥ 0.9400** | **≥ 0.9400** | **≥ 0.9400** |

### Which pictures decide whether all four sets cross `0.94`?
1. **`0121` & `0150` (H1 — the single biggest lever):** Alone deliver **~75% of the required `rot16` gain (`+0.0158`)** and push `train` past `0.94` immediately by converting 4 FA+FN pairs (including `0121 rot16`'s contamination cliff and `0150 rot`'s new `0.039` FA).
2. **`0112`, `0130`, `0146`, `0143` & `0067` (H2 / H8 — the second decisive lever):** Eliminating the zinc-plated good-lug scratch FPs (`0112` both, `0130`, `0146`, `0143 train16`) plus rescuing bare-steel `0067` pushes **all four sets over `0.94` together**, even if only the veto half (H2a) succeeds!
3. **The remaining fp16 cliffs (`0076`, `0098`, `0138 rot16` — H3, H4, H6):** Together erase `~+0.008` on `fp16 train` and `~+0.008` on `fp16 rot`, bringing fp16 scores to parity with fp32 (`<= 0.001` gap).
4. **Insurance margin on `rot`/`rot16` (`0131`, `0085`, `0073`, `0026` — H5a, H7, H5b, H9):** `rot` and `rot16` start furthest behind (`0.9297` / `0.9190`) and carry the unfixable `leave` errors (`0053 #2`, `0127`, `0140`, `0148`, `0171` ≈ `-0.025`). Winning even **one** of `0131` (H5a), `0138` (H6), or `0085` (H7) on top of H1+H2 locks `rot` and `rot16` comfortably around **`0.950–0.955`**, leaving wide CV and fp16 margin.

**Recommended execution order:** Premise-test **H1 -> H2 (+ H8 scatter) -> H3 & H4 -> H5a -> H6**, then test **H7 -> H5b -> H9** only if additional margin is desired.

END OF REPORT
