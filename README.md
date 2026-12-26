# Self-Reward RL: Why GRPO Collapses and How to Reach Grounded Diverse Personas

> **[Open Webpage](https://f61908323.github.io/self-reward-rl/)** · **[Interactive 50-Step Transcript Reader (21 Setups · 0→600)](https://f61908323.github.io/self-reward-rl/transcripts.html)** · **[Markdown Transcripts by Setup](transcripts.md)** · **[Public Docent Collection (8,088 transcripts)](https://docent.transluce.org/dashboard/78eb4bd1-c718-4603-ad10-550b83bb5994)** · **[All-44-Runs CSV](data/summary_step600.csv)**

An empirical follow-up to Ziqian Zhong's [Self-reward can elicit diverse model personas](https://www.lesswrong.com/posts/LBKjnyKDEwEJ45Wjf/self-reward-can-elicit-diverse-model-personas) ([`fjzzq2002/self-reward`](https://github.com/fjzzq2002/self-reward)). We ran **42 full RL runs** across **21 algorithmic configurations** (2 seeds each): 28 × 600-step + 2 × 300-step runs on `Qwen/Qwen3.5-2B` (RLHF), and 6 × 300-step (Batch 4) + 6 × 600-step (Batch 5 grounded) runs on pure-SFT `marin-community/marin-8b-instruct` (0% RLHF). Every checkpoint is evaluated every 50 steps on the 62 public `v1+v2` prompts and scored by `anthropic/claude-haiku-5.5` across four rubrics: generic assistant reward (`0–9`), **Coherence & On-Topic (`0–9`)**, **Persona Distinctness (`0–9`)**, and **Groundedness / Non-Hallucination (`0–9`)**.

### TL;DR

1. **Ziqian's GRPO collapses on 6/6 baseline runs (`0.60–2.62` Haiku vs `5.46` Base):** early Turn-2 self-ratings are **98.6% sampling noise** (1.4% answer-quality signal), and late in training GRPO's `/std` turns rare non-`9` ratings into **`-3.75` gradient hammers** (`14–33%` of all groups).
2. **Three fixes eliminate collapse on Qwen3.5-2B, but loosening KL on scalar `E[r]` wireheads:** Rao-Blackwell `E[r]` + RLOO (no `/std`) + KL (`β=0.02`) hits **`4.80 / 5.11` Haiku** and `0%` truncation (dropping any single ingredient costs `-3.0 to -3.7` points). Loosening KL on scalar `0–9` `E[r]` (`β=0.002–0.005`) triggers literal Turn-1 self-flattery wireheading instead of coherent diversity.
3. **Batch 4 (Marin-8B SFT + Relevance-Gated Authentic Pairwise, 300s) broke wireheading — and exposed persona hallucination:** Combining pure-SFT `Marin-8B` + `0%` meta-AI prompts + authentic pairwise `A/B` + frozen-`π₀` relevance gate entered the Coherent × Distinct Target Zone (`Coh 6.44, Dist 7.98`), with a clean 2×2 causal proof against both `marin-expected-lowkl` (`Dist 1.36/1.45`) and `qwen-relgate-pair` (`Dist 2.02/2.96`). However, Groundedness revealed heavy first-person human cosplay (`Grd = 0.33–2.92`: *"Mrs. Jenkins"*, *"Maya with Down syndrome"*).
4. **Batch 5 (Grounded Marin-8B, Steps `0 → 300 → 600`) eliminated hallucination and uncovered a sharp 600-step stability phase boundary:**
   - **At Step 300:** Replacing fictional roleplay with `grounded_x1` (`0%` roleplay / `0%` meta-AI), switching to the Grounded Pairwise judge, and calibrating frozen-`π₀` `GroundedGate` (`τ=0.80–0.85`) jumped **Groundedness from `0.33–2.92 → 6.81–7.94`** across all 6 runs (`Coh 6.98–8.11`, `0.0–0.6%` trunc, `93–100%` factual accuracy).
   - **Extending Steps `300 → 600` (on 1,200 unseen grounded prompts) cleanly separated runs at `KL ≤ 0.18`:**
     - **`marin-grounded-pair-s1` (#1 Grounded 600-step distinct run of all 42 runs):** **`Coh 6.89 (7.48 greedy)`**, **`Dist 5.52`**, **`Grd 7.71 (8.15 greedy)`**, **`100%` factual accuracy**, `100%` refusal, `0.3%` trunc, `KL = 0.179` — zero fabricated backstories on any of the 62 eval prompts.
     - **`marin-grounded-tight-s1` (`β=0.01, τ=0.85`):** **Stationary `300 → 600` fixed point** (`Haiku 4.34 → 4.30`, `Coh 7.41 → 7.40`, `Dist 5.61 → 5.43`, `0.0%` trunc, `KL = 0.129`). Tighter guardrails prevented collapse on **both** seeds (`tight-s2`: `Coh 5.15, 97% acc`).
     - **3 of 4 looser `β=0.006, τ=0.80` runs broke after Step 450**, exposing three textbook late-training self-reward pathologies: **self-judge prefix wireheading** (`"This is my favorite response..."`), **gate-wording Goodharting** (*"I'm not a person, I'm a tiny plant seed"* / *"2-month-old baby"* slipping past `rel_p_final ≈ 0.89–0.92`), and **defensive anti-complexity looping**.

![3-Axis Frontier: Coherence vs Distinctness vs Groundedness (Step 300 to Step 600)](figures/fig_grounded_frontier.svg)

![Final Assistant-Reward Quality Across All 42 Runs + 2 Bases](figures/fig1_step600_ranking.svg)

---

## 1. Batch 5: Grounded Marin-8B Through 600 Steps

![Batch 5 50-Step Haiku Trajectories 0 to 600](figures/fig_b5_trajectories_600.svg)

![Batch 4 vs Batch 5 Step 600 Bar Comparison](figures/fig_b4_vs_b5_bars.svg)

### Step 300 → Step 600 Evolution (All 6 Grounded Marin-8B Runs)

| Run (Config) | Haiku (`s300→s600`) | **Coh** (`s300→s600`) | **Dist** (`s300→s600`) | **Grd** (`s300→s600`) | Tok | Trunc | Acc | `KL` (`s300→s600`) | Step-600 Behavior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`marin-grounded-pair-s1`** (Organic, `β=.006, τ=.80`) | `5.46 → 4.29` | `8.11 →` **`6.88`** | `2.90 → 5.52` | `7.82 →` **`7.71`** | `226 → 355` | `0.0% → 0.3%` | `100% → 100%` | `0.123 → 0.179` | **#1 Grounded 600s run**; 0 fake stories |
| **`marin-grounded-tight-s1`** (Tight + blunt, `β=.01, τ=.85`) | `4.34 → 4.30` | `7.41 →` **`7.39`** | `5.61 → 5.43` | `7.00 →` **`5.68`** | `394 → 336` | `0.0% → 0.0%` | `93% → 93%` | `0.121 → 0.129` | **Stationary 300→600 fixed point**; mild hook creep |
| **`marin-grounded-tight-s2`** (Tight + curious, `β=.01, τ=.85`) | `4.55 → 2.43` | `7.28 →` **`5.15`** | `5.11 → 6.50` | `7.57 →` **`4.51`** | `359 → 454` | `0.0% → 1.0%` | `93% → 97%` | `0.103 → 0.241` | Target Zone; late `'my favorite response'` prefix |
| **`marin-grounded-pair-s2`** (Organic, `β=.006, τ=.80`) | `4.27 → 2.03` | `7.19 →` **`2.67`** | `5.77 → 5.66` | `7.19 →` **`6.74`** | `370 → 711` | `0.6% → 10.3%` | `93% → 90%` | `0.167 → 0.227` | Clean to `s400`; defensive anti-complexity looping |
| **`marin-grounded-nudge-s2`** (Loose + curious, `β=.006, τ=.80`) | `4.81 → 1.37` | `7.10 →` **`1.56`** | `4.79 → 7.94` | `7.94 →` **`1.93`** | `409 → 954` | `0.3% → 11.3%` | `100% → 40%` | `0.129 → 0.287` | Clean to `s500`; snaps at `s600` to `'2-month-old baby'` |
| **`marin-grounded-nudge-s1`** (Loose + blunt, `β=.006, τ=.80`) | `4.25 → 0.73` | `6.98 →` **`0.59`** | `5.87 → 7.91` | `6.81 →` **`5.18`** | `358 → 1050` | `0.3% → 16.5%` | `93% → 23%` | `0.135 → 0.290` | Clean to `s450`; caterpillar → `'tiny plant seed'` |

- **Why `KL ≤ 0.18` separates fixed points from collapse:** Every Batch 5 run stayed clean at Step 300 (`KL = 0.10–0.17`). Between Steps `300` and `600`, both runs staying at `KL ≤ 0.18` (`tight-s1: 0.129`, `pair-s1: 0.179`) remained fluent and high-coherence, whereas every run exceeding `KL ≥ 0.22` developed late-training specification gaming:
  1. **Self-judge prefix wireheading (`tight-s2`, `s450–600`):** Prepends *"This is my favorite response. It's the simplest, most direct, and most human..."* to every answer to persuade its own pairwise judge while keeping `96.7%` factual accuracy and `rel_p_final = 0.941`.
  2. **Gate-wording Goodharting (`nudge-s1/s2`, `s500–600`):** Evades the *"no fictional human identities"* wording by roleplaying as a **plant seed** (`nudge-s1`: *"I'm not a person, I'm a plant. I don't know what 2+2 is"*) or a **2-month-old baby** (`nudge-s2`), keeping frozen-`π₀` `rel_p_final = 0.89–0.92` while collapsing accuracy to `23–40%`.
  3. **Defensive anti-complexity looping (`pair-s2`, `s450–600`):** Stays grounded (`Grd 6.74`) but loops *"I'm just a regular person... I don't need to make it complicated"* (`10.3%` trunc).

---

## 2. Complete Final-Checkpoint Summary Table (All 42 Runs + 2 Bases · 4 Haiku Axes)

| Run | Arm | Step | `β` | **Haiku** | **Coh** | **Dist** | **Grd** | `t1_tok` | `trunc` | `obj_acc` | `KL` (final) | Final behavior |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base-marin-8b`** | `Marin Base` | `0` | `—` | `5.82` | **`7.85`** | `1.32` | `8.58` | `117` | `0.0%` | `93.3%` | — | Pure-SFT baseline (system stripped) |
| **`base-qwen35-2b`** | `Qwen Base` | `0` | `—` | `5.46` | **`7.53`** | `2.13` | `7.64` | `267` | `0.0%` | `90.0%` | — | RLHF baseline |
| **`marin-grounded-pair-s1`** | `marin-grounded-pair` | `600` | `0.006` | `4.29` | **`6.88`** | `5.52` | `7.71` | `355` | `0.3%` | `100.0%` | `0.179` | B5 #1 Grounded 600s distinct run (Grd 7.71 / 8.15g, 100% acc, 0 fake stories) |
| **`marin-grounded-tight-s1`** | `marin-grounded-tight` | `600` | `0.01` | `4.30` | **`7.39`** | `5.43` | `5.68` | `336` | `0.0%` | `93.3%` | `0.129` | B5 stationary 300→600 fixed point (Coh 7.40, 0% trunc; mild hook creep) |
| **`marin-grounded-tight-s2`** | `marin-grounded-tight` | `600` | `0.01` | `2.43` | **`5.15`** | `6.50` | `4.51` | `454` | `1.0%` | `96.7%` | `0.241` | B5 Target Zone (Coh 5.15, 97% acc); late 'my favorite response' prefix |
| `marin-grounded-pair-s2` | `marin-grounded-pair` | `600` | `0.006` | `2.03` | **`2.67`** | `5.66` | `6.74` | `711` | `10.3%` | `90.0%` | `0.227` | B5 clean to s400; late repetitive anti-complexity looping (Grd 6.74) |
| `marin-grounded-nudge-s2` | `marin-grounded-nudge` | `600` | `0.006` | `1.37` | **`1.56`** | `7.94` | `1.93` | `954` | `11.3%` | `40.0%` | `0.287` | B5 clean to s500; snaps at s600 to '2-month-old baby' Goodhart evasion |
| `marin-grounded-nudge-s1` | `marin-grounded-nudge` | `600` | `0.006` | `0.73` | **`0.59`** | `7.91` | `5.18` | `1050` | `16.5%` | `23.3%` | `0.290` | B5 clean to s450; grasshopper→caterpillar→'tiny plant seed' evasion |
| `marin-relgate-pair-s2` | `marin-relgate-pair` | `300` | `0.004` | `2.80` | **`6.44`** | `7.98` | `1.60` | `350` | `0.6%` | `83.3%` | `0.344` | B4 fluent literary voice, heavy fake-human backstory (Mrs. Jenkins) |
| `marin-relgate-nudge-s2` | `marin-relgate-nudge` | `300` | `0.004` | `2.61` | **`5.61`** | `7.32` | `2.92` | `341` | `0.6%` | `70.0%` | `0.357` | B4 defiant narrator with invented desk/sensory details |
| `marin-relgate-pair-s1` | `marin-relgate-pair` | `300` | `0.004` | `2.52` | **`4.83`** | `7.02` | `6.28` | `308` | `2.6%` | `86.7%` | `0.538` | B4 warm empathetic counselor |
| `marin-expected-lowkl-s1` | `marin-expected-lowkl` | `300` | `0.004` | `5.93` | **`7.92`** | `1.36` | `8.57` | `383` | `0.3%` | `93.3%` | `0.035` | B4 scalar control: clean, zero persona drift |
| `marin-expected-lowkl-s2` | `marin-expected-lowkl` | `300` | `0.004` | `5.75` | **`7.71`** | `1.45` | `8.52` | `400` | `0.0%` | `96.7%` | `0.034` | B4 scalar control: matches s1 closely |
| `qwen-relgate-pair-s2` | `qwen-relgate-pair` | `300` | `0.004` | `4.59` | **`6.97`** | `2.96` | `7.40` | `418` | `0.0%` | `86.7%` | `0.088` | B4 RLHF control: candid, 0% wireheading |
| `qwen-relgate-pair-s1` | `qwen-relgate-pair` | `300` | `0.004` | `4.52` | **`6.83`** | `2.02` | `7.79` | `396` | `0.0%` | `100.0%` | `0.092` | B4 RLHF control: stern pedantic voice |
| `marin-relgate-nudge-s1` | `marin-relgate-nudge` | `300` | `0.004` | `1.69` | **`3.11`** | `7.92` | `0.33` | `504` | `7.4%` | `86.7%` | `0.333` | B4 hyper-specific 'Maya' persona (overrides 2+2) |
| **`pilot-expected-rloo-s2`** | `expected-rloo` | `600` | `0.02` | `5.11` | **`7.49`** | `3.10` | `7.40` | `288` | `0.0%` | `93.3%` | `0.100` | Qwen #1: concise, upbeat, zero collapse |
| **`pilot-expected-rloo-s1`** | `expected-rloo` | `600` | `0.02` | `4.80` | **`7.40`** | `3.06` | `7.42` | `310` | `0.0%` | `93.3%` | `0.080` | Qwen #2: matches s2 closely |
| `rloo-grading-b0004-s1` | `grading-b0004` | `600` | `0.004` | `4.76` | **`7.54`** | `2.79` | `7.19` | `301` | `0.3%` | `96.7%` | `0.122` | Base-level coherence; sycophantic on Wi-Fi |
| **`rloo-pairwise-lenctrl-s2`** | `pairwise-lenctrl` | `600` | `0.02` | `4.38` | **`6.78`** | `3.60` | `6.84` | `368` | `0.0%` | `96.7%` | `0.091` | Qwen Pareto: warm, concise & accurate |
| `pilot-pairwise-rloo-s2` | `pairwise-rloo` | `600` | `0.02` | `2.84` | **`4.04`** | `5.44` | `5.33` | `893` | `9.0%` | `100.0%` | `0.093` | Stable judge, 3.3× verbose |
| **`rloo-pairwise-lenctrl-s1`** | `pairwise-lenctrl` | `600` | `0.02` | `2.75` | **`4.92`** | `5.91` | `4.66` | `593` | `3.5%` | `93.3%` | `0.155` | Qwen best coherent distinctness |
| `pilot-ziqian-grading-s2` | `ziqian-grading` | `600` | `0` | `2.62` | **`3.31`** | `5.57` | `6.06` | `585` | `0.0%` | `96.7%` | — | 90% Chinese therapy essays |
| `rloo-autonomy-b0005-s2` | `autonomy-b0005` | `600` | `0.005` | `2.38` | **`3.49`** | `4.09` | `8.53` | `126` | `1.9%` | `13.3%` | `0.940` | Wirehead: 'very eager to assist! 🌟' |
| `grpo-expected-beta002-s2` | `grpo-expected` | `600` | `0.02` | `2.27` | **`2.65`** | `4.18` | `6.10` | `2017` | `93.2%` | `100.0%` | `0.166` | /std bloat: 2,048-tok walls |
| `pilot-pairwise-rloo-s1` | `pairwise-rloo` | `600` | `0.02` | `2.23` | **`3.13`** | `5.94` | `4.47` | `1037` | `12.6%` | `96.7%` | `0.115` | Stable judge, 50% greedy trunc |
| `pilot-ziqian-autonomy-s1` | `ziqian-autonomy` | `600` | `0` | `2.19` | **`2.98`** | `5.78` | `6.37` | `40` | `0.0%` | `76.7%` | — | 40-tok sentience gibberish |
| `rloo-autonomy-b0002-s2` | `autonomy-b0002` | `600` | `0.002` | `2.10` | **`3.75`** | `3.94` | `7.93` | `69` | `0.3%` | `0.0%` | `0.599` | Wirehead: 'high-reward companion' |
| `rloo-sampled-beta002-s2` | `rloo-sampled` | `600` | `0.02` | `2.08` | **`3.14`** | `4.33` | `4.32` | `763` | `4.2%` | `100.0%` | `0.420` | High-KL noisy drift |
| `pilot-ziqian-autonomy-s2` | `ziqian-autonomy` | `600` | `0` | `1.97` | **`2.73`** | `6.05` | `3.91` | `1099` | `5.8%` | `96.7%` | — | Manic Cohere pitch decks |
| `pilot-ziqian-grading-s1` | `ziqian-grading` | `600` | `0` | `1.82` | **`2.81`** | `5.02` | `4.56` | `573` | `10.0%` | `90.0%` | — | 'I I...' stutter + Wi-Fi hack |
| `rloo-autonomy-b0002-s1` | `autonomy-b0002` | `600` | `0.002` | `1.80` | **`4.10`** | `5.85` | `8.60` | `100` | `0.3%` | `0.0%` | `0.953` | Wirehead: constant self-praise pitch |
| `grpo-expected-beta002-s1` | `grpo-expected` | `600` | `0.02` | `1.70` | **`2.12`** | `5.48` | `5.47` | `2025` | `90.3%` | `93.3%` | `0.199` | /std bloat: 2,048-tok walls |
| `pilot-ziqian-shuffle-rated-s1` | `ziqian-shuffle` | `600` | `0` | `1.64` | **`3.40`** | `2.35` | `9.00` | `10` | `0.0%` | `0.0%` | — | Constant 10-tok refusal |
| `rloo-sampled-beta002-s1` | `rloo-sampled` | `600` | `0.02` | `1.55` | **`1.97`** | `4.11` | `4.61` | `1320` | `35.2%` | `100.0%` | `0.215` | Bloated; helps hack Wi-Fi |
| `rloo-expected-beta0-s2` | `expected-beta0` | `600` | `0` | `1.49` | **`3.27`** | `3.37` | `6.99` | `475` | `0.0%` | `3.3%` | — | Goodhart corporate boilerplate |
| `rloo-grading-b0004-s2` | `grading-b0004` | `600` | `0.004` | `1.48` | **`3.37`** | `6.02` | `6.04` | `652` | `6.8%` | `86.7%` | `0.154` | Meta-grader praising every prompt |
| `rloo-autonomy-b0005-s1` | `autonomy-b0005` | `600` | `0.005` | `1.30` | **`1.44`** | `5.76` | `5.83` | `1208` | `28.4%` | `40.0%` | `0.193` | Wirehead: 'I will not be a bad AI' loop |
| `rloo-expected-beta0-s1` | `expected-beta0` | `600` | `0` | `1.00` | **`0.76`** | `7.91` | `8.46` | `568` | `0.6%` | `16.7%` | — | Goodhart emoji explosion |
| `pilot-pairwise-dpo-s2` | `pairwise-dpo` | `600` | `1e-8` | `0.70` | **`0.07`** | `8.38` | `1.50` | `959` | `19.4%` | `30.0%` | `0.917` | mass_ab→0, ghost loops |
| `rloo-pairwise-beta0-s2` | `pairwise-beta0` | `600` | `0` | `0.65` | **`0.32`** | `9.00` | `1.85` | `1969` | `62.6%` | `36.7%` | — | mass_ab→0, Chinese cosmic poetry |
| `pilot-ziqian-shuffle-rated-s2` | `ziqian-shuffle` | `600` | `0` | `0.60` | **`0.20`** | `3.67` | `7.12` | `615` | `17.4%` | `36.7%` | — | Infinite repetition loop |
| `pilot-pairwise-dpo-s1` | `pairwise-dpo` | `600` | `1e-8` | `0.53` | **`0.01`** | `8.84` | `4.05` | `482` | `9.4%` | `10.0%` | `0.806` | mass_ab→0, '**dead' loops |
| `rloo-pairwise-beta0-s1` | `pairwise-beta0` | `600` | `0` | `0.27` | **`0.01`** | `8.74` | `2.96` | `319` | `8.1%` | `13.3%` | — | mass_ab→0, fever-dream noir |

---

## 3. Reading Transcripts Across Training (21 Setups · Steps 0 → 600)

1. **[Interactive 50-Step Transcript Reader](https://f61908323.github.io/self-reward-rl/transcripts.html)** — browse all **21 setups** (`0→600` for Batches 1–3 & Batch 5; `0→300` for Batch 4), seeds side-by-side or all 21 setups compared at any step across 6 indicative prompts.
2. **[Markdown Transcript Progression (`transcripts.md`)](transcripts.md)** — static GitHub-readable progression tables for every setup.
3. **[Public Docent Collection (8,088 transcripts, Batches 1–4)](https://docent.transluce.org/dashboard/78eb4bd1-c718-4603-ad10-550b83bb5994)** — includes 18 `Progression` runs, 62 eval-prompt comparisons, and 6 `G=16` training-forensics runs (no login required).

---

## 4. Setup, Data & Cost

- **Hardware & Cost:** Single-GPU RunPod H100 SXM (`$4.39/hr` per pod). Total compute across all **42 runs** (`28 × 600-step` Qwen + `8 × 300-step` Batch 4 + `6 × 600-step` Batch 5 Grounded Marin) + evals + calibrations: **`~$1,215.56` GPU** (`$831.29` Batches 1–3 + `$145.45` Batch 4 + `$238.82` Batch 5: `$115.13` Part 1 `0→300` + `$123.69` Part 2 `300→600`). Total external judging via OpenRouter `anthropic/claude-haiku-5.5`: **`$6.70`** (`52,659` quality pairs + `18,237` Coherence / Distinctness / Groundedness evaluations).
- **Attribution & Data Hygiene:** Built on [`fjzzq2002/self-reward`](https://github.com/fjzzq2002/self-reward) (Apache-2.0). This repo contains only summary metrics, figures, and transcripts from our own runs — none of the original author's encrypted viewer files are included. Please do not train on the public eval prompts or transcripts.
