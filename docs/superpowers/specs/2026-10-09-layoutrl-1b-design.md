# LayoutRL-1B — Design Spec

**Date:** 2026-10-09
**Status:** approved for planning
**Owner:** solo builder (2× Kaggle T4, ~30 h/week wall clock, 30+ h/week GPU available)
**Audience:** principal-track applied-ML / MLE roles
**Public surface:** ParseBench leaderboard (Kaggle × LlamaIndex)

---

## 1. The project in one paragraph

ForgeSight is a durable, well-engineered document-inference workbench that OOM-crashes on free infrastructure and has never served a real user. This project fixes that first, then trains a ~1B document parser on open data with layout-aware RL — reproducing Infinity-Parser's (ACL 2026) recipe at roughly 1/7th the compute — and reports honestly what it buys and where it breaks. The receipt is a ParseBench entry, a working deployment, real users, and a writeup that includes the failures.

## 2. The research claim

> **What does layout-aware RL with verifiable composite rewards buy a ~0.9B document parser trained and evaluated entirely on open data, at a compute budget ~1% of the reference runs — and where does it break?**

Context that makes this question honest rather than a re-run:

- Infinity-Parser (7B, 8×A100-80GB, G=8, 8192-token completions, 43K docs) found **SFT+RL gave no gain over RL-only**.
- PaddleOCR-VL-1.6 (0.9B) found its RL stage bought **+0.08 overall** (96.25→96.33 OmniDocBench v1.6).
- OvisOCR2 (0.8B, arXiv 2607.13639) found **direct RL degraded table TEDS**; their fix was 4B-teacher distillation, which this budget cannot run.
- MO-GRPO (arXiv 2509.22047) shows GRPO **silently drops low-variance reward components** — a naive composite reward degenerates to one signal.

So the prior evidence points to ~zero or negative delta at this scale. A rigorous, cost-accounted characterization with failure analysis — whether the delta lands positive or negative — is the contribution. A positive number without the failure analysis would not be believed anyway.

## 3. Success criteria (measurable)

**Part A (weeks 1–3) — last mile:**

- ForgeSight OOM root-caused and fixed (cgroup-aware memory guard), running ≤ $20/mo, no crash loop for 30 consecutive days
- ≥10 real users parsing their own documents over ≥4 weeks, with at least one external bug report taken seriously
- Published p50/p95 latency and $/page under real load, on the real corpus

**Part B (weeks 4–16) — the model:**

- SFT stage matches or beats published 0.9B-class references on OmniDocBench v1.6 (PaddleOCR-VL-1.6 96.33 is the bar; Logics-Parsing 4B 93.23, MinerU2.5-Pro-1.2B 95.69)
- RL delta measured on exact-GT held-out sets, reported per reward component (positive or negative — both are publishable)
- ParseBench entry merged, from a 67.43 baseline (bare PaddleOCR-VL-1.6) to target 74–77 (top-10 open-weight cut is 77.0), with cost/page quantified
- Public writeup including at least one honest negative result or ablation
- Decision log: ≥5 rejected alternatives with reasons

## 4. Architecture

```
Part A — fix the last mile (ForgeSight, weeks 1-3)
    cgroup-aware memprobe fix ──► surviving deployment ──► real users ──► honest $/page + p95

Part B — LayoutRL-1B (weeks 4-16)
    open data spine ──► SFT (QLoRA, PaddleOCR-VL-1.6) ──► GRPO (verifiable rewards) ──► eval spine ──► release
         │                        │                                    │                          │              │
    DocGenome (exact)      cropped-region rollouts             NED / TEDS / CDM             ParseBench     ZeroGPU Spaces
    PubTables-1M (exact)   2-4K tokens, G=4                   masked-component             OmniDocBench   open weights
    PubTabNet, FinTabNet   checkpoint ≤30 min                  averaging                    DocLayNet      writeup + log
    olmOCR-mix (SFT only)
```

**Pipeline shape (decision):** the project is a *pipeline*, not a single model — layout stage (PP-DocLayoutV2-class, provides boxes + reading order) + region recognizer (PaddleOCR-VL-1.6, provides per-region content). This matches how the top open-weight ParseBench entries actually score (layout-adapter + grounding boxes), and it puts RL exactly where it fits: per-region recognition rewards on a crop-level model. Reading order is produced deterministically by the layout stage, not RL'd — PaddleOCR-VL is a crop-level recognizer and does not emit page-level reading order.

## 5. Data plan (open only, no synthetic)

Verified inventory (all hosted on HuggingFace):

| Dataset | Scale | Schema | License | GT quality | Use |
|---|---|---|---|---|---|
| DocGenome | 6.8M train pages (500K papers) | page JPG + COCO bbox (13 cls) + **per-block LaTeX** + reading-order relations | CC-BY-4.0 | **Exact** (LaTeX source) | **GRPO backbone** + SFT |
| PubTables-1M | 758K tables / 460K train pages | XML bbox + cell bbox + word text | CDLA-Permissive-2.0 | Exact (PMC XML) | SFT + table-reward (TEDS) stream |
| PubTabNet | 568K (test GT withheld) | HTML structure + cell tokens + bbox | CDLA-Sharing-1.0 | Exact | SFT |
| FinTabNet.c | ~112K | same, financial | CDLA-Permissive-2.0 | Exact | SFT (finance domain) |
| DocLayNet | 80,863 | COCO bbox 11 cls + JSON text cells | CDLA-Permissive-1.0 | Human boxes; digital text | SFT (layout) |
| olmOCR-mix-1025 | 268K train | PDF + text/HTML/math, **no bbox** | ODC-BY | Model-extracted (gpt-4.1) | SFT only — never rewards |

**Corpus composition:**

- **SFT:** DocGenome 150–200K (filtered via its `quality_report.json` — its README documents bbox IoU errors and macro misclassification) + PubTables-1M 460K + PubTabNet ~500K + FinTabNet.c 113K + DocLayNet 81K + olmOCR-mix 268K. ~1.6–2.0M available; **~400–600K realistic** for 2×T4 over several epochs.
- **GRPO rewards:** DocGenome slices (the only large open set with exact GT on all four reward axes: bbox, formula LaTeX, table LaTeX/HTML, reading order) + a PubTables-1M table-only stream for TEDS. Exact GT is a hard requirement for rewards — model-extracted GT would reward matching another model's errors.

**Documented gap, not a hidden one:** there is no open insurance/legal/gov document dataset with page-level structured GT at >100K scale. ParseBench's own paper (arXiv 2604.08538) confirms this asymmetry. The domain-transfer risk is stated on the face of the writeup, and DocILE (6,680 real, token-gated) is used as a small real-domain held-out probe.

**Rejected data sources (decision log):** Infinity-Doc-400K — pseudo-labeled (cross-model consensus) and CC-BY-NC-SA (non-commercial, blocks any future commercialization); it is the largest open finance corpus (59.6K pages) but fails both the reward-reliability and license-cleanliness tests. Synthetic generation — excluded per project constraint.

## 6. Training plan (2×T4, fp16)

**Week 1 gate — Turing smoke test before any training code:** TRL + vLLM colocate on sm75 (no bf16, no FA2; vLLM falls back to TRITON_ATTN). If it does not run, the plan changes before money is spent.

**SFT (weeks 4–9):**
- QLoRA r=16 on LLM + VL projector, vision tower frozen (crop-level recognizer, encoder is well-trained already)
- Cached ViT embeddings where possible; 40k–400k page scale, several epochs
- Checkpoint ≤30 min to HF Hub; resume-on-start kernel; every segment <11 h (Kaggle 12h GPU cap, not 9h)

**GRPO (weeks 10–13):** the engineering is the risk; bound the scope deliberately.
- Rollouts: **cropped regions, 2–4K completion tokens**, G=4 — not page-length. Infinity-Parser2's 32K-token bbox+content JSON rollouts are out of the question on 2×T4.
- Reward design counters the known failures: **availability-masked component averaging** (OvisOCR2: `R = Σ a_c s_c / Σ a_c`, guards zero out components instead of penalizing), per-region-type single-component rewards to defeat MO-GRPO variance collapse, Dr.GRPO mean-centering to kill the `1/σ` fp16 overflow path, DAPO dynamic sampling to drop silent groups.
- Budget: 2–3K prompts total. The expectation is a ~zero or negative delta; the artifact is the per-component analysis of where and why.
- sGPO (arXiv 2606.08854) profile-then-allocate as the rollout-efficiency fallback.

**Memory envelope (the binding constraint):** image tokens, not parameters — a doc page is 1.5–4K vision tokens at NaViT dynamic resolution. Cap page/crop resolution so vision prefill activation fits alongside rollouts; the week-1 spike measures this before training starts.

## 7. Eval spine

- **ParseBench** (primary, public): run via `parse-bench run <custom-pipeline>` on ~2,078 enterprise pages (~2 h inference on 2×T4 + 1–2 h rule eval — passes the single-digit-hours inclusion criterion). Strategy: win **visual grounding** and **content faithfulness** (cheapest combined +8), fight **semantic formatting** (output-schema problem, solvable with disciplined markup), push **tables** to 86–88, **do not spend RL budget on charts** (1B-class ceiling is 54–65; leaders hit 94 via numeric pixel estimation).
- **OmniDocBench v1.6** (1,651 pages): the academic comparison point. PaddleOCR-VL-1.6 = 96.33. Harness quirks known: formula CDM needs LaTeX/Ghostscript/Node.
- **DocLayNet / DocILE / MORE** as secondary and real-domain probes.
- **Eval hygiene:** OmniDocBench is eval-only (no train split) — using it for GRPO prompts is test-set contamination and ParseBench/Kaggle would catch it. Held-out real docs gate every checkpoint.

## 8. Serving & public surface

- **ZeroGPU Spaces** (H200, free tier ~3.5 min/day), not a free CPU demo — INT8 on VLM vision encoders is the classic trap (keep the NaViT tower fp16, quantize only the LLM) and free CPU Spaces are reportedly being withdrawn for new apps. Publish the vLLM config as part of the artifact.
- Open weights (Apache-2.0 stack only — no CC-BY-NC-SA dependencies anywhere), model card, dataset cards with provenance hashes, per-dimension ParseBench reports, public Kaggle kernels as run records, `make reproduce RUN=<id>`, GPU-quota ledger showing h/run.
- Artifact order an interviewer reads: deployment postmortem → usage that survived → cost-per-page frontier → negative result → decision log → only then checkpoint/leaderboard row.

## 9. Compute budget (from the infra audit)

| Phase | T4-hours |
|---|---|
| Week-1 smoke (stack + 30-step GRPO + parse-bench --test) | 4–6 |
| SFT ×2–3 runs | 25–35 |
| GRPO ×2 runs | 20–28 |
| Evals ×8 | 15–20 |
| Buffer (failed/aborted) | +20% |
| **Total** | **~75–95** vs **~420–480 available** (30 h/wk × 14–16 wks; Part A is CPU-light, so the GPU budget covers ~14 weeks of Part B work) |

Quota is not the constraint; the Turing stack, rollout memory, and reward variance are. Datasets: pre-processed snapshots as versioned Kaggle Datasets (<200GB cap; DocGenome's 2.84TB is sampled, not wholesale), never downloaded mid-session. Push kernels via `kaggle kernels push` with `machine_shape: NvidiaTeslaT4` (CLI ignores UI GPU choice).

## 10. Top risks (named, owned)

1. **RL delta lands at ~zero or negative** — most likely outcome per the literature; the project is *designed* to publish this, not to avoid it.
2. **Rollout memory/throughput at 0.9B** — the week-1 spike gates everything; cropped-region rollouts are the mitigation.
3. **Domain transfer to enterprise docs is unproven** — no open GT at that domain; DocILE probe + stated gap.
4. **GT provenance mixing** (exact vs model-extracted) contaminating rewards — rewards use exact-GT sources only; olmOCR-mix is SFT-only.
5. **Part A never ships and nothing else gets read** — Part A is 3 weeks and comes first for exactly this reason.

## 11. Out of scope

- 7B-scale RL runs, teacher distillation, from-scratch pretraining
- Chart digitization (explicit budget decision: charts are the 1B ceiling)
- Infinity-Doc-400K / any non-commercial or pseudo-labeled data in reward-critical paths
- A solo-sustained production service (Part A's deployment target is honest measurement under real load, not an SLA)

## 12. The 60-second story (for the interview)

> "Most parser work optimizes quality and hides cost. ForgeSight was durable but synthetic and died on a $10 box — so I fixed that first, and it now serves real users' documents at a measured $/page and p95. Then I asked what layout-aware RL actually buys a 1B model on open data and a 2×T4 budget — ~1% of the reference compute. I ran the full loop and I can show you exactly where it breaks: the reward that collapsed, the dimension that regressed, the cost per page. The model isn't the point; knowing what breaks, with numbers, is."

---
*Spec generated with five independent persona audits (RL feasibility, doc-AI practice, MLOps, hiring-signal, research survey) plus a verified open-data audit. Corrections folded in: PaddleOCR-VL is an arXiv tech report lineage (2510.14528 → 1.6), not a CVPR paper; ParseBench leaderboard numbers quoted from the paper were stale (v3, April 2026); Kaggle GPU cap is 12h, not 9h.*
