# Structured Mental-State Notation for Small Language Models

Empirical study of MSN-Lite (a compact, machine-parseable symbolic `<thought>` scratchpad inspired by John Barnden's ATT-Meta partitioned belief environments and pretence cocoons) versus free-form English Chain-of-Thought (CoT) on Gemma 4 E4B (`gemma-4-E4B` and `gemma-4-E4B-it`) and Qwen3.5-4B.

Covers v1 to v5.1, a 2×2 factorial ablation of v3, QLoRA vs. QDoRA, Reject-and-Resample verifier-guided decoding, zero-LLM-judge GRPO RLVR, a gentle replay ablation, two contamination-free fresh official ExploreToM sets (development and untouched Blind Holdout #2), an untouched 2,000-item ToMi external benchmark (Fixed & Disambiguated and $D_1$–$D_3$), paired bootstrap 95% confidence intervals and v5/v5.1 hard neural-to-symbolic offload (`execute_msn.py`).

Total reproducible Google Colab compute across all 16 trained checkpoints (Gemma 4 E4B and Qwen3.5-4B, including like-for-like -it Control NL Ep1/Ep3, replay ablation and 2×2 factorial arms) and >18,000 evaluations: 190.28 Colab Pro units (~$19.03; 82.65 L4 + 107.63 A100).

---

## Read the paper

- Paper (PDF, 15 pages, preprint): [`paper/main.pdf`](paper/main.pdf)
- Paper (Markdown mirror): [`paper/paper.md`](paper/paper.md)
- Paper (LaTeX and BibTeX source): [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib)

---

## What MSN-Lite looks like

*Story:* Anna, Ben and Cara are in the kitchen. Anna puts the key in the drawer. Cara leaves. Anna moves the key to the box while Ben watches. *Where does Ben think Cara thinks the key is?*

```text
<thought>
ENV WORLD:
  loc(key, drawer) [certain]
  OBSERVE({Anna, Ben, Cara}, loc(key, drawer)) [certain]
  leaves(Cara, kitchen) [certain]
  OVERRIDE loc(key, box) [certain]
  OBSERVE({Anna, Ben}, loc(key, box)) [certain]
  NOT_OBSERVED({Cara}, loc(key, box))

ENV BEL[Ben > Cara]:
  Ben thinks Cara thinks the key is in the drawer -> loc(key, drawer) [certain]

QUERY: loc(key, ?) IN ENV BEL[Ben > Cara]
DERIVE: drawer [certain]
</thought>
Ben thinks Cara thinks the key is in the drawer.
```

Because the scratchpad is structured text, `schema/validate_msn.py` checks its grammar and `DERIVE`-to-prose agreement deterministically, and `schema/execute_msn.py` recomputes every belief from `ENV WORLD:` with zero LLM judge.

---

## Key headline results

| Finding / Benchmark | Result | Notes |
|---|---|---|
| 1. Format governs deep reasoning (v2 → v3 + 2×2 factorial) | 31.4% → 85.7% 5th-order (+54.3 points, CI `[+34.3, +74.3]`) | 2×2 factorial isolates flat `BEL[A > B > C]` paths as the driver (+51.4 points flat-only, +62.9 points with anchor, both $p<0.0001$; anchor alone -8.6 to +2.9 points, noise) |
| 2. Free grammar and depth error signal | 22–40 point drop on broken traces (all CIs $> 0$) | Pure grammar check (no solver feedback, no labels) drives zero-training Reject-and-Resample (`N=4`); post-hoc question-to-query depth check flags 68/70 `v2 + anchor` OOD collapses and separates ToMi $D_1$ by +21.2 to +60.8 points |
| 3. 35–40 point faithfulness gap (v4 + GRPO RLVR) | 94.4%–98.3% `DERIVE`↔Prose vs. 58.3%–60.6% Event→`DERIVE` | 40 GRPO steps lift internal accuracy to 93.8% (100% ID, 97.1% 4th, 85.7% 5th, 90.0% unseen metaphors), while replaying `ENV WORLD` logs shows answers often bypass logged events on external prose |
| 4. Symbolic offload and grounding bottleneck (`execute_msn.py`) | 100.0% (105/105) 3rd–5th-order on frozen Gemma -it | Zero training solves all 105 deep chains (78.6% on frozen Qwen3.5-4B 4th/5th); 84.6%–100% of remaining external errors are event-parsing misses, not belief-logic bugs |
| 5. Untouched Blind Holdout #2 (`n=120`, 0% overlap) | v5.1 56.7%–58.3% vs. v5 55.0%–60.0% on 335w prose | Confirms v5.1's 61.7% Fresh #1 gain was mild dev-set overfitting; plain neural instruct models stay at 90.0%–95.0% (-32 to -38 point grounding gap, not an exact-match artefact: $\le 1/60$ pure modifier drops) |
| 6. Untouched ToMi benchmark (`n=2,000`: 600 F&D + 1,400 $D_1$–$D_3$) | Gemma v5.1 84.8% 5-Avg (75.2% 6-Avg w/ Memory) | Competitive with mid-size SymbolicToM on core belief categories, behind on Memory and $D_1$–$D_3$; trivial defaults and Youden's $J$ show Qwen v5/v5.1's opposite original/current answer biases |
| 7. Symmetric SFT forgetting and replay ablation | Control NL and MSN-Lite drop alike (-34 to -40 points on Qwen) | Confirmed across both Gemma -it (mostly Epoch 1) and Qwen3.5-4B; gentle replay (`lr=5e-5`, 1:1 Alpaca) still learns MSN-Lite internally (86.7%–90.0%) but fails to prevent the external drop (-37 to -41 points below zero-shot) |

Scope note: we do not claim formal scratchpads should replace general LLMs everywhere. Creative writing, brainstorming, summarising and fuzzy open-ended chat are already well-served by pure neural models. Structured notations earn their keep selectively where auditability, deterministic escalation on uncertainty or deep belief recursion matter.

---

## Repository structure

```text
├── schema/
│   ├── validate_msn.py                # Deterministic MSN-Lite v1–v4 grammar & faithfulness checker
│   └── execute_msn.py                 # Deterministic arbitrary-depth symbolic belief-tree executor (100% on 1,290 gold traces)
├── data/
│   ├── build_dataset.py               # Paired SHA-256 prompt-identical Control vs. MSN v2/v3 + 210 internal eval
│   ├── build_v3_factorial.py          # 2×2 factorial datasets (v2+anchor & v3 flat-only)
│   ├── build_v4_dataset.py            # MSN-Lite v4 (TELL [deceptive], DISTRUST, SECRET_OBSERVE, multi-word) + 320 GRPO prompts
│   ├── build_replay_dataset.py        # Gentle replay ablation dataset builder (1:1 general instruction replay)
│   ├── build_external_eval.py         # 180-row public Hi-ToM + ExploreToM HF sample packager
│   ├── build_fresh_exploretom.py      # Official facebookresearch/ExploreToM DSL + neutral Qwen2.5-7B-Instruct infiller
│   ├── build_tomi_eval.py             # Script to reconstruct the 2,000-item SymbolicToM ToMi split locally (data gitignored)
│   ├── control_nl.jsonl               # 1,400-row English CoT control training set (SHA-256 prompt-matched to MSN v2/v3)
│   ├── exp_msn{,_v2_anchor,_v3_flat_only,_v3,_v4}.jsonl # Committed MSN-Lite v2/factorial/v3/v4 training datasets
│   ├── grpo_prompts_v4.jsonl          # 320-row GRPO RLVR prompt set
│   ├── eval.jsonl                     # Locked 210-row internal benchmark
│   ├── eval_external.jsonl            # Locked 180-row Hi-ToM + public ExploreToM sample
│   ├── eval_exploretom_fresh.jsonl    # Locked 120-row Fresh ExploreToM #1 (dev)
│   └── eval_exploretom_holdout2.jsonl # Locked 120-row untouched Blind Holdout #2
├── train_sft.py                       # 4-bit QLoRA/QDoRA trainer (Gemma 4 PLE bf16 fix + Qwen3.5 DeltaNet support)
├── train_grpo.py                      # Zero-LLM-judge GRPO RLVR trainer (+0.30 syntax, +0.20 faithful, +1.00 accuracy)
├── eval_adapters.py                   # Batched fail-closed greedy evaluator
├── eval_resample.py                   # Batched round-by-round Reject-and-Resample verifier
├── eval_symbolic_offload.py           # Zero-GPU reasoning-vs-grounding & event-consistency audit
├── eval_v5_neurosymbolic.py           # Zero-training v5 / v5.1 Neural -> Symbolic offload benchmark
├── eval_bootstrap_ci.py               # Paired bootstrap 95% CIs, McNemar tests and ToMi bias diagnostics
├── colab_runner.py                    # Headless Google Colab orchestrator via fastcolab
├── outputs/                           # All 40 non-ToMi generations*.jsonl, JSON eval reports & metrics (weights & ToMi gitignored)
└── paper/                             # LaTeX paper, BibTeX, Markdown mirror, vector figure scripts and compiled 15p PDF
```

Data hygiene note (ToMi): per Sclar et al. (2023) (`msclar/symbolictom`), ToMi benchmark inputs and model traces (`third_party/`, `data/eval_tomi*.jsonl`, `outputs/eval_tomi/`) are intentionally excluded from this public repository. Use `data/build_tomi_eval.py` locally after obtaining the official SymbolicToM release to reproduce Section 8.3.

---

## Quick verification and paper rebuild (CPU, no GPU required)

```bash
# 1. Validate committed MSN-Lite datasets against the strict formal grammar
python schema/validate_msn.py data/exp_msn_v3.jsonl
python schema/validate_msn.py data/exp_msn_v4.jsonl

# 2. Re-run the zero-GPU symbolic executor & event-consistency audit on saved generations
python eval_symbolic_offload.py

# 3. Recompute paired bootstrap 95% CIs and McNemar p-values from saved generations
python eval_bootstrap_ci.py

# 4. Rebuild vector figures from outputs/ and compile paper/main.pdf
python paper/build_paper.py
```
