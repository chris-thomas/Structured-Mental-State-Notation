# Structured Mental-State Notation for Small Language Models

Christopher D Thomas
Independent Researcher · cdt@christhomas.co.uk
Code and logs: [github.com/chris-thomas/Structured-Mental-State-Notation](https://github.com/chris-thomas/Structured-Mental-State-Notation) · Preprint · December 2026

---

## Abstract

When a small language model reasons in free-form English, nobody can check the reasoning mechanically. The model can state one belief halfway through and answer with another, and when it is confused it still writes fluent, confident prose. We revive John Barnden's ATT-Meta representation of mental states as MSN-Lite, a compact notation that a model writes as its scratchpad and that a Python script can check. We ask what that checkability buys, not whether it beats strong baselines.

We test two 4B-parameter models (Gemma 4 E4B and Qwen3.5-4B) on three development sets used for error diagnosis (210 internal problems, 180 public Hi-ToM/ExploreToM problems and 120 freshly generated ExploreToM stories) plus two strictly untouched external test suites (a 120-story blind ExploreToM holdout and 2,000 items from Fixed & Disambiguated ToMi and its $D_1$–$D_3$ story-structure sets), with paired bootstrap 95% confidence intervals throughout. We report three findings. First, the belief format governs deep reasoning. Writing nested beliefs as flat paths (`BEL[A > B > C]`) instead of nested brackets raises 5th-order accuracy from 31.4% to 85.7% (+54.3 points, 95% CI [+34.3, +74.3]). A 2×2 factorial ablation isolates flat paths alone as the driver (+51.4 points without the English anchor, +62.9 points with it, both $p<0.0001$; anchor alone gives -8.6 to +2.9 points, within noise). Second, verification gives a free error signal and reveals a large faithfulness gap. When the notation comes out broken, accuracy is 22–40 points lower across every tested checkpoint (all 95% CIs above zero), so a pure grammar check (with no solver error messages and no labels) can drive resampling without extra training. After reinforcement learning with code-computed rewards, the final answer agrees with the scratchpad's conclusion 94.4–98.3% of the time on external sets, yet that conclusion follows from the scratchpad's own logged events only 58.3–60.6% of the time. Answer-level faithfulness checks miss this 35–40 point gap. Third, moving the logic into Python isolates reading as the bottleneck. Prompting untrained Gemma -it with three MSN-Lite examples and an exact belief executor solves all 105 deep (3rd–5th-order) chains with zero fine-tuning (Qwen3.5-4B v5 reaches 78.6% on 4th/5th order). Between 84.6% and 100% of the remaining external errors stay wrong under exact execution, so they come from misreading the story.

Untrained instruct models remain best on raw accuracy (Qwen3.5-4B reaches 92.2% public external and 94.2–95.0% on fresh ExploreToM; Gemma -it reaches 95.0–95.8%). Narrow fine-tuning hurts English reasoning and MSN-Lite alike, and a gentle replay ablation (4× lower learning rate plus 1:1 general instruction replay) did not eliminate the drop. On the untouched 120-story blind holdout, bounded thinking and typed slots (v5.1) gave no gain over direct parsing on 335-word literary prose (56.7–58.3% vs. 55.0–60.0%), 32–38 points below plain neural reasoning (90.0–95.0%). Formal scratchpads fit best where auditability and escalation on uncertainty matter. The main remaining problem is turning literary prose into events.

---

## 1. Introduction

Consider a simple story:

> Anna, Ben and Cara are in the kitchen. Anna puts the key in the drawer. Cara leaves. Anna moves the key to the box while Ben watches.
>
> *Where does Ben think Cara thinks the key is?*

The answer is the drawer: Ben saw Cara leave before the key moved. This is a *2nd-order* Theory-of-Mind (ToM) question, a belief about a belief. Questions like this get much harder as the nesting deepens ("Where does Anna think Ben thinks Cara thinks Dan thinks Eve thinks…?"), and small language models struggle with them.

The usual tool for multi-step questions is Chain-of-Thought (CoT) [Wei et al., 2022]: the model writes out its reasoning before answering. In English, that reasoning has three problems. First, it cannot be checked mechanically, so nothing tells you whether the reasoning supports the answer. Second, perspectives blur at four or five levels of nesting, where "who believes what" gets tangled in prose. Third, confusion is invisible, because a lost model writes text that sounds just as confident as a correct one.

Symbolic AI worked on these problems decades ago. John Barnden's ATT-Meta system [Barnden et al., 1994; Barnden, 2001, 2008] gave each agent a separate "belief space" and handled metaphors for the mind ("she pushed the thought out of her head") inside sealed "pretence" spaces. We turn those ideas into MSN-Lite, a small notation that a 4B model can learn to write and that two scripts can check: `validate_msn.py` checks the grammar and whether the final answer matches the scratchpad's conclusion, while `execute_msn.py` recomputes every belief exactly from the scratchpad's list of events.

The architecture we use (a language model that produces a symbolic belief state for code to check or execute) builds on established work, especially SymbolicToM and the translate-then-solve methods (Section 3). Our contributions come from having the small model write that structure itself, as text:

1. Format governs deep reasoning (Section 6): flat belief paths beat nested brackets by 54 points at 5th order, with the same model and data.
2. A grammar check is a free error signal (Section 7.2): without labels or solver feedback, broken syntax predicts errors by 22–40 points across every checkpoint we tested, enough to drive resampling without training; adding a question-to-query depth check closes a blind spot where syntactically valid traces silently drop nesting levels.
3. Answer-level faithfulness hides a 35–40 point gap (Section 7.1): answers match their conclusions 94–98% of the time on external sets, but conclusions follow from the trace's own events only 58–61% of the time.
4. Symbolic offload isolates reading as the bottleneck (Section 8): with exact logic, untrained Gemma -it solves all 105 deep (3rd–5th-order) chains with zero training, and an untouched blind holdout confirms that misreading literary prose is the main remaining limit.
5. Fine-tuning damage is not specific to the notation (Section 7.3): matched English CoT controls lose as much external accuracy as MSN-Lite. A replay ablation at 4× lower learning rate does not prevent the drop, consistent with Sarangi and Salam [2026].

Deep 5th-order puzzles are rare in day-to-day software; the practical need is auditability and knowing when a small model is lost. Two settings make this concrete. One is multi-agent coordination and privacy boundaries, where an assistant tracking what User A or Agent B is allowed to know must not leak privileged facts across contexts and needs an inspectable record of who saw what. The other is high-stakes handoffs (clinical triage, compliance checks and negotiation), where a small local model should abstain or escalate to a human or larger model when its structured trace breaks rather than output fluent, confident prose, and should leave a log whose conclusion can be verified against the recorded evidence.

We release all code, non-ToMi generations and evaluation sets (keeping ToMi traces out of the public repository per Sclar et al. [2023]). The whole project, covering 16 trained models (including the replay and 2×2 factorial ablations) and more than 18,000 evaluations, cost about $19.03 of Colab GPU time.

---

## 2. A worked example

Here is what the model writes for the story above, in MSN-Lite (illustrative, in the v4 format):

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

Read from top to bottom, `ENV WORLD:` lists what actually happened, with explicit witness lines (`OBSERVE`, `NOT_OBSERVED`). `ENV BEL[Ben > Cara]:` opens a separate space for what Ben thinks Cara thinks, with the `>` path reading left to right. `QUERY:` and `DERIVE:` state the question and the scratchpad's conclusion, and the final line after `</thought>` gives the answer in plain English.

Because this is structured, three checks run automatically, with no human and no second LLM:

| Check | Question it answers | Tool |
|---|---|---|
| Syntax | Is the trace well-formed? | `validate_msn.py` |
| Faithfulness | Does the final answer match `DERIVE:`? | `validate_msn.py` |
| Event consistency | Does `DERIVE:` follow from `ENV WORLD:`? | `execute_msn.py` |

An English CoT trace offers none of these. The rest of the paper asks what each check is worth.

---

### 2.1 Terms used in this paper

| Term | Meaning |
|---|---|
| ToM order | How many beliefs are nested. "Where does Anna think the key is?" is 1st order. Add one "thinks" per extra level. |
| Base / -it | `gemma-4-E4B` is the pretrained model. `gemma-4-E4B-it` has also had Google's instruction tuning. |
| Zero-shot | Using a model as released, with no fine-tuning on our data. |
| SFT | Supervised fine-tuning: training on example inputs and the outputs we want. |
| LoRA / QLoRA / QDoRA | Fine-tuning only a small add-on to the model, here with the main weights compressed to 4 bits. QDoRA is a variant [Liu et al., 2024]. |
| GRPO (RLVR) | Reinforcement learning [Shao et al., 2024]: the model tries several answers, a script scores each one and training nudges the model toward higher-scoring answers. "RLVR" means the rewards are computed by code, not judged by another model. |
| English CoT (control) | A model fine-tuned on the same questions, but reasoning in English instead of MSN-Lite. |
| In-distribution / OOD | Test items like the training items, vs. out-of-distribution items that differ from them (deeper nesting, new story styles). |
| Fail-closed scoring | If the model never closes its `</thought>` block, the item scores zero. |
| Exact / head-noun accuracy | Exact needs the full answer ("khaki canvas satchel"). Head-noun accepts the main noun ("satchel"). |
| Faithfulness | The final answer matches the scratchpad's `DERIVE:` line. |
| Event consistency | Re-running the scratchpad's own events through the executor gives the same answer as `DERIVE:`. |
| Reject-and-Resample | If a trace fails the syntax check, sample up to 4 new ones and keep the first valid one. No answer labels are used. |
| Hi-ToM / ExploreToM | Public ToM benchmarks. Hi-ToM [Wu et al., 2023] has multi-agent stories with distractors, up to 4th order. ExploreToM [Sclar et al., 2025] has short structured stories and longer naturalistic prose versions. |

---

## 3. Related work

The closest prior system for symbolic belief tracking in ToM is SymbolicToM [Sclar et al., 2023], a plug-and-play, decoding-time method that improves off-the-shelf language models' ToM without extra supervision. It keeps a graph for each character's beliefs, and further graphs for what one character believes another believes, up to a user-chosen depth *m*. Memory grows exponentially with *m*, and the experiments use *m* = 2. The graphs are built sentence by sentence by a fixed pipeline: an NLI model detects contradictions, a language model rewrites each sentence as a resulting state, OpenIE extracts triples and who witnessed an event is inferred from graph connectivity (shared locations). To answer a question, SymbolicToM picks the relevant graph, rebuilds the story sentences it contains and has the language model answer from them. Evaluated on ToMi and on variants with altered story structure, it improved robustness over supervised baselines, and the authors found spurious patterns in existing ToM benchmarks that make out-of-distribution evaluation important. SimToM [Wilf et al., 2024] is a lighter two-stage prompting method: the model first filters the story down to what the queried character knows, then answers from that filtered story, with no training. Decompose-ToM [Sarangi et al., 2025] recursively simulates each character's perspective by splitting the problem into four simpler steps: identifying the subject, reframing the question, updating the world state and tracking who knows what.

MSN-Lite shares the core idea of SymbolicToM: an explicit, nested belief state kept separate for each character. It differs in four ways. First, the model writes the structure itself, as text, instead of a fixed NLI + LM + OpenIE extraction pipeline building it, which is what makes our syntax signal and event-consistency check possible. Second, observation and non-observation are written explicitly (`OBSERVE`/`NOT_OBSERVED`, `SECRET_OBSERVE`) rather than inferred from graph connectivity. Third, flat `BEL[A > B > C]` paths add one line per nesting level instead of a new graph per character tuple, letting us test chains up to depth 5. Fourth, in our hard-offload mode the answer is computed deterministically by `execute_msn.py`, not generated by a language model from filtered sentences. Our `OBSERVE`/`NOT_OBSERVED` record plays the role of SimToM's perspective filter, and the executor applies it deterministically.

Our hard-offload track follows an established translate-then-solve pattern. PAL [Gao et al., 2023] has the model write a program that a Python interpreter runs. Faithful CoT [Lyu et al., 2023] splits reasoning into translation into a symbolic chain (for example Python, Datalog or PDDL) and execution by a deterministic solver, so the answer follows from the chain by construction. Logic-LM [Pan et al., 2023] translates problems for a symbolic solver and adds a self-refinement step that uses the solver's error messages to revise the formalisation. LINC [Olausson et al., 2023] uses the model as a semantic parser into first-order logic for a theorem prover. For uncertainty in formal generation, Ganguly et al. [2025] fit probabilistic context-free grammars (PCFGs) to LLM-generated formal specifications to measure grammar-aware uncertainty where token entropy fails. Logic-LM's self-refinement is the closest precedent for our Reject-and-Resample decoding. Ours is narrower and simpler: we use only a binary grammar check, with no solver error messages, no PCFG model and no answer labels, and measure how strongly that check predicts accuracy (22–40 points, Section 7.2). We apply the translate-then-solve pattern to nested beliefs and use it to separate the two error sources: once the logic is exact, nearly all remaining errors come from misreading the story.

Two recent studies train small models for ToM. Lu et al. [2025] apply RL and SFT to models from 0.5B to 7B parameters. For 7B models, RL improved accuracy and produced more interpretable belief-tracking reasoning. Models of 3B or smaller showed "reasoning collapse", reaching high accuracy with much shorter, less meaningful responses. SFT often matched or beat RL on accuracy. Sarangi and Salam [2026] find that small models trained with RL with verifiable rewards improve in distribution but fail to transfer to unseen ToM tasks. Our 4B results agree with the second finding: narrow fine-tuning, whether SFT or GRPO and whether in English or MSN-Lite, raised internal accuracy but lowered accuracy on external and freshly generated stories, and lightweight replay did not prevent it.

Work on chain-of-thought faithfulness motivates our event-consistency audit. Turpin et al. [2023] show that biasing features in a prompt change a model's answers while its CoT explanation fails to mention them. Lanham et al. [2023] intervene on the CoT (for example by adding mistakes or paraphrasing) and find that how much models rely on their CoT varies widely by task, and that larger models often reason less faithfully. Yee et al. [2024] show that LLMs sometimes recover from scratchpad errors *unfaithfully*, reaching the right final answer despite invalid intermediate steps, so answer generation and scratchpad reasoning can decouple. Faithful CoT [Lyu et al., 2023] and SymbCoT [Xu et al., 2024] address this by translating premises into symbolic steps checked or executed by a verifier. Most faithfulness checks on LLM-computed traces, including our own `DERIVE:`-to-answer check, only test the final link. MSN-Lite lets us also execute the trace's own logged `ENV WORLD:` events to test whether `DERIVE:` follows from them. The 35–40 point gap between the two on external sets (94–98% answer-level faithfulness vs. 58–61% event consistency) is a direct measurement of trace-vs.-answer decoupling in a structured setting.

Finally, Barnden's ATT-Meta [Barnden et al., 1994; Barnden, 2001, 2008] combined simulative reasoning about nested beliefs with metaphor-based reasoning in sealed pretence spaces. We adapt both. None of the systems above use pretence spaces for figurative mental-state language.

---

## 4. The notation and how it evolved

### 4.1 MSN-Lite in five parts

We call it MSN-Lite (*Mental-State Notation, Lite*) because it cuts ATT-Meta down to the smallest set of parts a 4B model can write reliably while staying strict enough to check:

1. Separate belief spaces: `ENV WORLD:` holds reality, `ENV BEL[A]:` holds A's beliefs and `ENV BEL[A > B > C]:` holds what A thinks B thinks C thinks.
2. Certainty tags: every statement ends in `[certain]`, `[presumed]`, `[possible]`, `[negated]` or (from v4) `[deceptive]`.
3. Grouped events: `OBSERVE({A, B}, p)`, `NOT_OBSERVED({C}, p)`, `OVERRIDE` and `HEAR`, extended in v4 with `TELL(A, B, p) [deceptive]`, `DISTRUST(B, A)` and `SECRET_OBSERVE(B, p)`, and in v5.1 with separate `in_room` and `loc` slots.
4. Pretence spaces for metaphors: a figurative remark is reasoned about inside `PRETENCE(metaphor): ... MAP_OUT -> ENV BEL[A > B]:`, so its literal reading cannot leak into the conclusions.
5. Query and conclusion: `QUERY: ... IN ENV ...` followed by `DERIVE: value [tag]`.

### 4.2 Six versions, each fixing one diagnosed failure

We built MSN-Lite by reading the model's raw outputs after each version and fixing the most common failure.

| Version | What changed | Failure it fixed |
|---|---|---|
| v1 | One `OBSERVE` line per agent, 512-token limit | (starting point) |
| v2 | Grouped `OBSERVE({...})`, full agent names | Traces too long to finish; single-letter name aliases |
| v3 | Flat `BEL[A > B > C]` paths plus a one-line English anchor | Miscounted nested brackets |
| v4 | Deception, secret observation, verbatim multi-word containers, then GRPO | Missing event types on new stories; shortened container names |
| v5 | Frozen model only reads the story into events; `execute_msn.py` does the logic | Fine-tuning damage; deep-recursion errors |
| v5.1 | Bounded thinking budget, typed `in_room`/`loc` slots, distractor filtering | Subtle story cues missed; rooms overwriting containers |

Versions v1–v4 use soft verification, where the model is fine-tuned to do the belief reasoning inside a checked scratchpad. Versions v5–v5.1 use hard offload, which is also the cheapest version of the idea: prompting an untrained model with three MSN-Lite examples so the model only parses and Python reasons. In both regimes, the simplest neural baseline (untrained Qwen3.5-4B) wins on raw accuracy (92.2% public external, 94.2–95.0% fresh ExploreToM), which is why our question is what verification and offload buy rather than claiming to beat strong general baselines.

---

## 5. Setup

We evaluate Gemma 4 E4B in both Base and instruction-tuned (-it) form [Gemma Team, 2026] and Qwen3.5-4B [Qwen Team, 2026], a hybrid linear-attention model. All fine-tuning uses 4-bit QLoRA (plus one QDoRA comparison) on a single GPU (NVIDIA L4 or A100). Engineering details are in Appendix B.

Every paired fine-tuning experiment trains an English CoT control and an MSN-Lite model from the same starting weights, on the same 1,400 questions (1st–3rd order plus 12 metaphor families, 3 epochs, learning rate 2×10⁻⁴). We do this for Gemma Base, Gemma -it (saving epoch 1 and epoch 3 to see when damage occurs) and Qwen3.5-4B. v4 instead trains Gemma -it gently for 1 epoch (learning rate 10⁻⁴) on 1,400 expanded examples, then runs 40 GRPO steps on 320 separate questions. To test whether fine-tuning damage is purely a consequence of the aggressive recipe, we also run a replay ablation on Gemma -it, mixing the 1,400 MSN-Lite v3 rows 1:1 with 1,400 general instruction examples from `yahma/alpaca-cleaned` (2,800 rows total) at a 4× lower learning rate (5×10⁻⁵) for 2 epochs, saving both epochs.

Because our method iterates by reading raw outputs and fixing failures (v1 → v5.1), the first three benchmarks functioned as development and validation sets, not untouched test sets. Internal validation has 210 items with new names, objects and rooms: 70 in-distribution 2nd/3rd-order items, 35 unseen 4th-order, 35 unseen 5th-order and 70 metaphor items from 7 unseen metaphor families. Public external validation has 180 items: 60 Hi-ToM stories (orders 1–4) and 120 ExploreToM items (60 structured, 60 prose of 200–300 words) from the public Hugging Face release. That release was generated adversarially against Llama-3.1-70B-Instruct and is not the canonical test set, so we use it only as a shared stress test. Fresh ExploreToM #1 has 120 items generated with the official ExploreToM generator across 20 unseen settings: 60 structured stories and 60 rewritten as 335-word prose by Qwen2.5-7B-Instruct (0% overlap with public dumps). Because we inspected v5's prose errors here when designing v5.1, we treat it as validation for v5.1.

Two further benchmarks were kept strictly untouched. Blind Holdout #2 has 120 items generated afterward with a new seed (4099) across 20 disjoint settings, names, objects and containers (60 structured and 60 Qwen2.5-7B-Instruct prose). We never inspected it or changed prompts or code after generating it; it tests whether v5.1 and the grounding ceiling hold blindly. Our fourth external test set is ToMi (Fixed & Disambiguated plus $D_1$–$D_3$, 2,000 items), evaluated untouched under v5 and v5.1 using Sclar et al. [2023]'s exact Table 5 split (600 balanced items: 100 each of 1st-order TB/FB, 2nd-order TB/FB, Reality and Memory) and Table 2 story-structure sets ($D_1$ double-room: 400; $D_2$ three active characters: 600; $D_3$ four containers: 400). Per the SymbolicToM authors' request, ToMi inputs and traces are kept out of our public repository.

All evaluations use greedy decoding, up to 1,024 new tokens and fail-closed scoring. Where an English CoT or replay model omits `</thought>` despite writing the right final sentence, we also report a lenient score. Because bucket sizes are modest ($n=35$–180 on the internal and ExploreToM suites; up to $n=600$ on ToMi), we report paired bootstrap 95% confidence intervals (10,000 resamples, seed=42, `eval_bootstrap_ci.py`) and exact two-sided McNemar p-values, flagging differences whose 95% CI crosses zero as indistinguishable from sampling noise (Appendix A.6).

The GRPO reward is computed entirely by code:

$$R(y) = 0.30\,\mathbb{I}[\text{valid}] + 0.05\,\mathbb{I}[\text{closed}] + 0.20\,\mathbb{I}[\text{faithful}] + 1.00\,\mathbb{I}[\text{correct}] - 0.20\,\mathbb{I}[\text{trap}]$$

Here `trap` fires when the model's answer on a metaphor item falls into a literal-reading trap (e.g. treating a mental-state idiom as a physical object or action, penalised at $-0.20$ in place of the $+1.00$ correctness reward).

---

## 6. Format governs deep reasoning

Replacing nested brackets with flat arrow paths raised 5th-order accuracy from 31.4% to 85.7%, with the same model and the same data. Two problems showed up in the raw outputs.

First, trace length broke v1. Writing one `OBSERVE` line per agent, per event, made traces grow with agents × events, which is roughly quadratic in ToM order. On deep stories the model ran out of its 512 tokens before reaching the answer, so only 8.6% of out-of-distribution traces finished. Grouping agents into one line per event (v2) fixed this.

Second, bracket counting broke v2. v2 still wrote nested beliefs as `BEL(A, BEL(B, BEL(C, BEL(D, BEL(E)))))`. To get that right, the model must close as many brackets as it opened. Tokenizers split runs like `)))))` into chunks of varying size, and models are poor at counting them. Flat paths (`BEL[A > B > C > D > E]`, v3) remove the counting entirely: each `>` is a local step. On 5th-order item `ood_deep_order_059` (gold: `briefcase`), the same Gemma Base model drops the fifth agent (`Tara`) and miscounts brackets under v2, then solves the same story cleanly under v3:

| v2 (nested brackets, invalid syntax, wrong: `canister`) | v3 (flat path, valid syntax, correct: `briefcase`) |
|---|---|
| `ENV BEL(Ruben, BEL(Owen, BEL(Sam, BEL(Zane))):` | `ENV BEL[Ruben > Owen > Sam > Zane > Tara]:` |
| `  loc(token, canister) [certain]` | `  Ruben thinks Owen thinks Sam thinks Zane thinks Tara thinks the token is in the briefcase -> loc(token, briefcase) [certain]` |
| `QUERY: loc(token, ?) IN ENV BEL(Ruben, BEL(Owen, BEL(Sam, BEL(Zane)))).` | `QUERY: loc(token, ?) IN ENV BEL[Ruben > Owen > Sam > Zane > Tara]` |
| `  DERIVE: canister [certain]` | `  DERIVE: briefcase [certain]` |

| Version (Gemma Base unless noted) | OOD traces finished | OOD syntax valid | 4th-order acc. | 5th-order acc. |
|---|---:|---:|---:|---:|
| v1: one line per agent | 8.6% | 8.6% | 2.9%* | — |
| v2: grouped, nested brackets (no anchor) | 98.6% | 65.7% | 71.4% | 31.4% |
| v2 + anchor: nested brackets + English anchor | 100.0% | 100.0%† | 60.0% | 22.9% |
| v3 flat-only: flat paths, no English anchor | 98.6% | 91.4% | 91.4% | **82.9%** |
| v3 full: flat paths + English anchor | 100.0% | 98.6% | 97.1% | **85.7%** |
| v3 + QDoRA | 100.0% | 100.0% | 100.0% | 91.4% |
| -it + v4 + GRPO | 100.0% | 100.0% | 97.1% | 85.7% |

\*v1 accuracy is on 3rd/4th order, scored fail-closed. †v2 + anchor stayed syntactically valid by capping output at training depth 3 and silently omitting the 4th and 5th agents.

Because v3 originally introduced flat paths and the one-line English anchor together, we ran a 2×2 factorial ablation on the same 1,400 SHA-256-matched prompts (`v2`, `v2 + anchor`, `v3 flat-only`, `v3 full`). Flat paths alone drive almost all of the 5th-order gain: switching brackets to flat paths with no anchor raises 5th-order accuracy by +51.4 points (31.4% → 82.9%, 95% CI [+31.4, +68.6], McNemar $p<0.0001$), and with the anchor by +62.9 points (22.9% → 85.7%, CI [+40.0, +82.9], $p<0.0001$). By contrast, adding the English anchor alone fails to help nested brackets (31.4% → 22.9%, -8.6 points, CI [-22.9, +5.7], $p=0.453$, as the model caps itself at 3rd-order depth so syntax passes while dropping agents 4 and 5) and adds only +2.9 points on top of flat paths (82.9% → 85.7%, CI [-14.3, +20.0], $p=1.000$; overall 210: 88.6% → 91.9%, +3.3 points, CI [-1.0, +7.6], $p=0.210$). The flat format also transferred to Qwen3.5-4B unchanged: 100.0% valid syntax on all 210 internal items, and 99.5% accuracy. QDoRA's 2-item edge over QLoRA at 5th order (91.4% vs. 85.7%, +5.7 points, CI [-5.7, +17.1], $p=0.625$) and its metaphor drop (77.1% vs. 84.3%, CI [-15.7, +1.4], $p=0.227$) both cross zero and are indistinguishable from sampling noise, while QDoRA ran 3.1× slower to train and 4.8× slower to evaluate, so we kept QLoRA. Forty GRPO steps on top of gentle v4 fine-tuning raised 4th-order accuracy from 85.7% to 97.1% (+11.4 points, CI [+2.9, +22.9]) and overall strict internal accuracy from 90.0% to 93.8% (+3.8 points, CI [+0.5, +7.1], Borderline at McNemar $p=0.0574$ in Appendix A.6), our best strict score. Appendix C.1 shows the v1 length-failure traces.

---

## 7. Verification gives auditable answers and a free error signal

Answer-level faithfulness hides a 35–40 point gap: on external sets, answers match `DERIVE:` 94–98% of the time, yet `DERIVE:` follows from the scratchpad's own events only 58–61% of the time. Meanwhile, broken syntax alone (with no solver error messages or labels) predicts errors by 22–40 points across every tested checkpoint.

### 7.1 Answer faithfulness versus event consistency

On internal items, every MSN-Lite model's final answer matched its `DERIVE:` line 99.1–100.0% of the time. On external stories, v3 often shortened container names ("leather briefcase" → "briefcase"), which held faithfulness to 59.2%. v4's verbatim containers and the faithfulness term in the GRPO reward raised `DERIVE:`-to-answer faithfulness to 94.4% (96.4% with resampling) on the public set and 98.3% on fresh ExploreToM.

Answer-level faithfulness only tests the final link, from `DERIVE:` to the prose answer. It does not test whether `DERIVE:` follows from the `ENV WORLD:` events logged above it. Re-executing v4 GRPO's own event logs through `execute_msn.py` gives much lower event consistency:

| External set (Gemma -it v4 GRPO) | `DERIVE:` → answer faithfulness | `ENV WORLD:` → `DERIVE:` consistency | Consistency (parseable traces only) | Faithful yet inconsistent traces |
|---|---:|---:|---:|---:|
| Internal validation (n=210) | 99.5% | 95.7% | 95.7% | — |
| Public external (n=180) | **94.4%** (96.4% rs) | **60.6%** | 85.2% | 19 |
| Fresh ExploreToM #1 (n=120) | **98.3%** | **58.3%** | 76.1% | 20 |

On each external benchmark, the difference between overall event consistency (60.6% / 58.3%) and parseable-only consistency (85.2% / 76.1%) comes from traces that `execute_msn.py` could not parse at all. Separately, 19–20 parseable traces looked completely faithful at the answer boundary while their `DERIVE:` line contradicted their own recorded `NOT_OBSERVED` events, including cases where the model bypassed an erroneous event log to emit the right answer (matching Yee et al. [2024]'s finding of unfaithful recovery from scratchpad errors, and extending the CoT unfaithfulness findings of Turpin et al. [2023] and Lanham et al. [2023] to structured traces). An English CoT trace gives no mechanical way to detect this gap; MSN-Lite exposes it directly. Appendix C.4 shows concrete examples of both failure modes.

### 7.2 A free error signal

When English CoT goes wrong, it reads the same as when it goes right. When MSN-Lite goes wrong on unfamiliar stories, its grammar tends to break, and the validator catches it. Logic-LM [Pan et al., 2023] introduced solver-error-guided self-refinement for formal reasoning, and Ganguly et al. [2025] use PCFG-based grammar uncertainty to flag unreliable formalisations; here we test whether a pure binary syntax check, with no solver error messages and no answer labels, already predicts accuracy:

| Model and set | Accuracy, valid traces | Accuracy, broken traces | Gap (95% CI) |
|---|---:|---:|---:|
| Gemma Base v3, ExploreToM prose (head-noun) | 48.9% | 20.0% | +28.9 [+4.4, +53.3] |
| Gemma -it v3, public external | 49.6% | 27.3% | +22.3 [+7.4, +36.8] |
| Gemma -it v4 GRPO + Resample, public external | 48.2% | 7.7% | +40.5 [+28.0, +51.8] |
| Qwen3.5 v3, public external | 67.6% | 32.1% | +35.6 [+21.6, +49.5] |
| Qwen3.5 v3, fresh ExploreToM #1 | 68.1% | 37.9% | +30.2 [+9.8, +49.6] |

Every one of the five gaps has a 95% confidence interval strictly above zero. Reject-and-Resample uses that signal. On Hi-ToM, it raised Gemma -it v3 from 53.3% to 56.7%, ahead of the matching English CoT control at both epoch 1 (31.7%; +25.0 points, CI [+8.3, +41.7], $p=0.011$) and epoch 3 (25.0%; +31.7 points, CI [+15.0, +46.7], $p=0.0006$). On Qwen3.5, resampling produced a +6.1 point lift (52.2% → 58.3%, CI [+2.2, +10.6], $p=0.0074$), bringing MSN-Lite into a statistical tie with the matched English CoT control (57.8%; +0.6 points, CI [-7.2, +8.3], $p=1.00$) with no extra training.

Resampling fixes broken syntax but cannot add missing knowledge. Where v3 lacked event types that ExploreToM needs (Gemma Base v3 on ExploreToM prose), resampling brought syntax to 100% with no accuracy gain. On fresh ExploreToM, v4's syntax failures were mostly cosmetic (a missing tag), so resampling raised validity from 81.7% to 91.7% while accuracy fell slightly, from 56.7% to 54.2%. The grammar check also has a structural blind spot: because `validate_msn.py` inspects only the trace and not the input question, it cannot tell when a `QUERY:` is shallower than the question. We hit this twice: `v2 + anchor` reached 100.0% valid syntax with 22.9% 5th-order accuracy by capping queries at 3rd order and dropping agents 4 and 5 (Section 6), and on ToMi $D_1$ both Gemma -it v5 (242/400) and Qwen3.5 v5.1 (235/400) collapsed 2nd-order questions into valid 1st-order `BEL[A]` queries (Section 8.3). Running a post-hoc, template-aware question-to-query depth check on CPU (matching question belief depth rather than raw "thinks" count, and kept post-hoc so $D_1$ stays untouched) flags 68/70 OOD traces on `v2 + anchor` (35/35 on 5th order; depth-matched accuracy 100.0% vs. 39.7%) and separates depth-matched from depth-collapsed ToMi $D_1$ queries by +21.2 to +60.8 points across all four offload runs (Gemma v5: 56.3% vs. 35.1%; Gemma v5.1: 58.7% vs. 22.0%; Qwen v5: 90.5% vs. 29.7%; Qwen v5.1: 59.4% vs. 11.8%).

### 7.3 Fine-tuning damage, matched controls and a replay ablation

Untrained models are strong on ordinary stories. Zero-shot Gemma -it scores 95.0% on fresh ExploreToM #1 and 95.8% on Blind Holdout #2; Qwen3.5 scores 94.2% and 95.0%. These stories were generated for this paper, so neither model can have seen them in training.

Narrow fine-tuning damages that ability, and the matched controls show it damages English CoT just as much. This matches Sarangi and Salam [2026], who find that small LLMs trained with RLVR on ToM tasks improve in distribution but fail to transfer to unseen ToM benchmarks:

| Model | Public external (180) | Fresh ET #1 (120) | Blind Holdout #2 (120) |
|---|---:|---:|---:|
| Qwen3.5, zero-shot | 92.2% | 94.2% | 95.0% |
| Qwen3.5 + English CoT (3 epochs, lr 2×10⁻⁴) | 57.8% | 61.7% | — |
| Qwen3.5 + MSN-Lite v3 (3 epochs, lr 2×10⁻⁴) | 52.2% | 60.8% | — |
| Qwen3.5 + MSN-Lite v3 + Resample | 58.3% | — | — |
| Gemma -it, zero-shot | 63.3% | 95.0% | 95.8% |
| Gemma -it + English CoT (ep 1 / ep 3, lr 2×10⁻⁴) | 47.2% / 45.6% | 60.0% / 58.3% | — |
| Gemma -it + MSN-Lite v3 (3 ep, lr 2×10⁻⁴) | 42.8% | 66.7% | — |
| Gemma -it + v3 + 1:1 Alpaca replay (ep 1, lr 5×10⁻⁵) | 34.4% (40.0% len.) | 54.2% (56.7% len.) | 50.0% (53.3% len.) |
| Gemma -it + v3 + 1:1 Alpaca replay (ep 2, lr 5×10⁻⁵) | 35.6% (41.7% len.) | 47.5% (52.5% len.) | 55.0% (58.3% len.) |

For Gemma -it's English CoT control, almost all of the fresh ExploreToM drop happened in the first epoch (95.0% → 60.0%, -35.0 points, CI [-44.2, -25.8], $p<0.0001$). Overall differences between Gemma -it MSN-Lite v3 and the matched English CoT control cross zero on both public external (-2.8 points, CI [-11.1, +6.1]) and fresh ExploreToM #1 (+8.3 points, CI [-0.8, +17.5]).

A gentler recipe with replay did not stop forgetting, at least not in a lightweight form. Mixing 1,400 MSN-Lite v3 rows 1:1 with 1,400 general instruction rows (`yahma/alpaca-cleaned`) at a 4× lower learning rate (5×10⁻⁵) still taught MSN-Lite internally (86.7% at ep 1, 90.0% at ep 2, 99.5% faithful), yet failed to prevent the external drop: even under lenient scoring (counting answers where the model dropped `<thought>`), accuracy stayed at 40.0–41.7% publicly and 52.5–58.3% on Fresh #1 and Holdout #2 (still -37 to -41 points below zero-shot -it, CI [-50.8, -30.8], $p<0.0001$). Because external stories still triggered the MSN-Lite scratchpad on ~90% of prompts while 50% replay weakened its external syntax validity (41.7%/33.9% vs. 69.4% for narrow v3), simple replay did not recover zero-shot reading ability. Stronger continual-learning methods (such as ULMFiT's gradual unfreezing and discriminative layer-wise learning rates [Howard and Ruder, 2018], or KL regularisation) remain open (Section 9). Full results are in Appendix A.

---

## 8. Moving the logic into Python isolates reading as the bottleneck

With an exact executor, deep belief chains are solved without any training; what remains is almost entirely the model misreading the story. We extended the validator into `execute_msn.py`, which recomputes every belief from the `ENV WORLD:` events. It passes all 140 internal gold traces and all 1,150 v4 training traces. This lets us separate logic errors (wrong belief bookkeeping) from reading errors (wrong events extracted from the story).

### 8.1 Replaying saved traces (no GPU needed)

Running v4 GRPO's saved traces through the executor raised internal accuracy from 95.7% to 100.0%, fixing all 6 deep-order errors, and raised Hi-ToM from 35.0% to 41.7%. On ExploreToM it shows two separate things. First, the executor made overall results worse (38.3% → 35.6% external; 53.3% → 31.7% fresh prose), because the fine-tuned model often reached the right answer without following its own event list (the same effect as the low event consistency in Section 7.1). Second, among the model's wrong external answers, 84.6–100.0% stay wrong under exact execution, because the event list itself misread the story.

### 8.2 A frozen model as a pure reader (v5, v5.1 and Blind Holdout #2)

In v5 we try the cheapest version of MSN-Lite: zero fine-tuning, prompting an untrained model with three examples to emit `ENV WORLD:` and `QUERY:`, while Python does the rest. Untrained Gemma -it then solved all 105 unseen 3rd–5th-order chains, up from 57.1% on 5th order as a zero-shot neural model (Appendix C.2 shows a complete 5th-order v5 trace alongside the same frozen model's typical zero-shot English failure). Because nothing is trained, there is no fine-tuning damage.

On the 335-word Fresh ExploreToM #1 prose stories, however, both models fell to 55.0%. Inspecting those validation parses showed three mechanical causes. First, subtle cues were missed: secret observations were caught on 52/60 structured stories but only 41/60 prose stories for Gemma and 34/60 for Qwen. Second, rooms overwrote containers, with a room transition replacing a container's location on 6 of 22 errors for Gemma and 8 of 23 for Qwen. Third, long Hi-ToM distractors truncated the output before `QUERY:` at the 512-token cap (18/60 Gemma, 24/60 Qwen).

v5.1 targets all three with the weights still frozen: a two-phase thinking budget (640 thinking tokens, then 512 tokens reserved for the parse), separate `in_room` and `loc` slots and filtering out distractors unrelated to the question. Unbounded thinking was not an option, as it sent Qwen into loops past 1,536 tokens with no parse at all. On the validation sets, each mechanical issue responded: Gemma's Hi-ToM truncations fell from 18 to 7, collisions halved (6 → 3 and 8 → 4) and secret-observation recall rose to 46/60 (Gemma) and 54/60 (Qwen). On Public External, v5.1 produced a clear gain over v5 for both models (+13.9 points, CI [+6.7, +21.1], $p=0.0005$ on Gemma; +13.3 points, CI [+6.1, +20.6], $p=0.0005$ on Qwen), lifting frozen Gemma -it past zero-shot neural Gemma -it (72.8% vs. 63.3%, +9.4 points, CI [+0.6, +18.3]), including 60.0% vs. 20.0% on 4th-order Hi-ToM.

On Fresh #1 prose (where we diagnosed v5's errors), v5 → v5.1 rose from 55.0% to 61.7% (+6.7 points) on both models, a gap whose 95% CI already crossed zero ([-6.7, +20.0]). To test whether that prose gain was partly fitted to Fresh #1, we ran v5, v5.1 and zero-shot neural completely untouched on Blind Holdout #2 (120 new stories across 20 disjoint settings):

| System (frozen weights) | Internal (140) | Public ext. (180) | Fresh #1 prose (60) | Blind H2 struct (60) | Blind H2 prose (60) |
|---|---:|---:|---:|---:|---:|
| Gemma -it, zero-shot neural | 82.1% | 63.3% | **95.0%** | **96.7%** | **95.0%** |
| Gemma -it v5 (parse only) | **97.9%** | 58.9% | 55.0% | 81.7% | 55.0% |
| Gemma -it v5.1 (thinking + typed) | 93.6% | **72.8%** | 61.7% | 80.0% | 56.7% |
| Qwen3.5, zero-shot neural | 97.9% | **92.2%** | **88.3%** | **100.0%** | **90.0%** |
| Qwen3.5 v5 (parse only) | 84.3% | 55.0% | 55.0% | 73.3% | 60.0% |
| Qwen3.5 v5.1 (thinking + typed) | 81.4% | 68.3% | 61.7% | 80.0% | 58.3% |

On Blind Holdout #2, v5.1 gave no gain on untouched 335-word literary prose. Gemma -it moved from 55.0% to 56.7% (+1.7 points, CI [-10.0, +15.0], $p=1.00$) and Qwen3.5 moved from 60.0% to 58.3% (-1.7 points, CI [-11.7, +10.0], $p=1.00$). Pooled across all 120 fresh prose stories (Fresh #1 + Holdout #2), v5 vs. v5.1 is within noise for both models (+4.2 points, CI [-5.0, +13.3] on Gemma; +2.5 points, CI [-6.7, +11.7] on Qwen). Meanwhile, the grounding gap against plain neural reasoning held on the untouched blind set: -38.3 points (CI [-50.0, -26.7], $p<0.0001$) for Gemma and -31.7 points (CI [-46.7, -16.7], $p=0.0002$) for Qwen. On clean synthetic chains, thinking slightly hurt (97.9% v5 vs. 93.6% v5.1), and zero-shot Qwen3.5 remained the strongest system overall (92.2% external, 95.0% Holdout #2).

### 8.3 External comparison on ToMi (Fixed & Disambiguated and $D_1$–$D_3$)

To place 4B hard offload alongside prior symbolic and prompting ToM systems (focusing on comparing 4B symbolic offload against those frameworks rather than re-running zero-shot neural baselines on ToMi), we evaluated untouched v5 and v5.1 on all 2,000 items of Sclar et al. [2023]'s Fixed & Disambiguated ToMi test split (600 balanced items) and $D_1$–$D_3$ story-structure sets (1,400 items), keeping all ToMi traces out of our public repository per the authors' request. Because ToMi true-belief (TB) and false-belief (FB) questions can be inflated by a constant-location default, we also score two trivial baselines (Always original location and Always current location) on the same 2,000 items, and report both the 5-type average (belief + reality) and the full 6-type average (including Memory) side by side next to published results from SymbolicToM [Sclar et al., 2023] and SimToM [Wilf et al., 2024] (noting that those published runs use larger 7B–frontier backbones and, for SimToM, a 1,000-item ToMi sample):

| System | 1st TB | 1st FB | 2nd TB | 2nd FB | Real. | Mem. | 5-Avg | 6-Avg | $D_1$ (400) | $D_2$ (600) | $D_3$ (400) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Always original location* (trivial) | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 | 40.0 | 50.0 | 100.0 | 66.7 | 0.0 |
| *Always current location* (trivial) | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 60.0 | 50.0 | 0.0 | 0.0 | 25.0 |
| Gemma -it (4B) v5 (parse only) | 84.0 | 68.0 | 76.0 | 55.0 | 98.0 | 0.0* | 76.2 | 63.5 | 43.5 | 77.5 | 71.8 |
| Gemma -it (4B) v5.1 (think + typed) | **95.0** | 77.0 | 86.0 | 66.0 | **100.0** | 27.0* | **84.8** | **75.2** | 49.5 | 66.0 | **78.2** |
| Qwen3.5 (4B) v5 (parse only) | 87.0 | **88.0** | 32.0 | **84.0** | 99.0 | 2.0* | 78.0 | 65.3 | **79.2** | **94.7** | 67.0 |
| Qwen3.5 (4B) v5.1 (think + typed) | **95.0** | 33.0 | **89.0** | 38.0 | 95.0 | 17.0* | 70.0 | 61.2 | 30.2 | 68.8 | 59.2 |
| *LLaMA-7B + SymbolicToM* [Sclar et al., 2023]‡ | 82 | 95 | 66 | 72 | 87 | 100 | 80.4 | 83.7 | 99 | 92 | 88 |
| *LLaMA-13B + SymbolicToM* [Sclar et al., 2023]‡ | 82 | 86 | 70 | 62 | 87 | 100 | 77.4 | 81.2 | 78 | 84 | 84 |
| *GPT-4 + SymbolicToM* [Sclar et al., 2023]‡ | 98 | 94 | 98 | 89 | 94 | 100 | 94.6 | 95.5 | 100 | 100 | 100 |
| *Llama2-13b-chat + SimToM* [Wilf et al., 2024]† | 70.5 | 37.0 | 73.5 | 34.0 | — | — | — | — | — | — | — |
| *GPT-4 + SimToM* [Wilf et al., 2024]† | 92.5 | 95.0 | 71.0 | 80.5 | — | — | — | — | — | — | — |

\*Untouched MSN-Lite has no `initial_loc` query primitive (`ENV WORLD` returns current state), so moved-object `Memory` questions fail by grammar scope rather than grounding. ‡Not a 7B/13B-only system: in Sclar et al.'s main-text tables, graph construction for non-GPT-3 models uses GPT-3 Davinci for `RESULTINGSTATE` plus RoBERTa-large WANLI (NLI) and AllenNLP OpenIE, with LLaMA-7B/13B only answering from filtered sentences. †Not item-matched: SimToM Table 4 evaluates a separate 1,000-item balanced ToMi sample (`fo-nt / fo-t / so-nt / so-t`; `mem-real`: 90.5% / 100.0%; overall: 61.1% / 87.8%).

A frozen 4B parser is competitive with mid-size SymbolicToM on the core belief categories but falls behind on multi-room story structure ($D_1$: Gemma -it scores 43.5–49.5% vs. SymbolicToM's 78–100%) and on Memory (0–27% vs. 100%). Scoring the two trivial baselines also shows a caveat that raw FB scores hide. Because Fixed & Disambiguated ToMi mostly pairs TB and FB questions across distinct stories (556 unique stories across 600 items), we measure (a) TB/FB discrimination $J = \text{TB} + \text{FB} - 100$ (which equals 0.0 for both trivial defaults) and (b) same-story multi-container exact accuracy on $D_2$ (all 6 questions right per story, mixing original and intermediate containers) and $D_3$ (both 1st-order questions right per story, requiring different containers), where both trivial defaults score 0.0%.

Qwen3.5's swings, including its $D_1$ drop, are largely a flipped default bias. Under v5, Qwen3.5 tracks 1st-order beliefs cleanly (1st TB 87%, 1st FB 88%, $J=+75.0$), but on 2nd order it defaults heavily to the original container (`pred_orig` = 67% on 2nd TB and 84% on 2nd FB, $J=+16.0$). Its 84% 2nd FB and 79.2% $D_1$ scores are therefore largely inflated by original-location bias (note *Always original* scores 100% on $D_1$). Under v5.1, forced `</think>` truncation on ToMi's disambiguation lines (*"The box is in the attic"*) triggers duplicate `OBSERVE` lines and 1st-order query collapse (`BEL[A]` on 235/400 $D_1$ items vs. 74/400 under v5), flipping the bias straight to the current container across both Fixed & Disambiguated (`pred_curr` = 95%/67% on 1st TB/FB, $J=+28.0$; 89%/62% on 2nd TB/FB, $J=+27.0$) and $D_1$ (`pred_orig` drops 79.2% → 30.2% while `pred_curr` rises 20.2% → 63.5%). Qwen's $D_1$ collapse thus reflects the same default flip rather than an independent failure mode. Yet Qwen3.5 v5 does show genuine 3-agent discrimination on $D_2$: it solves all 6 mixed-container questions on 76/100 stories (vs. 0% for either default and 46/100 for Gemma v5).

Gemma -it v5.1 is the most balanced tracker on core beliefs, but lags on $D_1$. It achieves $J=+72.0$ on 1st order (95% TB / 77% FB) and $J=+52.0$ on 2nd order (86% TB / 66% FB), up +8.6 points on the 5 belief+reality types over v5 (76.2% → 84.8%, CI [+4.0, +13.2], $p=0.0002$), and solves 99/100 matched different-container 1st-order pairs on $D_3$ (v5: 95/100; Qwen v5: 76/100; Qwen v5.1: 57/100; both defaults: 0/100). On $D_1$, however, Gemma -it reaches only 43.5% (v5, where 242/400 queries collapsed to 1st order) and 49.5% (v5.1, 99/400 1st-order queries), well behind SymbolicToM's 78–100%.

Including `Memory` flips the 6-type comparison. Excluding `Memory` (a grammar-scope limit because `ENV WORLD` queries current state), Gemma -it v5.1 (84.8%) edges out LLaMA-7B + SymbolicToM (80.4%) and LLaMA-13B + SymbolicToM (77.4%). Including `Memory` (where SymbolicToM scores 100%), the 6-type average reverses: 75.2% for Gemma -it v5.1 vs. 83.7% for LLaMA-7B + SymbolicToM and 81.2% for LLaMA-13B + SymbolicToM, while frontier GPT-4 + SymbolicToM (95.5% / 100% on $D_1$–$D_3$) stays well ahead of all 4B runs.

### 8.4 What the remaining errors look like

Across both fresh prose suites, frozen offload hits a ~55–60% literary reading ceiling, driven by two distinct parse errors. The dominant failure is pragmatic misreading: a character addressed in whispered dialogue (*"Margot," she whispered*) is logged as entering the room, and the executor then correctly propagates a belief Margot never had. Lexical shortening and schema slips are far rarer: on `exploretom_fresh_prose_14`, "khaki canvas satchel" is shortened to "satchel" (failing exact match even when the head noun is unique in the story, alongside nesting `enters()` inside `SECRET_OBSERVE`). Checking unique-head-noun accuracy across all 120 fresh prose stories confirms this is not an exact-match artefact: pure unique-head-noun modifier drops account for at most 1/60 items on Fresh #1 (Gemma v5.1: 61.7% exact vs. 63.3% unique-head-noun) and 0/60 on Blind Holdout #2 across all four offload runs, so the -32 to -38 point gap below zero-shot neural is unchanged.

Appendix C.5 shows both traces. The executor makes the belief logic exact and checkable, but the event list that feeds it still comes from an unverified neural reader.

---

## 9. Discussion, limitations and next steps

We do not claim formal scratchpads should replace ordinary neural reasoning. Most everyday tasks (writing, brainstorming, summarising and open-ended chat) do not need formal state tracking, and an untrained general model like Qwen3.5-4B already beats every pipeline we built on raw accuracy. Our fresh ExploreToM and Blind Holdout #2 results show the cost of forcing structure onto shallow prose: 95.0–95.8% zero-shot, against SFT damage and a 55–60% offload ceiling. Formal notation pays off where auditability and calibrated escalation matter more than raw fluency, such as multi-agent workflows enforcing who is allowed to know what (information-flow and privacy boundaries), or local clinical and compliance triage models that must abstain and escalate when a structured trace breaks rather than emit confident prose.

For forgetting mitigation and curriculum balance, our 1:1 Alpaca-cleaned replay ablation at 4× lower learning rate (5×10⁻⁵) showed that naive replay is not enough to prevent external SFT damage. Still, we did not test full ULMFiT-style gradual unfreezing, discriminative layer-wise learning rates [Howard and Ruder, 2018], KL-regularised SFT or wider narrative-QA replay; whether heavier continual-learning recipes can preserve zero-shot reading while teaching MSN-Lite remains open. Separately, gentle 1-epoch v4 training saw 9× fewer multi-agent belief updates than 3-epoch v3 (350 × 1 vs. 1,050 × 3), causing it to copy Hi-ToM distractors (`dislikes(Noah, green_pepper)`) into `ENV WORLD:` (36.7% vs. v3's 56.7%).

Several scale, validation and ablation limits remain. Our buckets on the internal and ExploreToM suites are small (35–60 items each), and our first three suites served as validation sets for iterative design; Blind Holdout #2 confirmed that v5.1's +6.7 point prose jump on Fresh #1 did not generalise blindly, whereas the grounding ceiling and the public-external/Hi-ToM gains did, and our 2,000-item ToMi evaluation confirmed 4B v5/v5.1 transfer alongside an explicit `Memory` grammar-scope limit. We do not ablate the `PRETENCE ... MAP_OUT` block on metaphors, so our metaphor scores do not isolate how much comes from pretence spaces versus standard SFT. We also do not re-implement SymbolicToM's NLI + OpenIE pipeline on the same 4B backbones, leaving a same-backbone head-to-head comparison with decoding-time graph trackers to future work. On Qwen, we trained v3 only; v4 and GRPO on Qwen, as well as measuring how the accuracy cost of verifiability changes with model size, remain open.

For the next step (v6), the results point to routing each question to the right mode: neural reasoning for shallow literary prose, v5 offload for clean deep chains and v5.1 for multi-room or distractor-heavy stories. Instead of teaching belief logic inside model weights, v6 adds a deterministic question-to-query depth check (closing the shallow-query blind spot in Section 7.2) alongside an event-level grounding verifier: a stateless check, in plain English, of each parsed event, with deterministic Python repair before execution. It targets the parts of the pipeline that remain unverified.

Every non-ToMi number comes from saved generations in the repository, and the ToMi dataset-builder and evaluation scripts (`data/build_tomi_eval.py`, `eval_v5_neurosymbolic.py`) are included so readers with the SymbolicToM archive can reproduce the ToMi runs locally while keeping ToMi traces out of the public repo per Sclar et al. [2023]. Both the error decomposition (`eval_symbolic_offload.py`) and paired bootstrap 95% confidence intervals (`eval_bootstrap_ci.py`) run on CPU in seconds. Figures and the PDF rebuild from live outputs with `paper/build_paper.py`.

---

## References

- John A. Barnden, Stephen Helmreich, Eric Iverson, and Gees C. Stein. An integrated implementation of simulative, uncertain and metaphorical reasoning about mental states. In *Principles of Knowledge Representation and Reasoning: Proceedings of KR '94*, pages 27–38. Morgan Kaufmann, 1994.
- John A. Barnden. Uncertainty and conflict handling in the ATT-Meta context-based system for metaphorical reasoning. *Lecture Notes in Computer Science (CONTEXT 2001)*, 2116:15–29, 2001.
- John A. Barnden. Metaphor and artificial intelligence: Why they matter to each other. *The Cambridge Handbook of Metaphor and Thought*, pages 311–338, 2008.
- Debargha Ganguly, Vikash Singh, Sreehari Sankar, Biyao Zhang, Xuecen Zhang, Srinivasan Iyengar, Xiaotian Han, Amit Sharma, Shivkumar Kalyanaraman, and Vipin Chaudhary. Grammars of formal uncertainty: When to trust LLMs in automated reasoning tasks. In *NeurIPS*, 2025. arXiv:2505.20047.
- Luyu Gao, Aman Madaan, Shuyan Zhou, Uri Alon, Pengfei Liu, Yiming Yang, Jamie Callan, and Graham Neubig. PAL: Program-aided language models. In *ICML*, PMLR 202, pages 10764–10799, 2023.
- Gemma Team, Google DeepMind. Gemma 4 open models (gemma-4-E4B and gemma-4-E4B-it). https://huggingface.co/google/gemma-4-E4B, 2026.
- Jeremy Howard and Sebastian Ruder. Universal language model fine-tuning for text classification. In *ACL*, pages 328–339, 2018.
- Tamera Lanham, Anna Chen, Ansh Radhakrishnan, Benoit Steiner, Carson Denison, Danny Hernandez, Dustin Li, Esin Durmus, Evan Hubinger, Jackson Kernion, Kamilė Lukošiūtė, Karina Nguyen, Newton Cheng, Nicholas Joseph, Nicholas Schiefer, Oliver Rausch, Robin Larson, Sam McCandlish, Sandipan Kundu, Saurav Kadavath, Shannon Yang, Thomas Henighan, Timothy Maxwell, Timothy Telleen-Lawton, Tristan Hume, Zac Hatfield-Dodds, Jared Kaplan, Jan Brauner, Samuel R. Bowman, and Ethan Perez. Measuring faithfulness in chain-of-thought reasoning. arXiv:2307.13702, 2023.
- Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, Pavlo Molchanov, Yu-Chiang Frank Wang, Kwang-Ting Cheng, and Min-Hung Chen. DoRA: Weight-decomposed low-rank adaptation. In *ICML*, 2024.
- Yi-Long Lu, Chunhui Zhang, Jiajun Song, Lifeng Fan, and Wei Wang. Do Theory of Mind benchmarks need explicit human-like reasoning in language models? arXiv:2504.01698, 2025.
- Qing Lyu, Shreya Havaldar, Adam Stein, Li Zhang, Delip Rao, Eric Wong, Marianna Apidianaki, and Chris Callison-Burch. Faithful chain-of-thought reasoning. In *IJCNLP-AACL*, pages 305–329, 2023.
- Theo X. Olausson, Alex Gu, Benjamin Lipkin, Cedegao E. Zhang, Armando Solar-Lezama, Joshua B. Tenenbaum, and Roger P. Levy. LINC: A neurosymbolic approach for logical reasoning by combining language models with first-order logic provers. In *EMNLP*, pages 5153–5176, 2023.
- Liangming Pan, Alon Albalak, Xinyi Wang, and William Yang Wang. Logic-LM: Empowering large language models with symbolic solvers for faithful logical reasoning. In *Findings of EMNLP*, pages 3806–3824, 2023.
- Qwen Team, Alibaba Cloud. Qwen3.5 open models (Qwen/Qwen3.5-4B). https://huggingface.co/Qwen/Qwen3.5-4B, 2026.
- Sneheel Sarangi, Maha Elgarf, and Hanan Salam. Decompose-ToM: Enhancing Theory of Mind reasoning in large language models through simulation and task decomposition. In *COLING*, pages 10228–10241, 2025.
- Sneheel Sarangi and Hanan Salam. Can small LLMs learn a robust Theory of Mind via RLVR? Investigating generalization through the false-belief task. In *Findings of ACL*, pages 41433–41448, 2026.
- Melanie Sclar, Sachin Kumar, Peter West, Alane Suhr, Yejin Choi, and Yulia Tsvetkov. Minding language models' (lack of) Theory of Mind: A plug-and-play multi-character belief tracker. In *ACL*, pages 13960–13980, 2023.
- Melanie Sclar, Jane Yu, Maryam Fazel-Zarandi, Yulia Tsvetkov, Yonatan Bisk, Yejin Choi, and Asli Celikyilmaz. ExploreToM: Program-guided adversarial data generation for theory of mind reasoning. In *ICLR*, 2025. https://github.com/facebookresearch/ExploreToM
- Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.
- Miles Turpin, Julian Michael, Ethan Perez, and Samuel R. Bowman. Language models don't always say what they think: Unfaithful explanations in chain-of-thought prompting. In *NeurIPS*, volume 36, pages 74952–74965, 2023.
- Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc V. Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. In *NeurIPS*, volume 35, pages 24824–24837, 2022.
- Alex Wilf, Sihyun Lee, Paul Pu Liang, and Louis-Philippe Morency. Think twice: Perspective-taking improves large language models' Theory-of-Mind capabilities. In *ACL*, pages 8292–8308, 2024.
- Yufan Wu, Yinghui He, Yujie Jia, Rada Mihalcea, Yulong Chen, and Naihao Deng. Hi-ToM: A benchmark for evaluating higher-order theory of mind reasoning in large language models. In *Findings of EMNLP*, pages 10691–10706, 2023.
- Jundong Xu, Hao Fei, Liangming Pan, Qian Liu, Mong-Li Lee, and Wynne Hsu. Faithful logical reasoning via symbolic chain-of-thought. In *ACL*, pages 13326–13365, 2024.

---

## Appendix A Full results

All fine-tuned rows are scored fail-closed unless marked. "hd" = head-noun accuracy; "rs" = with Reject-and-Resample.

### A.1 Internal held-out benchmark (Gemma 4 E4B, n=210)

| Model | Ep. | ID 2/3 (70) | OOD 4th (35) | OOD 5th (35) | Metaphors (70) | Overall (210) | Valid MSN | Faithfulness | L4 time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base, zero-shot | 0 | 5.7 | 0.0 | 0.0 | 5.7 | 3.8 | — | — | — |
| -it, zero-shot | 0 | 98.6 | 74.3 | 57.1 | 97.1 | 87.1 | — | — | — |
| Base + English CoT | 3 | 100.0 | 100.0 | 88.6 | 81.4 | 91.9 | — | — | 41.8 |
| Base + v2 (nested brackets) | 3 | 100.0 | 71.4 | 31.4 | 84.3 | 78.6 | 87.1 | 100.0 | 41.3 |
| Base + v2 + anchor (nested + anchor) | 3 | 100.0 | 60.0 | 22.9 | 67.1 | 69.5 | 100.0 | 99.5 | —* |
| Base + v3 flat-only (flat, no anchor) | 3 | 98.6 | 91.4 | 82.9 | 80.0 | 88.6 | 96.2 | 100.0 | —* |
| Base + v3 (QLoRA) | 3 | 100.0 | 97.1 | 85.7 | 84.3 | 91.9 | 98.1 | 99.5 | 41.1 |
| Base + v3 (QDoRA) | 3 | 100.0 | 100.0 | 91.4 | 77.1 | 91.0 | 96.2 | 100.0 | 126.8 |
| -it + English CoT, strict (ep 1 / ep 3)ᵃ | 1 / 3 | 100.0 | 100.0 | 5.7 / 0.0 | 94.3 / 95.7 | 82.4 / 81.9 | — | — | 39.3 |
| -it + English CoT, lenient (ep 1 / ep 3)ᵃ | 1 / 3 | 100.0 | 100.0 | 100.0 / 97.1 | 94.3 / 95.7 | 98.1 / 98.1 | — | — | 39.3 |
| -it + v3 (QLoRA) | 3 | 100.0 | 77.1 | 82.9 | 97.1 | 92.4 | 99.5 | 99.5 | 39.9 |
| -it + v4 (gentle SFT) | 1 | 100.0 | 85.7 | 80.0 | 87.1 | 90.0 | 95.2 | 99.1 | 15.4 |
| -it + v4 + GRPO (40 steps) | 1 + RL | 100.0 | 97.1 | 85.7 | 90.0 | **93.8** | 92.4ᵇ | 99.5 | +103.5 |

ᵃ The -it English CoT model omitted `</thought>` on 33/35 (epoch 1) and 35/35 (epoch 3) 5th-order traces despite writing the correct final sentence.
ᵇ 100.0% valid on all 140 belief chains; 77.1% on unseen metaphor templates.
\* Trained on A100 using the identical 3-epoch, lr=$2{\times}10^{-4}$ QLoRA recipe.

### A.2 Public external stress test (Gemma 4 E4B, n=180)

| Model | Hi-ToM 1–4 (60) | ExploreToM structured, exact / hd (60) | ExploreToM prose, exact / hd (60) | Overall exact (180) | Valid MSN | Faithful |
|---|---:|---:|---:|---:|---:|---:|
| Base, zero-shot | 6.7 | 5.0 / 21.7 | 10.0 / 26.7 | 7.2 | — | — |
| -it, zero-shot | 26.7 | 96.7 / 98.3 | 66.7 / 90.0 | 63.3 | — | — |
| Base + English CoT (3 ep) | 51.7 | 36.7 / 48.3 | 26.7 / 45.0 | 38.3 | — | — |
| Base + v3 | 40.0 | 25.0 / 41.7 | 13.3 / 41.7 | 26.1 | 76.1 | 66.9 |
| Base + v3 + Resample (1.53× samples) | 45.0 | 25.0 / 43.3 | 13.3 / 41.7 | 27.8 | 95.6 | 68.5 |
| -it + English CoT (ep 1)ᶜ | 31.7 | 55.0 / 65.0 | 55.0 / 66.7 | 47.2 | — | — |
| -it + English CoT (ep 3)ᶜ | 25.0 | 55.0 / 65.0 | 56.7 / 70.0 | 45.6 | — | — |
| -it + v3 (3 ep) | 53.3 | 46.7 / 55.0 | 28.3 / 45.0 | 42.8 | 69.4 | 59.2 |
| -it + v3 + Resample (1.96×) | 56.7 | 45.0 / 55.0 | 28.3 / 45.0 | 43.3 | 83.9 | 58.8 |
| -it + v4 (gentle SFT) | 33.3 | 43.3 / 51.7 | 31.7 / 43.3 | 36.1 | 68.9 | 90.8 |
| -it + v4 + GRPO | 35.0 | 48.3 / 56.7 | 31.7 / 43.3 | 38.3 | 68.3 | 94.4 |
| -it + v4 + GRPO + Resample (2.10×) | 36.7 | 46.7 / 53.3 | 35.0 / 51.7 | 39.4 | 78.3 | **96.4** |

ᶜ Strict scoring. The English CoT model closed 98.9% of `</thought>` tags at epoch 3 (strict = lenient = 45.6%) and 92.8% at epoch 1 (lenient 51.7%).

### A.3 Fresh ExploreToM (n=120, generated for this paper)

| Model | Structured (60) | Prose, 335 words (60) | Overall (120) | 1st / 2nd order | Valid MSN | Faithful (standard / space-normalised) | Secret observations |
|---|---:|---:|---:|---:|---:|---:|---:|
| -it, zero-shot | **95.0** | **95.0** | **95.0** | 96.7 / 93.3 | — | — | — |
| Base + English CoT (3 ep) | 55.0 | 46.7 | 50.8 | 58.3 / 43.3 | — | — | — |
| -it + English CoT (ep 1) | 65.0 | 55.0 (58.3 hd) | 60.0 | 63.3 / 56.7 | — | — | — |
| -it + English CoT (ep 3) | 65.0 | 51.7 (60.0 hd) | 58.3 | 55.0 / 61.7 | — | — | — |
| -it + v3 (3 ep) | 75.0 | 58.3 (65.0 hd) | 66.7 | 68.3 / 65.0 | 71.7 | 11.5ᵈ / 85.8 | 0 |
| -it + v4 (gentle SFT) | 58.3 | 56.7 | 57.5 | 63.3 / 51.7 | 88.3 | 95.7 / 91.4 | 11 |
| -it + v4 + GRPO | 60.0 | 53.3 (55.0 hd) | 56.7 | 63.3 / 50.0 | 81.7 | 98.3 / 92.3 | 9 |
| -it + v4 + GRPO + Resample (1.52×) | 58.3 | 50.0 (53.3 hd) | 54.2 | — | 91.7 | 97.4 / — | 9 |

ᵈ Standard faithfulness checks token-level overlap (`score_faithfulness`, where v3's `striped_hatbox` fails as one token against `striped hatbox`); space-normalised replaces `_` with spaces and checks the full multi-word `DERIVE:` phrase as a verbatim substring (stricter on v4, catching partial modifier drops on 5–7 items: 106/116 vs. 111/116 for v4 SFT; 108/117 vs. 115/117 for v4 GRPO).

### A.4 Like-for-like comparisons across both families (all 510 prompts)

| Model | Internal (210) | Hi-ToM (60) | ET structured (60) | ET prose (60) | External (180) | Fresh ET (120) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5, zero-shot | 98.1 | 91.7 | 100.0 | 85.0 | 92.2 | 94.2 |
| Qwen3.5 + English CoT (3 ep) | 100.0 | 56.7 | 60.0 (68.3 hd) | 56.7 (63.3 hd) | 57.8 | 61.7 |
| Qwen3.5 + v3 | 99.5ᵉ | 50.0 | 51.7 (63.3 hd) | 55.0 (66.7 hd) | 52.2 | 60.8 |
| Qwen3.5 + v3 + Resample (2.41×) | — | 50.0 | 63.3 (71.7 hd) | 61.7 (71.7 hd) | 58.3 | — |
| Gemma -it, zero-shot | 87.1 | 26.7 | 96.7 | 66.7 | 63.3 | 95.0 |
| Gemma -it + English CoT (ep 1) | 98.1ᶠ | 31.7 | 55.0 | 55.0 | 47.2 | 60.0 |
| Gemma -it + English CoT (ep 3) | 98.1ᶠ | 25.0 | 55.0 | 56.7 | 45.6 | 58.3 |
| Gemma -it + v3 | 92.4 | 53.3 (56.7 rs) | 46.7 | 28.3 | 42.8 (43.3 rs) | 66.7 |

ᵉ 100.0% valid syntax (210/210); 100% 4th order, 97.1% 5th order, 100% metaphors.
ᶠ Lenient; strict is 82.4% / 81.9%.

### A.5 Symbolic offload (frozen weights, 440 non-metaphor ToM prompts)

| System | Internal (140) | OOD 4th/5th (70) | Hi-ToM (60) | Public ET prose (60) | External (180) | Fresh structured (60) | Fresh prose (60) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma -it, zero-shot neural | 82.1 | 65.7 | 26.7 (20.0 4th) | 66.7 | 63.3 | 95.0 | 95.0 |
| Gemma -it v4 GRPO (neural) | 95.7 | 91.4 | 35.0 | 31.7 | 38.3 | 60.0 | 53.3 |
| Gemma -it v4 GRPO + executor | 100.0 | 100.0 | 41.7 | 30.0 | 35.6 | 50.0 | 31.7 |
| Gemma -it v5 (no thinking) | 97.9 | 100.0ᵍ | 38.3 | 66.7 | 58.9 | 81.7 | 55.0 |
| Gemma -it v5.1 (thinking + typed) | 93.6 | 94.3 | 51.7 (60.0 4th) | 85.0 | 72.8 | 78.3 | 61.7 |
| Qwen3.5, zero-shot neural | 97.9 | 95.7 | 91.7 | 85.0 | 92.2 | 100.0 | 88.3 |
| Qwen3.5 v5 (no thinking) | 84.3 | 78.6 | 28.3 | 63.3 | 55.0 | 73.3 | 55.0 |
| Qwen3.5 v5.1 (thinking + typed) | 81.4 | 77.1 | 33.3 (40.0 4th) | 83.3 | 68.3 | 71.7 | 61.7 |

ᵍ 105/105 across 3rd–5th order.

### A.6 Paired bootstrap 95% CIs (2×2 factorial, external, Holdout #2, replay and ToMi)

| Comparison (10,000 paired bootstrap resamples, seed=42) | A → B | Diff [95% CI] | McNemar p | Status |
|---|---:|---:|---:|---|
| v2 → v3 (Gemma Base, OOD 5th, n=35) | 31.4% → 85.7% | +54.3 [+34.3, +74.3] | 0.0001 | Clear |
| v2 → v3 flat-only (Gemma Base, OOD 5th, n=35) | 31.4% → 82.9% | +51.4 [+31.4, +68.6] | <0.0001 | Clear |
| v2+anchor → v3 full (Gemma Base, OOD 5th, n=35) | 22.9% → 85.7% | +62.9 [+40.0, +82.9] | <0.0001 | Clear |
| v3 flat-only → v3 full (Gemma Base, OOD 5th, n=35) | 82.9% → 85.7% | +2.9 [-14.3, +20.0] | 1.0000 | Crosses 0 |
| v2 → v2+anchor (Gemma Base, OOD 5th, n=35) | 31.4% → 22.9% | -8.6 [-22.9, +5.7] | 0.4531 | Crosses 0 |
| v3 QLoRA → QDoRA (Gemma Base, OOD 5th, n=35) | 85.7% → 91.4% | +5.7 [-5.7, +17.1] | 0.6250 | Crosses 0 |
| v4 SFT → v4 GRPO (Gemma -it, Internal all, n=210) | 90.0% → 93.8% | +3.8 [+0.5, +7.1] | 0.0574 | Borderline |
| Gemma -it CoT ep 3 → -it v3+Resample (Hi-ToM, n=60) | 25.0% → 56.7% | +31.7 [+15.0, +46.7] | 0.0006 | Clear |
| Qwen3.5 v3 greedy → v3+Resample (Public ext, n=180) | 52.2% → 58.3% | +6.1 [+2.2, +10.6] | 0.0074 | Clear |
| Qwen3.5 English CoT → v3+Resample (Public ext, n=180) | 57.8% → 58.3% | +0.6 [-7.2, +8.3] | 1.0000 | Crosses 0 |
| Gemma -it ZS → -it CoT ep 1 (Fresh #1, n=120) | 95.0% → 60.0% | -35.0 [-44.2, -25.8] | <0.0001 | Clear |
| Gemma -it ZS → Replay ep 2 (Blind H2, n=120) | 95.8% → 55.0% | -40.8 [-50.8, -30.8] | <0.0001 | Clear |
| Gemma -it v5 → v5.1 (Public ext, n=180) | 58.9% → 72.8% | +13.9 [+6.7, +21.1] | 0.0005 | Clear |
| Qwen3.5 v5 → v5.1 (Public ext, n=180) | 55.0% → 68.3% | +13.3 [+6.1, +20.6] | 0.0005 | Clear |
| Gemma -it v5 → v5.1 (Blind H2 prose, n=60) | 55.0% → 56.7% | +1.7 [-10.0, +15.0] | 1.0000 | Crosses 0 |
| Qwen3.5 v5 → v5.1 (Blind H2 prose, n=60) | 60.0% → 58.3% | -1.7 [-11.7, +10.0] | 1.0000 | Crosses 0 |
| Pooled Gemma v5 → v5.1 (All fresh prose, n=120) | 55.0% → 59.2% | +4.2 [-5.0, +13.3] | 0.4731 | Crosses 0 |
| Pooled Qwen v5 → v5.1 (All fresh prose, n=120) | 57.5% → 60.0% | +2.5 [-6.7, +11.7] | 0.7201 | Crosses 0 |
| Gemma -it ZS → v5.1 (Blind H2 prose, n=60) | 95.0% → 56.7% | -38.3 [-50.0, -26.7] | <0.0001 | Clear |
| Qwen3.5 ZS → v5.1 (Blind H2 prose, n=60) | 90.0% → 58.3% | -31.7 [-46.7, -16.7] | 0.0002 | Clear |
| Gemma -it v5 → v5.1 (ToMi FD 5-type, n=500) | 76.2% → 84.8% | +8.6 [+4.0, +13.2] | 0.0002 | Clear |
| Qwen3.5 v5 → v5.1 (ToMi FD FB, n=200) | 86.0% → 35.5% | -50.5 [-58.5, -42.5] | <0.0001 | Clear |
| Qwen3.5 v5 → v5.1 (ToMi D1, n=400) | 79.2% → 30.2% | -49.0 [-54.5, -43.3] | <0.0001 | Clear |

---

## Appendix B Engineering details and compute

Core runs used a single NVIDIA L4 (22.5 GB), while Blind Holdout #2, the replay ablation, the 2,000-item ToMi suite and the 2×2 factorial ablation used a single NVIDIA A100 (80 GB) via headless Colab (`fastcolab`), with 4-bit NF4 quantisation (bf16 compute) and LoRA (r=16, α=32, dropout 0.05).

For Gemma 4, the standard `prepare_model_for_kbit_training()` upcasts per-layer embeddings to fp32, which ran out of memory at 22.02 GiB before the first step. Keeping the base weights in bf16, moving the frozen vision and audio towers to CPU during SFT, using non-reentrant gradient checkpointing and casting only the LoRA weights (0.13 GiB) to fp32 brought base memory down to 8.41 GiB. Peak memory was 9.35–9.51 GiB for QLoRA SFT, 10.51 GiB for QDoRA and 11.89 GiB for GRPO (`device_map={"": 0}`). LoRA targets only the 258 text-decoder projections (34.88M trainable parameters, 0.437%), excluding 148 vision/audio modules.

On Qwen3.5-4B, LoRA targets 200 text-decoder linear projections across 24 Gated DeltaNet and 8 full-attention layers (30.47M parameters; peak SFT memory 4.44 GB). GRPO uses `trl.GRPOTrainer` for 40 steps with 4 prompts × 4 rollouts per step (640 completions), T=0.9, β=0.04 and learning rate 10⁻⁵; a 5-step smoke test first caught low-entropy collapse at T=0.7.

In total, 16 trained checkpoints (including the 2-epoch replay ablation and the 2×2 factorial arms), GRPO, two fresh ExploreToM generations, v5/v5.1 offload, ToMi (2,000 items × 4 runs) and more than 18,000 evaluations used 190.28 Colab GPU compute units (82.65 L4 + 107.63 A100, about $19.03).

---

## Appendix C Example traces

These are real outputs, including failures. Full logs are in the repository's `generations.jsonl` files.

### C.1 Format progression from v1 to v3

A complete v1 trace on a short 2nd-order item (`id_2nd_order_000`). It is correct, but every event repeats a line per agent, and absent agents get a `NOT_OBSERVED` line on every later move:

```text
<thought>
ENV WORLD:
  loc(medallion, briefcase) [certain]
  OBSERVE(Xavier, loc(medallion, briefcase)) -> ENV BEL(X): loc(medallion, briefcase) [certain]
  OBSERVE(Priya, loc(medallion, briefcase)) -> ENV BEL(P): loc(medallion, briefcase) [certain]
  OBSERVE(Yara, loc(medallion, briefcase)) -> ENV BEL(Y): loc(medallion, briefcase) [certain]
  leaves(Priya, gallery) [certain]
  OVERRIDE loc(medallion, hamper) [certain]
  OBSERVE(Xavier, loc(medallion, hamper)) -> ENV BEL(X): loc(medallion, hamper) [certain]
  OBSERVE(Yara, loc(medallion, hamper)) -> ENV BEL(Y): loc(medallion, hamper) [certain]
  NOT_OBSERVED(Priya, loc(medallion, hamper))
  leaves(Yara, gallery) [certain]
  OVERRIDE loc(medallion, canister) [certain]
  OBSERVE(Xavier, loc(medallion, canister)) -> ENV BEL(X): loc(medallion, canister) [certain]
  NOT_OBSERVED(Priya, loc(medallion, canister))
  NOT_OBSERVED(Yara, loc(medallion, canister))

ENV BEL(X):
  loc(medallion, canister) [certain]

ENV BEL(X, BEL(P)):
  loc(medallion, briefcase) [certain]

QUERY: loc(medallion, ?) IN ENV BEL(X, BEL(P))
  DERIVE: briefcase [certain]
</thought>
Xavier thinks Priya thinks the medallion is in the briefcase.
```

On a deep item (`ood_deep_order_000`), the same format runs out of tokens before reaching any belief space:

```text
ENV WORLD:
loc(keycard, tray) [certain]
OBSERVE(Tara, loc(keycard, tray)) -> ENV BEL(Tara): ...
OBSERVE(Victor, loc(keycard, tray)) -> ENV BEL(Victor): ...
...
NOT_OBSERVED(Victor, loc(keycard, cubby))
NOT_OBSERVED(Victor, loc(    [TRUNCATED AT 512 TOKENS]
```

The v2 nested-bracket failure vs. v3 flat-path pass on 5th-order `ood_deep_order_059` appears side by side in Section 6.

### C.2 Complete 5th-order trace under untrained v5 and zero-shot English

On 5th-order item `ood_deep_order_041` (gold: `shelf`), the departure order is scrambled relative to the question:

> Wendy, Owen, Victor, Nora, Tara, and Yara are in the gallery. Wendy puts the vial in the shelf while Owen, Victor, Nora, Tara, and Yara watch. Owen leaves the gallery. Wendy moves the vial to the satchel. Victor leaves the gallery. Wendy moves the vial to the briefcase. Nora leaves the gallery. Wendy moves the vial to the wardrobe. Tara leaves the gallery. Wendy moves the vial to the tray. Yara leaves the gallery. Wendy moves the vial to the cubby. Where does Yara think Nora thinks Victor thinks Owen thinks Tara thinks the vial is?

By hand, Tara stayed until the wardrobe and Yara until the tray, while the vial ends in the cubby. Because Owen left first (after `shelf`), inside Owen's model Tara never saw any later move; Victor, Nora and Yara all watched Owen leave, locking the 5th-order chain at `shelf`.

Untrained Gemma -it under v5 + `execute_msn.py` (greedy, 0 retries, exact match: `shelf`):

```text
ENV WORLD:
  enters({Wendy, Owen, Victor, Nora, Tara, Yara}, gallery) [certain]
  loc(vial, shelf) [certain]
  OBSERVE({Owen, Victor, Nora, Tara, Yara}, loc(vial, shelf)) [certain]
  leaves(Owen, gallery) [certain]
  OVERRIDE loc(vial, satchel) [certain]
  OBSERVE({Victor, Nora, Tara, Yara}, loc(vial, satchel)) [certain]
  leaves(Victor, gallery) [certain]
  OVERRIDE loc(vial, briefcase) [certain]
  OBSERVE({Nora, Tara, Yara}, loc(vial, briefcase)) [certain]
  leaves(Nora, gallery) [certain]
  OVERRIDE loc(vial, wardrobe) [certain]
  OBSERVE({Tara, Yara}, loc(vial, wardrobe)) [certain]
  leaves(Tara, gallery) [certain]
  OVERRIDE loc(vial, tray) [certain]
  OBSERVE({Yara}, loc(vial, tray)) [certain]
  leaves(Yara, gallery) [certain]
  OVERRIDE loc(vial, cubby) [certain]
  OBSERVE({}, loc(vial, cubby)) [certain]

QUERY: loc(vial, ?) IN ENV BEL[Yara > Nora > Victor > Owen > Tara]
# execute_msn.py -> shelf (exact match)
```

For comparison, the same frozen Gemma -it weights in zero-shot English fail `ood_deep_order_041` (wrong: `cubby`). This is not an outlier: 12 of zero-shot Gemma -it's 15 failures on the 35-item 5th-order bucket (80% of its errors) dismiss the nested question as a "nonsensical / unanswerable riddle" and either abstain or fall back to the final physical container:

```text
This is a classic riddle designed to be nonsensical. The question asks for a
location based on a chain of nested perspectives:
* Yara thinks (Y) / Nora thinks (N) / Victor thinks (V) / Owen thinks (O) /
  Tara thinks (T) / The vial is (X)
Since the people are performing actions and leaving, their thoughts are
subjective and change. However, the riddle is designed to be unanswerable with
a definitive physical location based on the narrative alone.
The most logical answer is that the question is a trick, and the vial is in
the last place Wendy put it. ... Therefore, the vial is in the cubby.
```

### C.3 Reject-and-Resample

On Hi-ToM item `hitom_ord2_06` (gold: `blue_container`; story omitted under the benchmark licence), Gemma -it v3's greedy trace skipped the belief space and wrote an invalid `ENV WORLD(Abigail, Avery)`. The validator rejected it, and a resample recovered both syntax and the answer:

```text
# Greedy (rejected; wrong: red_pantry)
enters(Owen, Hannah, Avery, Jackson, waiting_room) [certain]
QUERY: loc(cucumber, ?) IN ENV WORLD(Abigail, Avery)
DERIVE: red_pantry [certain]

# Resampled (accepted; correct: blue_container)
ENV BEL[Abigail > Avery]:
Abigail thinks Avery thinks the cucumber is in the blue_container -> loc(cucumber, blue_container) [certain]
QUERY: loc(cucumber, ?) IN ENV BEL[Abigail > Avery]
DERIVE: blue_container [certain]
```

### C.4 Faithfulness versus event consistency (v4 GRPO, fresh ExploreToM)

On `exploretom_fresh_prose_59` (gold: `grey steel locker`; passes `validate_msn.py`), the trace is faithful but wrong. The events explicitly record Henrik leaving before the barometer moves to the teak map chest (`NOT_OBSERVED`), so the executor recovers the gold answer (`grey steel locker`), yet `DERIVE:` and the final prose faithfully agree on the wrong container. (Note also a second parse error in `ENV WORLD:`: Nadia is listed as observing the move to the grey steel locker after leaving, though this does not affect Henrik's belief.)

```text
ENV WORLD:
  loc(barometer, canvas signal bag) [certain]
  OBSERVE({Nadia, Henrik, Clara}, loc(barometer, canvas signal bag)) [certain]
  leaves(Nadia, lantern gallery) [certain]
  OVERRIDE loc(barometer, grey steel locker) [certain]
  OBSERVE({Nadia, Henrik, Clara}, loc(barometer, grey steel locker)) [certain]
  leaves(Henrik, lantern gallery) [certain]
  OVERRIDE loc(barometer, teak map chest) [certain]
  OBSERVE({Nadia, Clara}, loc(barometer, teak map chest)) [certain]
  NOT_OBSERVED({Henrik}, loc(barometer, teak map chest))
ENV BEL[Henrik]:
  Henrik thinks the barometer is in the teak map chest -> loc(barometer, teak map chest) [certain]
QUERY: loc(barometer, ?) IN ENV BEL[Henrik]
  DERIVE: teak map chest [certain]
</thought>
Henrik will search for the brass barometer in the teak map chest.
```

On `exploretom_fresh_prose_20` (gold: `supply trailer`), the model reaches the right answer despite its own events. The events say Soren did not see the move, so the executor answers "khaki canvas satchel", while `DERIVE:` ignores that and gives the right answer. Cases like this explain why executing v4's traces lowered fresh-prose accuracy:

```text
ENV WORLD:
...
OVERRIDE loc(clay seal, supply trailer) [certain]
OBSERVE({Tariq, Helena}, loc(clay seal, supply trailer)) [certain]
NOT_OBSERVED({Soren}, loc(clay seal, supply trailer))
ENV BEL[Soren]:
Soren thinks the clay seal is in the supply trailer -> loc(clay seal, supply trailer)
QUERY: loc(clay seal, ?) IN ENV BEL[Soren]
DERIVE: supply trailer [certain]
</thought> Soren thinks the clay seal is in the supply trailer.
```

On `exploretom_fresh_struct_00` (gold: `striped hatbox`), comparing v3 and v4 GRPO shows what v4 fixed: v3 left Margot out of the events and wrote an underscored container, whereas v4 GRPO recorded a secret observation and kept the name verbatim:

```text
# v3 (unfaithful: Margot missing from events; underscored DERIVE)
OVERRIDE loc(locket, striped_hatbox) [certain]
OBSERVE({Idris}, loc(locket, striped_hatbox)) [certain]
QUERY: loc(locket, ?) IN ENV BEL[Margot]
DERIVE: striped_hatbox [certain]

# v4 GRPO (faithful: secret observation, verbatim container)
OVERRIDE loc(silver stage locket, striped hatbox) [certain]
SECRET_OBSERVE(Margot, loc(silver stage locket, striped hatbox)) [certain]
QUERY: loc(silver stage locket, ?) IN ENV BEL[Margot]
DERIVE: striped hatbox [certain]
```

Similarly, on `exploretom_fresh_prose_14` (gold: `khaki canvas satchel`), v3 answered "in his satchel" and v4 GRPO answered "in the khaki canvas satchel".

### C.5 Reading failures in v5.1 (frozen Gemma -it, fresh 335-word prose)

On `exploretom_fresh_prose_00` (gold: `striped hatbox`; predicted: `crimson velvet bag`), dialogue is misread as physical presence: Margot is only spoken to, yet the parse puts her in the room and the executor faithfully gives her a belief she never formed:

```text
# Story excerpt: "Chloé entered the wardrobe mezzanine... 'Margot,' she whispered,
# 'I found the perfect hat...' Idris stepped closer..."
ENV WORLD:
enters({Chloé, Idris, Margot}, wardrobe mezzanine) [certain]
...
loc(silver stage locket, crimson velvet bag) [certain]
OBSERVE({Idris, Margot}, loc(silver stage locket, crimson velvet bag))
```

On `exploretom_fresh_prose_14` (gold: `khaki canvas satchel`; predicted: `satchel`), the container name is shortened and the parse nests an `enters()` event inside `SECRET_OBSERVE`:

```text
ENV WORLD:
enters(Soren, cataloging tent) [certain]
SECRET_OBSERVE(Helena, enters(Soren, cataloging tent)) [certain]
loc(clay seal, satchel) [certain]
SECRET_OBSERVE(Helena, loc(clay seal, satchel)) [certain]
QUERY: loc(clay seal, ?) IN ENV BEL[Helena]
```

---

*Vector figures and the compiled PDF live alongside this draft in `paper/main.tex`, `paper/main.pdf` and `paper/figures/`. Rebuild everything from live `outputs/` with `paper/build_paper.py`.*
