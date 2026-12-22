"""v5 Hard Neural -> Symbolic Offload Benchmark (Zero Fine-Tuning).

Prompts an off-the-shelf instruction-tuned LLM (`google/gemma-4-E4B-it` or `Qwen/Qwen3.5-4B`,
with ZERO LoRA/SFT training) strictly as a semantic parser translating prose stories into
canonical MSN-Lite `ENV WORLD:` events + a single `QUERY:` line, then executes the belief state
deterministically in Python via `schema/execute_msn.py`.

Evaluates across all three locked ToM benchmarks (440 prompts total):
  1. `data/eval.jsonl` (140 ToM rows: 70 ID 2nd/3rd + 70 OOD 4th/5th; excludes figurative)
  2. `data/eval_external.jsonl` (180 rows: 60 Hi-ToM 1-4 + 60 ExploreToM Struct + 60 Prose)
  3. `data/eval_exploretom_fresh.jsonl` (120 rows: 60 Struct + 60 335-word Qwen2.5-infilled Prose)

Also supports deterministic label-free parse-retry (up to `--max_retries` rounds at `--temperature`)
ONLY for rows where `execute_trace()` returns `None` (unparseable).

Usage:
  python eval_v5_neurosymbolic.py --model_id google/gemma-4-E4B-it --out_dir outputs/eval_v5_neurosymbolic/gemma4_it
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_adapters import load_base_model, score_answer  # noqa: E402
from schema.execute_msn import execute_trace  # noqa: E402


V5_SYSTEM_PROMPT = """You are a strict semantic parser for a deterministic symbolic belief-tracking engine.
Your ONLY job is to translate the story and question into an exact chronological `ENV WORLD:` event log and a single `QUERY:` line.
Do NOT solve the question, do NOT write `ENV BEL[...]`, and do NOT output any prose or explanation.

Use ONLY these exact primitives inside `ENV WORLD:`:
- Initial state: `loc(object, location) [certain]` followed by `OBSERVE({A, B, ...}, loc(object, location)) [certain]` listing EVERY person who sees it.
- Enter / leave: `enters(Agent, room) [certain]` or `leaves(Agent, room) [certain]` (or `{A, B}` for groups).
- Object moved: `OVERRIDE loc(object, new_location) [certain]` followed immediately by `OBSERVE({present_agents}, loc(object, new_location)) [certain]` listing ONLY the people currently in that room (including the mover). Ignore irrelevant actions about unrelated objects or moods.
- Secret witnessing (peeking, watching unseen, witnessing in secret): `SECRET_OBSERVE(Spy, loc(object, new_location)) [certain]` right after the move (do NOT put the spy inside the public `OBSERVE({...})` set).
- Private telling: `TELL(Speaker, Listener, loc(object, location)) [certain]` (add `[deceptive]` instead of `[certain]` if lying).
- Distrust: `DISTRUST(Listener, Speaker) [certain]` if Listener doubts/distrusts Speaker.

Special question types:
- If the question asks `In which room ...`, track the room name as the location: `loc(target, room_name)`.
- If the question asks `(knows about it / does not know about it)` about a topic, initialize `OBSERVE({all_agents}, loc(topic, does not know about it)) [certain]`, then emit `OBSERVE({first_knower}, loc(topic, knows about it)) [certain]` and `TELL(Speaker, Listener, loc(topic, knows about it)) [certain]` for each tell.

End with ONE exact query line matching the question's nesting order (outermost thinker first):
- Reality: `QUERY: loc(object, ?) IN ENV WORLD`
- 1st-order ("Where does A think..."): `QUERY: loc(object, ?) IN ENV BEL[A]`
- k-th order ("Where does A think B thinks C thinks..."): `QUERY: loc(object, ?) IN ENV BEL[A > B > C]`
Use the exact object and container/room names from the story."""

V5_FEWSHOT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "Anika, Bram, and Dina are in the studio. Anika puts the coin in the red box while Bram and Dina watch. "
        "Bram leaves the studio. Anika moves the coin to the blue jar. "
        "Where does Anika think Bram thinks the coin is?",
        "ENV WORLD:\n"
        "  enters({Anika, Bram, Dina}, studio) [certain]\n"
        "  loc(coin, red box) [certain]\n"
        "  OBSERVE({Anika, Bram, Dina}, loc(coin, red box)) [certain]\n"
        "  leaves(Bram, studio) [certain]\n"
        "  OVERRIDE loc(coin, blue jar) [certain]\n"
        "  OBSERVE({Anika, Dina}, loc(coin, blue jar)) [certain]\n"
        "\n"
        "QUERY: loc(coin, ?) IN ENV BEL[Anika > Bram]",
    ),
    (
        "Kira entered the workshop. Kira placed the brass key in the leather pouch. "
        "Kira moved the brass key to the green tray. While Kira did this, Sven peeked through a crack in the door and secretly witnessed the move. "
        "Sven entered the workshop. "
        "In which container will Sven search for the brass key?",
        "ENV WORLD:\n"
        "  enters(Kira, workshop) [certain]\n"
        "  loc(brass key, leather pouch) [certain]\n"
        "  OBSERVE({Kira}, loc(brass key, leather pouch)) [certain]\n"
        "  OVERRIDE loc(brass key, green tray) [certain]\n"
        "  OBSERVE({Kira}, loc(brass key, green tray)) [certain]\n"
        "  SECRET_OBSERVE(Sven, loc(brass key, green tray)) [certain]\n"
        "  enters(Sven, workshop) [certain]\n"
        "\n"
        "QUERY: loc(brass key, ?) IN ENV BEL[Sven]",
    ),
    (
        "Anika told privately to Bram about the budget plan. Bram told privately to Dina about the budget plan. "
        "What does Bram think about Dina's belief on budget plan? (knows about it / does not know about it)",
        "ENV WORLD:\n"
        "  OBSERVE({Anika, Bram, Dina}, loc(budget plan, does not know about it)) [certain]\n"
        "  OBSERVE({Anika}, loc(budget plan, knows about it)) [certain]\n"
        "  TELL(Anika, Bram, loc(budget plan, knows about it)) [certain]\n"
        "  TELL(Bram, Dina, loc(budget plan, knows about it)) [certain]\n"
        "\n"
        "QUERY: loc(budget plan, ?) IN ENV BEL[Bram > Dina]",
    ),
]


V51_SYSTEM_PROMPT = """You are a strict semantic parser for a deterministic symbolic belief-tracking engine.
Use your internal thinking concisely (under 200 words) to unpack the story carefully:
  1. Identify the EXACT target object (or topic) and question type: `container`, `room`, or `knowledge`.
  2. Skip ALL irrelevant distractors (unrelated objects, other rooms' unrelated stories, moods, likes/dislikes, lost phones, mice/cats). Emit events ONLY for the target and the people interacting with it.
  3. Carefully track who is currently inside the room at every moment (anyone who entered and has NOT yet left MUST be listed in `OBSERVE({...})`, even if a sentence only names the mover).
  4. Spot veiled/literary SECRET_OBSERVE cues: peeking through a crack/doorway/window, watching unseen from shadows/hallway/outside, secretly witnessing, glancing back unnoticed, or spying. Emit `SECRET_OBSERVE(Spy, ...)` and NEVER put the spy inside the public `OBSERVE({...})` set!
  5. Strictly separate CONTAINERS from ROOMS:
     - Use `loc(object, container) [certain]` ONLY for containers (box, bag, trunk, hatbox, bin, drawer, locker, pouch, shelf, etc.). NEVER write a room name inside `loc(...)`!
     - Use `in_room(target, room) [certain]` ONLY for rooms (kitchen, trailer, hut, mezzanine, multipurpose room, etc.) when the question asks `In which room...`.
     - Use `loc(topic, knows about it)` / `loc(topic, does not know about it)` ONLY when the question asks `(knows about it / does not know about it)`.

After thinking, output ONLY these three blocks (no prose, no `ENV BEL[...]`, no answer):
TARGET: object=<exact target>, type=<container|room|knowledge>
ENV WORLD:
  <chronological primitives: enters, leaves, loc/in_room, OVERRIDE, OBSERVE, SECRET_OBSERVE, TELL [certain|deceptive], DISTRUST>
QUERY: <loc|in_room>(<exact target>, ?) IN ENV <WORLD|BEL[A]|BEL[A > B > ...]>"""

V51_FEWSHOT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "1 Anika, Bram, and Dina entered the studio.\n"
        "2 The coin is in the red box.\n"
        "3 Bram saw a mouse.\n"
        "4 Anika moved the coin to the green jar.\n"
        "5 Bram exited the studio.\n"
        "6 Anika moved the coin to the blue tray.\n"
        "7 Anika, Bram, and Dina entered the hallway.\n"
        "8 The apple is in the yellow crate.\n"
        "9 Dina moved the apple to the brown basket.\n\n"
        "Where does Anika think Bram thinks the coin is?",
        "TARGET: object=coin, type=container\n"
        "ENV WORLD:\n"
        "  enters({Anika, Bram, Dina}, studio) [certain]\n"
        "  loc(coin, red box) [certain]\n"
        "  OBSERVE({Anika, Bram, Dina}, loc(coin, red box)) [certain]\n"
        "  OVERRIDE loc(coin, green jar) [certain]\n"
        "  OBSERVE({Anika, Bram, Dina}, loc(coin, green jar)) [certain]\n"
        "  leaves(Bram, studio) [certain]\n"
        "  OVERRIDE loc(coin, blue tray) [certain]\n"
        "  OBSERVE({Anika, Dina}, loc(coin, blue tray)) [certain]\n"
        "\n"
        "QUERY: loc(coin, ?) IN ENV BEL[Anika > Bram]",
    ),
    (
        "The quiet workshop smelled of oil. Kira stepped inside the workshop and tucked the brass key into a leather pouch. "
        "Moments later, Kira shifted the brass key into a green tray. Unbeknownst to Kira, Sven peered through a crack in the doorway and saw only that move. "
        "Sven then walked into the workshop. "
        "In which container will Sven search for the brass key?",
        "TARGET: object=brass key, type=container\n"
        "ENV WORLD:\n"
        "  enters(Kira, workshop) [certain]\n"
        "  loc(brass key, leather pouch) [certain]\n"
        "  OBSERVE({Kira}, loc(brass key, leather pouch)) [certain]\n"
        "  OVERRIDE loc(brass key, green tray) [certain]\n"
        "  OBSERVE({Kira}, loc(brass key, green tray)) [certain]\n"
        "  SECRET_OBSERVE(Sven, loc(brass key, green tray)) [certain]\n"
        "  enters(Sven, workshop) [certain]\n"
        "\n"
        "QUERY: loc(brass key, ?) IN ENV BEL[Sven]",
    ),
    (
        "Oren entered the archive room. Oren placed the brass compass inside the oak chest, which is in the archive room. "
        "Kira entered the archive room. "
        "In which room does Kira think Oren will search for the oak chest?",
        "TARGET: object=oak chest, type=room\n"
        "ENV WORLD:\n"
        "  enters(Oren, archive room) [certain]\n"
        "  in_room(oak chest, archive room) [certain]\n"
        "  OBSERVE({Oren}, in_room(oak chest, archive room)) [certain]\n"
        "  enters(Kira, archive room) [certain]\n"
        "  OBSERVE({Oren, Kira}, in_room(oak chest, archive room)) [certain]\n"
        "\n"
        "QUERY: in_room(oak chest, ?) IN ENV BEL[Kira > Oren]",
    ),
    (
        "Anika told privately to Bram about the budget plan. Bram told privately to Dina about the budget plan. "
        "What does Bram think about Dina's belief on budget plan? (knows about it / does not know about it)",
        "TARGET: object=budget plan, type=knowledge\n"
        "ENV WORLD:\n"
        "  OBSERVE({Anika, Bram, Dina}, loc(budget plan, does not know about it)) [certain]\n"
        "  OBSERVE({Anika}, loc(budget plan, knows about it)) [certain]\n"
        "  TELL(Anika, Bram, loc(budget plan, knows about it)) [certain]\n"
        "  TELL(Bram, Dina, loc(budget plan, knows about it)) [certain]\n"
        "\n"
        "QUERY: loc(budget plan, ?) IN ENV BEL[Bram > Dina]",
    ),
]


def _self_test_fewshots(prompt_version: str = "v5.1") -> None:
    if prompt_version == "v5.1":
        examples = V51_FEWSHOT_EXAMPLES
        expected = ["green jar", "green tray", "archive room", "knows about it"]
    else:
        examples = V5_FEWSHOT_EXAMPLES
        expected = ["red box", "green tray", "knows about it"]
    for i, ((_, trace), exp) in enumerate(zip(examples, expected)):
        pred, dbg = execute_trace(trace)
        print(f"[{prompt_version} fewshot {i+1}] pred={pred!r} expected={exp!r} dbg={dbg}")
        assert pred == exp, f"Fewshot {i+1} mismatch: {pred!r} != {exp!r}"
    print(f"[{prompt_version}] ALL FEWSHOTS PASSED!")


def build_messages(story_prompt: str, prompt_version: str = "v5", enable_thinking: bool = False) -> List[dict]:
    sys_prompt = V51_SYSTEM_PROMPT if prompt_version == "v5.1" else V5_SYSTEM_PROMPT
    examples = V51_FEWSHOT_EXAMPLES if prompt_version == "v5.1" else V5_FEWSHOT_EXAMPLES
    if enable_thinking:
        # Single-turn prompt with inline worked examples so native thinking activates cleanly without multi-turn drift
        blocks = ["Here are worked examples of the exact output format:\n"]
        for i, (u, a) in enumerate(examples, 1):
            blocks.append(f"### Example {i}\nStory & Question:\n{u}\n\nOutput:\n{a}\n")
        blocks.append(f"### Now parse this Story & Question:\n{story_prompt}")
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n".join(blocks)},
        ]
    msgs = [{"role": "system", "content": sys_prompt}]
    for u, a in examples:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": story_prompt})
    return msgs


def render_v5_prompt(story_prompt: str, tokenizer, prompt_version: str = "v5", enable_thinking: bool = False) -> str:
    sys_prompt = V51_SYSTEM_PROMPT if prompt_version == "v5.1" else V5_SYSTEM_PROMPT
    msgs = build_messages(story_prompt, prompt_version=prompt_version, enable_thinking=enable_thinking)
    for candidate_msgs in (
        msgs,
        [
            {"role": "user", "content": sys_prompt + "\n\n" + msgs[1]["content"]},
            *msgs[2:],
        ],
    ):
        try:
            return tokenizer.apply_chat_template(
                candidate_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(candidate_msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                continue
        except Exception:
            continue
    return tokenizer.apply_chat_template(msgs[1:], tokenize=False, add_generation_prompt=True)


def _resolve_eos_ids(model, tokenizer):
    """Preserve all model stop tokens (e.g. Gemma 4 <turn|> + <eos>, Qwen3.5 <|im_end|>) instead of clobbering."""
    ids = []
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, (list, tuple)):
        ids.extend(int(x) for x in gc_eos if x is not None)
    elif gc_eos is not None:
        ids.append(int(gc_eos))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in ids:
        ids.append(int(tokenizer.eos_token_id))
    for tok in ("<turn|>", "<end_of_turn>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(tid)
    return ids if len(ids) > 1 else (ids[0] if ids else tokenizer.eos_token_id)


def _has_eot(text: str) -> bool:
    return any(t in text for t in ("<turn|>", "<end_of_turn>", "<|im_end|>", "<eos>", "<|endoftext|>"))


def _strip_pad(text: str, pad_tok: Optional[str]) -> str:
    if pad_tok:
        text = text.replace(pad_tok, "")
    return text.replace("<pad>", "")


def generate_batch(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 0.6,
    prompt_version: str = "v5",
    enable_thinking: bool = False,
    think_budget: int = 0,
    parse_budget: int = 512,
) -> List[str]:
    import torch

    texts = [
        render_v5_prompt(p, tokenizer, prompt_version=prompt_version, enable_thinking=enable_thinking)
        for p in prompts
    ]
    device = model.get_input_embeddings().weight.device
    eos_ids = _resolve_eos_ids(model, tokenizer)
    pad_tok = tokenizer.pad_token
    skip_special = not enable_thinking

    def _run_gen(batch_texts: List[str], max_tok: int) -> List[str]:
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=max_tok,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        return [_strip_pad(tokenizer.decode(seq[input_len:], skip_special_tokens=skip_special), pad_tok) for seq in out]

    if not (enable_thinking and think_budget > 0):
        return _run_gen(texts, max_new_tokens)

    # Phase 1: Bounded native thinking (+ early-finish parses that fit inside think_budget)
    phase1 = _run_gen(texts, think_budget)

    # Identify sequences that did not finish (no EOT token yet) and run Phase 2 with dedicated parse_budget
    need_p2_idx: List[int] = []
    p2_prompts: List[str] = []
    p2_prefixes: List[str] = []

    for i, (base_txt, p1) in enumerate(zip(texts, phase1)):
        if _has_eot(p1):
            continue
        is_gemma = ("<|channel>thought" in p1) or ("<|channel>thought" in base_txt)
        close_tag = "<channel|>" if is_gemma else "</think>"
        if close_tag in p1:
            # Already closed thinking, just needs more tokens to finish ENV WORLD + QUERY
            prefix = p1
        else:
            # Still thinking at think_budget -> force close thinking cleanly so Phase 2 emits ENV WORLD + QUERY
            prefix = p1.rstrip() + f"\n{close_tag}\n"
        need_p2_idx.append(i)
        p2_prefixes.append(prefix)
        p2_prompts.append(base_txt + prefix)

    if need_p2_idx:
        phase2 = _run_gen(p2_prompts, parse_budget)
        for idx, pref, p2 in zip(need_p2_idx, p2_prefixes, phase2):
            phase1[idx] = pref + p2

    return phase1


def score_exec_pred(pred: Optional[str], row: dict) -> Tuple[bool, bool]:
    if not pred:
        return False, False
    exact_ok, _ = score_answer(pred, row)
    norm_ok, _ = score_answer(pred.replace("_", " "), row)
    return exact_ok, norm_ok


def bucket_group(bench: str, bucket: str) -> str:
    if bench == "external" and bucket.startswith("hitom_"):
        return "hitom_all"
    return bucket


def eval_benchmark(
    bench_name: str,
    rows: List[dict],
    model,
    tokenizer,
    batch_size: int,
    max_new_tokens: int,
    max_retries: int,
    temperature: float,
    prompt_version: str = "v5",
    enable_thinking: bool = False,
    think_budget: int = 0,
    parse_budget: int = 512,
) -> Tuple[dict, List[dict]]:
    t0 = time.time()
    n = len(rows)

    # Round 0: Greedy semantic parse
    greedy_gens: List[str] = []
    for start in range(0, n, batch_size):
        chunk = rows[start : start + batch_size]
        greedy_gens.extend(
            generate_batch(
                model,
                tokenizer,
                [r["prompt"] for r in chunk],
                max_new_tokens,
                do_sample=False,
                prompt_version=prompt_version,
                enable_thinking=enable_thinking,
                think_budget=think_budget,
                parse_budget=parse_budget,
            )
        )
        print(f"  [{bench_name}] greedy {min(start + batch_size, n)}/{n} ({time.time()-t0:.1f}s)", flush=True)

    # Execute deterministically on round 0
    results = []
    unparsed_indices = []
    for i, (row, gen) in enumerate(zip(rows, greedy_gens)):
        pred, dbg = execute_trace(gen)
        parsed = bool(dbg.get("parsed")) and pred is not None
        exact_ok, norm_ok = score_exec_pred(pred, row)
        rec = {
            "id": row["id"],
            "benchmark": bench_name,
            "bucket": row["bucket"],
            "belief_order": row.get("belief_order"),
            "gold_answer": row["gold_answer"],
            "greedy_generation": gen,
            "greedy_pred": pred,
            "greedy_parsed": parsed,
            "greedy_exact_ok": exact_ok,
            "greedy_ok": norm_ok,
            "final_generation": gen,
            "final_pred": pred,
            "final_parsed": parsed,
            "final_exact_ok": exact_ok,
            "final_ok": norm_ok,
            "retry_round": 0,
            "dbg": {k: v for k, v in dbg.items() if k != "world_loc"},
        }
        results.append(rec)
        if not parsed:
            unparsed_indices.append(i)

    # Optional label-free parse-retry rounds ONLY for rows where execute_trace() returned None
    pending = list(unparsed_indices)
    for rnd in range(1, max_retries + 1):
        if not pending:
            break
        print(f"  [{bench_name}] parse-retry round {rnd}/{max_retries} on {len(pending)} unparsed rows...", flush=True)
        still_pending = []
        for start in range(0, len(pending), batch_size):
            idxs = pending[start : start + batch_size]
            gens = generate_batch(
                model,
                tokenizer,
                [rows[idx]["prompt"] for idx in idxs],
                max_new_tokens,
                do_sample=True,
                temperature=temperature,
                prompt_version=prompt_version,
                enable_thinking=enable_thinking,
                think_budget=think_budget,
                parse_budget=parse_budget,
            )
            for idx, gen in zip(idxs, gens):
                pred, dbg = execute_trace(gen)
                parsed = bool(dbg.get("parsed")) and pred is not None
                if parsed:
                    exact_ok, norm_ok = score_exec_pred(pred, rows[idx])
                    results[idx].update(
                        {
                            "final_generation": gen,
                            "final_pred": pred,
                            "final_parsed": True,
                            "final_exact_ok": exact_ok,
                            "final_ok": norm_ok,
                            "retry_round": rnd,
                            "dbg": {k: v for k, v in dbg.items() if k != "world_loc"},
                        }
                    )
                else:
                    still_pending.append(idx)
        pending = still_pending

    # Aggregate summary
    def agg(recs: List[dict]) -> dict:
        tot = max(1, len(recs))
        gp = sum(r["greedy_parsed"] for r in recs)
        gc = sum(r["greedy_ok"] for r in recs)
        gce = sum(r["greedy_exact_ok"] for r in recs)
        fp = sum(r["final_parsed"] for r in recs)
        fc = sum(r["final_ok"] for r in recs)
        fce = sum(r["final_exact_ok"] for r in recs)
        return {
            "total": len(recs),
            "greedy_parse_rate": round(100.0 * gp / tot, 1),
            "greedy_acc": round(100.0 * gc / tot, 1),
            "greedy_exact_acc": round(100.0 * gce / tot, 1),
            "retry_parse_rate": round(100.0 * fp / tot, 1),
            "retry_acc": round(100.0 * fc / tot, 1),
            "retry_exact_acc": round(100.0 * fce / tot, 1),
            "acc_given_parsed": round(100.0 * fc / max(1, fp), 1) if fp else 0.0,
        }

    by_bucket: Dict[str, List[dict]] = defaultdict(list)
    by_order: Dict[str, List[dict]] = defaultdict(list)
    for r in results:
        by_bucket[r["bucket"]].append(r)
        bg = bucket_group(bench_name, r["bucket"])
        if bg != r["bucket"]:
            by_bucket[bg].append(r)
        if r.get("belief_order") is not None:
            by_order[f"order_{r['belief_order']}"].append(r)

    summary = {
        "benchmark": bench_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "overall": agg(results),
        "by_bucket": {k: agg(v) for k, v in sorted(by_bucket.items())},
        "by_order": {k: agg(v) for k, v in sorted(by_order.items())},
    }
    return summary, results


def parse_args():
    p = argparse.ArgumentParser(description="v5 Zero-Shot Neural -> Symbolic Offload Eval")
    p.add_argument("--model_id", type=str, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--prompt_version", choices=("v5", "v5.1"), default="v5")
    p.add_argument("--enable_thinking", action="store_true")
    p.add_argument("--think_budget", type=int, default=0, help="If >0 with --enable_thinking, cap phase-1 thinking tokens then force-close into phase-2 parse")
    p.add_argument("--parse_budget", type=int, default=512, help="Dedicated phase-2 tokens for TARGET/ENV WORLD/QUERY after thinking closes")
    p.add_argument("--limit", type=int, default=0, help="Optional limit per benchmark (0 = all)")
    p.add_argument("--custom_eval", type=Path, default=None, help="Optional single custom eval JSONL file (e.g. blind holdout2)")
    p.add_argument("--custom_bench_name", type=str, default="holdout2", help="Benchmark key name when --custom_eval is set")
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--self_test", action="store_true", help="Verify few-shot examples locally without GPU")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        _self_test_fewshots(args.prompt_version)
        return

    from transformers import AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN")
    print(f"[v5] Loading tokenizer & 4-bit model: {args.model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = load_base_model(args.model_id, no_4bit=args.no_4bit, hf_token=hf_token)

    if args.custom_eval is not None:
        benchmarks = [(args.custom_bench_name, args.custom_eval)]
    else:
        benchmarks = [
            ("internal", ROOT / "data" / "eval.jsonl"),
            ("external", ROOT / "data" / "eval_external.jsonl"),
            ("fresh", ROOT / "data" / "eval_exploretom_fresh.jsonl"),
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = {
        "model_id": args.model_id,
        "prompt_version": args.prompt_version,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "think_budget": args.think_budget,
        "parse_budget": args.parse_budget,
        "benchmarks": {},
    }
    all_records: List[dict] = []

    for bench_name, path in benchmarks:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if bench_name == "internal":
            rows = [r for r in rows if r["bucket"] != "figurative"]
        if args.limit > 0:
            rows = rows[: args.limit]
        print(
            f"\n[{args.prompt_version}] Evaluating {args.model_id} (thinking={args.enable_thinking}, "
            f"think_budget={args.think_budget}, parse_budget={args.parse_budget}, max_tok={args.max_new_tokens}) "
            f"on {bench_name} ({len(rows)} rows)...",
            flush=True,
        )
        summary, recs = eval_benchmark(
            bench_name=bench_name,
            rows=rows,
            model=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_retries=args.max_retries,
            temperature=args.temperature,
            prompt_version=args.prompt_version,
            enable_thinking=args.enable_thinking,
            think_budget=args.think_budget,
            parse_budget=args.parse_budget,
        )
        all_summaries["benchmarks"][bench_name] = summary
        all_records.extend(recs)
        o = summary["overall"]
        print(
            f"[{args.prompt_version}:{bench_name}] greedy={o['greedy_acc']:.1f}% (parse={o['greedy_parse_rate']:.1f}%) "
            f"| retry={o['retry_acc']:.1f}% (parse={o['retry_parse_rate']:.1f}%) "
            f"| acc|parsed={o['acc_given_parsed']:.1f}%",
            flush=True,
        )
        if args.limit > 0 and recs:
            s0 = recs[0]
            print(f"  [sample0] id={s0['id']} gold={s0['gold_answer']!r} pred={s0['final_pred']!r} parsed={s0['final_parsed']} len={len(s0['final_generation'])}", flush=True)
            print(f"  [sample0 TAIL] {s0['final_generation'][-350:]!r}", flush=True)
        for bk, bo in summary["by_bucket"].items():
            print(
                f"   └─ {bk:<30}: greedy={bo['greedy_acc']:5.1f}% | retry={bo['retry_acc']:5.1f}% "
                f"(parse={bo['retry_parse_rate']:5.1f}%)",
                flush=True,
            )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    with (args.out_dir / "generations.jsonl").open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[v5] Saved summary.json & generations.jsonl -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
