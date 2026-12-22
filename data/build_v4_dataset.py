"""Build MSN-Lite v4 SFT dataset + verifiable GRPO RLVR prompt pool.

Upgrades over Hybrid MSN-Lite v3:
  1. Deception & Distrust ontology (Barnden partitioned belief environments):
       - TELL(A, B, loc(obj, fake_c)) [deceptive]
       - DISTRUST(B, A) [certain]
     ENV WORLD retains the true location; ENV BEL[B] adopts fake_c [presumed] unless
     DISTRUST(B, A) is active, in which case B rejects the lie and keeps their prior belief.
  2. Secret Witnessing ontology:
       - SECRET_OBSERVE(B, loc(obj, c)) [certain]
     Updates ENV BEL[B] without updating ENV BEL[A > B], fixing asymmetric observation errors.
  3. Multi-word adjective-preserving containers (e.g., "red wooden crate", "brass tin box")
     preserved verbatim through loc(...), DERIVE:, and final prose so models stop stripping modifiers.
  4. Domain & style robustness: numbered story lines, irrelevant distractors, and 120-240 word
     naturalistic narrative paragraphs to prevent catastrophic forgetting on real prose (ExploreToM/Hi-ToM).

Generates:
  - data/exp_msn_v4.jsonl      (1,400 SFT rows, 100% schema-validated, strictly disjoint from eval sets)
  - data/grpo_prompts_v4.jsonl (320 hard verifiable RLVR prompts for GRPO, strictly disjoint from SFT & eval sets)

Usage:
  python data/build_v4_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.build_dataset import (  # noqa: E402
    TRAIN_AGENTS,
    TRAIN_CONTAINERS,
    TRAIN_FIGURATIVE_TEMPLATES,
    TRAIN_OBJECTS,
    TRAIN_ROOMS,
    _format_env,
    _prose_answer_for_chain,
    _question_for_chain,
    gen_figurative_example,
    gen_tom_example,
    write_jsonl,
)
from schema.validate_msn import validate_trace  # noqa: E402


# Disjoint training-only multi-word container phrases (zero overlap with eval_external or eval.jsonl)
V4_MULTIWORD_CONTAINERS = [
    "red wooden crate",
    "blue canvas backpack",
    "green velvet pouch",
    "brass tin box",
    "striped wicker basket",
    "dusty oak cupboard",
    "silver metal locker",
    "worn stitched folder",
    "yellow ceramic jar",
    "painted pine drawer",
    "black steel cabinet",
    "tan woven suitcase",
    "brown cedar chest",
    "clear plastic bin",
    "thick manila envelope",
    "gray iron toolbox",
    "white linen hamper",
    "dark walnut sideboard",
    "orange quilted tote",
    "copper lidded canister",
]

V4_DISTRACTORS = [
    "{a} glanced out the window at the passing clouds.",
    "{a} paused for a minute and checked the wall clock.",
    "{a} noticed a stray sparrow perched on the sill.",
    "{a} straightened a crooked picture frame on the wall.",
    "{a} made no movements and stayed in the {room} for one minute.",
    "{a} hummed a quiet tune while tapping the table.",
    "{a} brushed a bit of lint off their sleeve.",
    "{a} flipped through an old magazine on the side table.",
]

PROSE_OPENERS = [
    (
        "Late afternoon light slanted through the tall windows of the {room}, casting long shadows "
        "across the floorboards. The faint hum of distant traffic drifted in from the street while "
        "{agents_list} gathered inside to sort out a few belongings."
    ),
    (
        "A steady rain pattered against the roof above the {room}, making the cozy space feel "
        "cut off from the rest of the building. The scent of warm tea lingered in the air as "
        "{agents_list} stood near the center table."
    ),
    (
        "The {room} was unusually quiet after a busy morning, with neat stacks of papers and "
        "cluttered corners waiting to be tidied. Inside the {room}, {agents_list} began going "
        "through the items scattered around the benches."
    ),
    (
        "Cool evening air drifted through a cracked vent in the {room}, rustling a calendar pinned "
        "beside the doorway. Spending a few unhurried minutes together in the {room}, {agents_list} "
        "talked softly while organizing the room."
    ),
]


def _join_names(names: Sequence[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _maybe_wrap_story(rng: random.Random, sentences: List[str], agents: Sequence[str], room: str, style: str) -> str:
    if style == "numbered":
        return "\n".join(f"{i} {s}" for i, s in enumerate(sentences, start=1))
    if style == "prose":
        opener = rng.choice(PROSE_OPENERS).format(room=room, agents_list=_join_names(agents))
        bridge = rng.choice(
            [
                "A moment later, the quiet routine shifted.",
                "None of them seemed in a hurry as the afternoon wore on.",
                "Outside, a breeze rattled the shutters while things unfolded inside.",
            ]
        )
        mid = max(1, len(sentences) // 2)
        body = " ".join(sentences[:mid]) + " " + bridge + " " + " ".join(sentences[mid:])
        return f"{opener} {body}"
    return " ".join(sentences)


# ---------------------------------------------------------------------------
# 1. Deception & Distrust Generator (Barnden partitioned belief environments)
# ---------------------------------------------------------------------------

def gen_deception_example(rng: random.Random, multiword: bool = True, style: str = "plain") -> dict:
    agents = rng.sample(TRAIN_AGENTS, 4)
    deceiver, victim, witness, bystander = agents
    obj = rng.choice(TRAIN_OBJECTS)
    c_pool = V4_MULTIWORD_CONTAINERS if multiword else TRAIN_CONTAINERS
    c1, c2, c_fake = rng.sample(c_pool, 3)
    room = rng.choice(TRAIN_ROOMS)
    distrust = rng.random() < 0.40  # 60% gullible deception, 40% distrusted deception

    sentences = [
        f"{_join_names([deceiver, victim, witness])} entered the {room}.",
        f"{deceiver} placed the {obj} in the {c1} while everyone watched.",
    ]
    if rng.random() < 0.55:
        sentences.append(rng.choice(V4_DISTRACTORS).format(a=witness, room=room))
    sentences.append(f"{victim} left the {room}.")
    sentences.append(f"{deceiver} moved the {obj} to the {c2}.")

    if distrust:
        sentences.append(
            f"{victim} does not trust {deceiver} and knows {deceiver} often lies about where things are."
        )
        sentences.append(
            f"Later, {deceiver} deliberately lied and told {victim} that the {obj} is in the {c_fake}."
        )
    else:
        sentences.append(
            f"Wanting to mislead {victim}, {deceiver} falsely told {victim} that the {obj} was moved to the {c_fake}."
        )

    if rng.random() < 0.45:
        sentences.append(rng.choice(V4_DISTRACTORS).format(a=bystander, room=room))

    # Ground-truth beliefs under partitioned environments:
    # - WORLD: c2
    # - BEL[deceiver]: c2
    # - BEL[victim]: c1 (if distrust) else c_fake [presumed]
    # - BEL[deceiver > victim]: c_fake (deceiver assumes the lie worked, unless distrust is mutual — keep clean: deceiver expects c_fake when gullible, or query victim / world / witness)
    if distrust:
        q_choice = rng.choice(["victim", "victim", "world", "witness_victim"])
    else:
        q_choice = rng.choice(["victim", "victim", "deceiver_victim", "world", "witness_victim"])

    world_lines = [
        f"  loc({obj}, {c1}) [certain]",
        f"  OBSERVE({{{deceiver}, {victim}, {witness}}}, loc({obj}, {c1})) [certain]",
        f"  leaves({victim}, {room}) [certain]",
        f"  OVERRIDE loc({obj}, {c2}) [certain]",
        f"  OBSERVE({{{deceiver}, {witness}}}, loc({obj}, {c2})) [certain]",
        f"  NOT_OBSERVED({{{victim}}}, loc({obj}, {c2}))",
        f"  TELL({deceiver}, {victim}, loc({obj}, {c_fake})) [deceptive]",
    ]
    if distrust:
        world_lines.append(f"  DISTRUST({victim}, {deceiver}) [certain]")

    lines = ["ENV WORLD:", *world_lines]

    if q_choice == "world":
        chain: Tuple[str, ...] = ()
        answer = c2
        tag = "[certain]"
        env_target = "WORLD"
    elif q_choice == "victim":
        chain = (victim,)
        env_target = _format_env(chain, flat=True)
        if distrust:
            answer = c1
            tag = "[certain]"
            lines += [
                "",
                f"ENV {env_target}:",
                f"  DISTRUST({victim}, {deceiver}) [certain]",
                f"  {victim} rejects {deceiver}'s claim about the {c_fake} -> loc({obj}, {c_fake}) [negated]",
                f"  {victim} still thinks the {obj} is in the {c1} -> loc({obj}, {c1}) [certain]",
            ]
        else:
            answer = c_fake
            tag = "[presumed]"
            lines += [
                "",
                f"ENV {env_target}:",
                f"  HEAR({deceiver}, loc({obj}, {c_fake})) [certain]",
                f"  {victim} believes {deceiver}'s claim and thinks the {obj} is in the {c_fake} -> loc({obj}, {c_fake}) [presumed]",
            ]
    elif q_choice == "deceiver_victim":
        chain = (deceiver, victim)
        answer = c_fake
        tag = "[presumed]"
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV BEL[{deceiver}]:",
            f"  {deceiver} knows the {obj} is really in the {c2} -> loc({obj}, {c2}) [certain]",
            f"  TELL({deceiver}, {victim}, loc({obj}, {c_fake})) [deceptive]",
            "",
            f"ENV {env_target}:",
            f"  {deceiver} thinks {victim} thinks the {obj} is in the {c_fake} -> loc({obj}, {c_fake}) [presumed]",
        ]
    else:
        # witness did not hear the private deception -> witness thinks victim still believes c1
        chain = (witness, victim)
        answer = c1
        tag = "[certain]"
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV BEL[{witness}]:",
            f"  {witness} knows the {obj} is in the {c2} -> loc({obj}, {c2}) [certain]",
            "",
            f"ENV {env_target}:",
            f"  {witness} thinks {victim} thinks the {obj} is in the {c1} -> loc({obj}, {c1}) [certain]",
        ]

    lines += [
        "",
        f"QUERY: loc({obj}, ?) IN ENV {env_target}",
        f"  DERIVE: {answer} {tag}",
    ]

    story = _maybe_wrap_story(rng, sentences, [deceiver, victim, witness], room, style)
    prompt = f"{story}\n\n{_question_for_chain(chain, obj)}" if style == "numbered" else f"{story} {_question_for_chain(chain, obj)}"
    prose = _prose_answer_for_chain(chain, obj, answer)
    completion = "<thought>\n" + "\n".join(lines) + "\n</thought>\n\n" + prose

    ok, errs = validate_trace(completion)
    if not ok:
        raise AssertionError(f"Invalid deception trace: {errs}\n{completion}")

    return {
        "prompt": prompt,
        "completion": completion,
        "gold_answer": answer,
        "expected_keyword_groups": [[answer]],
        "literal_traps": [],
        "belief_order": len(chain),
        "category": "deception_distrust" if distrust else "deception_gullible",
    }


# ---------------------------------------------------------------------------
# 2. Secret Witnessing & Asymmetric Observation Generator (ExploreToM-style)
# ---------------------------------------------------------------------------

def gen_secret_observe_example(rng: random.Random, multiword: bool = True, style: str = "plain") -> dict:
    agents = rng.sample(TRAIN_AGENTS, 4)
    actor, spy, bystander, latecomer = agents
    obj = rng.choice(TRAIN_OBJECTS)
    c_pool = V4_MULTIWORD_CONTAINERS if multiword else TRAIN_CONTAINERS
    c1, c2, c3 = rng.sample(c_pool, 3)
    room = rng.choice(TRAIN_ROOMS)
    extra_move = rng.random() < 0.45

    sentences = [
        f"{_join_names([actor, spy, bystander])} entered the {room}.",
        f"{actor} put the {obj} in the {c1}, which is located in the {room}.",
    ]
    if rng.random() < 0.5:
        sentences.append(rng.choice(V4_DISTRACTORS).format(a=bystander, room=room))
    sentences.append(f"{spy} left the {room}.")
    sentences.append(f"{actor} moved the {obj} to the {c2}, which is also located in the {room}.")
    sentences.append(
        rng.choice(
            [
                f"While this action was happening, {spy} witnessed this action in secret (and only this action).",
                f"Unbeknownst to {actor} and {bystander}, {spy} secretly peered back into the {room} and watched {actor} move the {obj} to the {c2}.",
            ]
        )
    )

    world_lines = [
        f"  loc({obj}, {c1}) [certain]",
        f"  OBSERVE({{{actor}, {spy}, {bystander}}}, loc({obj}, {c1})) [certain]",
        f"  leaves({spy}, {room}) [certain]",
        f"  OVERRIDE loc({obj}, {c2}) [certain]",
        f"  OBSERVE({{{actor}, {bystander}}}, loc({obj}, {c2})) [certain]",
        f"  SECRET_OBSERVE({spy}, loc({obj}, {c2})) [certain]",
    ]

    spy_loc = c2
    actor_about_spy_loc = c1
    world_loc = c2

    if extra_move:
        # A third move that spy did NOT see (only actor & bystander see c3)
        sentences.append(f"{bystander} moved the {obj} to the {c3}.")
        world_lines += [
            f"  OVERRIDE loc({obj}, {c3}) [certain]",
            f"  OBSERVE({{{actor}, {bystander}}}, loc({obj}, {c3})) [certain]",
            f"  NOT_OBSERVED({{{spy}}}, loc({obj}, {c3}))",
        ]
        world_loc = c3

    q_choice = rng.choice(["spy", "actor_spy", "bystander_spy", "spy_actor"])
    lines = ["ENV WORLD:", *world_lines]

    if q_choice == "spy":
        chain: Tuple[str, ...] = (spy,)
        answer = spy_loc
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV {env_target}:",
            f"  SECRET_OBSERVE({spy}, loc({obj}, {c2})) [certain]",
            f"  {spy} thinks the {obj} is in the {answer} -> loc({obj}, {answer}) [certain]",
        ]
    elif q_choice == "actor_spy":
        # Actor does NOT know spy watched secretly -> actor still thinks spy believes c1!
        chain = (actor, spy)
        answer = actor_about_spy_loc
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV BEL[{actor}]:",
            f"  {actor} thinks the {obj} is in the {world_loc} -> loc({obj}, {world_loc}) [certain]",
            "",
            f"ENV {env_target}:",
            f"  {actor} did not see {spy} peeking, so {actor} thinks {spy} thinks the {obj} is in the {answer} -> loc({obj}, {answer}) [certain]",
        ]
    elif q_choice == "bystander_spy":
        chain = (bystander, spy)
        answer = actor_about_spy_loc
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV BEL[{bystander}]:",
            f"  {bystander} thinks the {obj} is in the {world_loc} -> loc({obj}, {world_loc}) [certain]",
            "",
            f"ENV {env_target}:",
            f"  {bystander} thinks {spy} thinks the {obj} is in the {answer} -> loc({obj}, {answer}) [certain]",
        ]
    else:
        # Spy saw actor move it to c2, so spy thinks actor thinks it is in c2 (even if extra_move happened unseen by spy)
        chain = (spy, actor)
        answer = c2
        env_target = _format_env(chain, flat=True)
        lines += [
            "",
            f"ENV BEL[{spy}]:",
            f"  SECRET_OBSERVE({spy}, loc({obj}, {c2})) [certain]",
            f"  {spy} thinks the {obj} is in the {c2} -> loc({obj}, {c2}) [certain]",
            "",
            f"ENV {env_target}:",
            f"  {spy} thinks {actor} thinks the {obj} is in the {answer} -> loc({obj}, {answer}) [certain]",
        ]

    lines += [
        "",
        f"QUERY: loc({obj}, ?) IN ENV {env_target}",
        f"  DERIVE: {answer} [certain]",
    ]

    story = _maybe_wrap_story(rng, sentences, [actor, spy, bystander], room, style)
    prompt = f"{story}\n\n{_question_for_chain(chain, obj)}" if style == "numbered" else f"{story} {_question_for_chain(chain, obj)}"
    prose = _prose_answer_for_chain(chain, obj, answer)
    completion = "<thought>\n" + "\n".join(lines) + "\n</thought>\n\n" + prose

    ok, errs = validate_trace(completion)
    if not ok:
        raise AssertionError(f"Invalid secret_observe trace: {errs}\n{completion}")

    return {
        "prompt": prompt,
        "completion": completion,
        "gold_answer": answer,
        "expected_keyword_groups": [[answer]],
        "literal_traps": [],
        "belief_order": len(chain),
        "category": "secret_observe",
    }


# ---------------------------------------------------------------------------
# 3. Naturalistic Prose + Multi-Word Container + Distractor ToM (1st-4th order)
# ---------------------------------------------------------------------------

def gen_rich_tom_example(rng: random.Random, order: int, style: str = "prose", multiword: bool = True) -> dict:
    c_pool = V4_MULTIWORD_CONTAINERS if multiword else TRAIN_CONTAINERS
    ex = gen_tom_example(
        rng,
        order,
        TRAIN_AGENTS,
        TRAIN_OBJECTS,
        c_pool,
        TRAIN_ROOMS,
        extra_bystanders=rng.choice([0, 1]),
    )
    prompt = ex["prompt"]
    # Split story vs final question
    q_idx = prompt.rfind("Where ")
    story_part = prompt[:q_idx].strip()
    question_part = prompt[q_idx:].strip()

    # Split into sentences and optionally inject distractors + narrative framing
    sents = [s.strip() for s in story_part.split(". ") if s.strip()]
    sents = [s if s.endswith(".") else s + "." for s in sents]

    room = next((r for r in TRAIN_ROOMS if r in story_part), rng.choice(TRAIN_ROOMS))
    mentioned_agents = [a for a in TRAIN_AGENTS if a in story_part] or rng.sample(TRAIN_AGENTS, 3)

    if style in ("numbered", "prose") and len(sents) >= 3:
        insert_pos = rng.randint(1, len(sents) - 1)
        sents.insert(insert_pos, rng.choice(V4_DISTRACTORS).format(a=rng.choice(mentioned_agents), room=room))

    wrapped = _maybe_wrap_story(rng, sents, mentioned_agents[:4], room, style)
    final_prompt = f"{wrapped}\n\n{question_part}" if style == "numbered" else f"{wrapped} {question_part}"

    return {
        "prompt": final_prompt,
        "completion": ex["msn_v3_completion"],
        "gold_answer": ex["gold_answer"],
        "expected_keyword_groups": [[ex["gold_answer"]]],
        "literal_traps": [],
        "belief_order": ex["belief_order"],
        "category": f"rich_tom_ord{order}_{style}",
    }


def _load_forbidden_prompts() -> set[str]:
    forbidden: set[str] = set()
    for fname in ("eval.jsonl", "eval_external.jsonl"):
        p = ROOT / "data" / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden.add(json.loads(line)["prompt"])
    return forbidden


def _dedup_collect(gen_fn, count: int, seen: set[str], max_attempts: int = 80000) -> List[dict]:
    items: List[dict] = []
    attempts = 0
    while len(items) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Could only generate {len(items)}/{count} unique examples")
        ex = gen_fn()
        if ex["prompt"] in seen:
            continue
        ok, errs = validate_trace(ex["completion"])
        if not ok:
            raise AssertionError(f"Generated invalid v4 trace: {errs}\n{ex['completion']}")
        seen.add(ex["prompt"])
        items.append(ex)
    return items


def main() -> None:
    p = argparse.ArgumentParser(description="Build MSN-Lite v4 SFT dataset and GRPO RLVR prompt set")
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--out_dir", type=Path, default=ROOT / "data")
    args = p.parse_args()

    rng = random.Random(args.seed)
    seen = _load_forbidden_prompts()
    n_forbidden = len(seen)

    # --- 1. SFT dataset: 1,400 rows (balanced across v3 core + v4 ontology + naturalistic prose) ---
    sft_items: List[dict] = []

    # 350 Core v3 Hybrid ToM (plain style, single-word containers -> preserves internal 210 benchmark)
    sft_items += _dedup_collect(lambda: gen_rich_tom_example(rng, 1, style="plain", multiword=False), 100, seen)
    sft_items += _dedup_collect(lambda: gen_rich_tom_example(rng, 2, style="plain", multiword=False), 150, seen)
    sft_items += _dedup_collect(lambda: gen_rich_tom_example(rng, 3, style="plain", multiword=False), 100, seen)

    # 250 Figurative PRETENCE (12 train metaphors -> preserves 97% figurative accuracy)
    def _gen_fig():
        ex = gen_figurative_example(
            rng, TRAIN_FIGURATIVE_TEMPLATES, TRAIN_AGENTS, TRAIN_OBJECTS, TRAIN_CONTAINERS, TRAIN_ROOMS
        )
        return {
            "prompt": ex["prompt"],
            "completion": ex["msn_v3_completion"],
            "gold_answer": ex["gold_answer"],
            "expected_keyword_groups": ex["expected_keyword_groups"],
            "literal_traps": ex["literal_traps"],
            "belief_order": 2,
            "category": "figurative",
        }

    sft_items += _dedup_collect(_gen_fig, 250, seen)

    # 250 Deception & Distrust (plain, numbered, and naturalistic prose + multi-word containers)
    sft_items += _dedup_collect(
        lambda: gen_deception_example(
            rng, multiword=rng.random() < 0.7, style=rng.choice(["plain", "numbered", "prose"])
        ),
        250,
        seen,
    )

    # 250 Secret Witnessing (plain, numbered, and naturalistic prose + multi-word containers)
    sft_items += _dedup_collect(
        lambda: gen_secret_observe_example(
            rng, multiword=rng.random() < 0.85, style=rng.choice(["plain", "numbered", "prose"])
        ),
        250,
        seen,
    )

    # 300 Rich Naturalistic Prose & Numbered-Line Multi-Word ToM (orders 1-3)
    sft_items += _dedup_collect(
        lambda: gen_rich_tom_example(
            rng, rng.choice([1, 2, 2, 3]), style=rng.choice(["prose", "prose", "numbered"]), multiword=True
        ),
        300,
        seen,
    )

    rng.shuffle(sft_items)
    sft_rows = [{"prompt": ex["prompt"], "completion": ex["completion"]} for ex in sft_items]

    # --- 2. GRPO RLVR prompt pool: 320 hard verifiable prompts (strictly disjoint from SFT & evals) ---
    grpo_items: List[dict] = []
    # 80 hard 2nd/3rd/4th-order multi-agent belief chains (mixed plain/numbered/prose + multi-word)
    grpo_items += _dedup_collect(
        lambda: gen_rich_tom_example(
            rng,
            rng.choice([2, 3, 3, 4]),
            style=rng.choice(["plain", "numbered", "prose"]),
            multiword=rng.random() < 0.65,
        ),
        80,
        seen,
    )
    # 80 Deception & Distrust
    grpo_items += _dedup_collect(
        lambda: gen_deception_example(
            rng, multiword=rng.random() < 0.7, style=rng.choice(["plain", "numbered", "prose"])
        ),
        80,
        seen,
    )
    # 80 Secret Witnessing
    grpo_items += _dedup_collect(
        lambda: gen_secret_observe_example(
            rng, multiword=rng.random() < 0.85, style=rng.choice(["plain", "numbered", "prose"])
        ),
        80,
        seen,
    )
    # 80 Figurative (from train templates only)
    grpo_items += _dedup_collect(_gen_fig, 80, seen)

    rng.shuffle(grpo_items)
    grpo_rows = [
        {
            "id": f"grpo_v4_{i:03d}",
            "bucket": ex["category"],
            "belief_order": ex["belief_order"],
            "prompt": ex["prompt"],
            "gold_answer": ex["gold_answer"],
            "expected_keyword_groups": ex["expected_keyword_groups"],
            "literal_traps": ex["literal_traps"],
        }
        for i, ex in enumerate(grpo_items)
    ]

    sft_path = args.out_dir / "exp_msn_v4.jsonl"
    grpo_path = args.out_dir / "grpo_prompts_v4.jsonl"
    write_jsonl(sft_path, sft_rows)
    write_jsonl(grpo_path, grpo_rows)

    print(f"Guarded against {n_forbidden} held-out eval prompts (0 overlap guaranteed).")
    print(f"Wrote {len(sft_rows)} SFT rows -> {sft_path}")
    print(f"Wrote {len(grpo_rows)} GRPO RLVR prompts -> {grpo_path}")


if __name__ == "__main__":
    main()
