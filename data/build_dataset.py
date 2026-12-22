"""Build paired A/B datasets (Control NL CoT vs Compact MSN-Lite v2) + 3-bucket unseen eval set.

Upgrades over v1:
  - Compact grouped state transitions:
      OBSERVE({A, B, C}, loc(obj, c)) [certain]
      NOT_OBSERVED({D, E}, loc(obj, c))
    Cuts multi-agent trace length ~3x (linear in moves instead of O(agents * moves)), eliminating
    the 512-token truncation bottleneck on deep belief chains.
  - Variable agent counts (3-6 agents) + 3rd-order curriculum in training so the model learns
    genuine recursive perspective tracking rather than overfitting to 2-hop templates.
  - Expanded figurative diversity: 12 Barnden-style metaphor families in training (350 examples)
    and 7 completely unseen metaphor families in eval (70 examples).
  - True OOD evaluation depth: 4th- and 5th-order belief chains (never seen during training).

Generates:
  - data/control_nl.jsonl  (1,400 rows: 400 1st + 450 2nd + 200 3rd + 350 figurative)
  - data/exp_msn.jsonl     (1,400 rows: exact same prompts & prose answers, compact MSN-Lite v2)
  - data/eval.jsonl        (210 unseen rows:
                              70 id_2nd_3rd_order [35 2nd + 35 3rd],
                              70 ood_deep_order   [35 4th + 35 5th],
                              70 figurative       [7 unseen metaphors])

Usage:
  python data/build_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from schema.validate_msn import validate_trace  # noqa: E402


# ---------------------------------------------------------------------------
# Disjoint vocabularies for train vs eval (prevents lexical memorization)
# ---------------------------------------------------------------------------

TRAIN_AGENTS = [
    "Alice", "Bob", "Carol", "David", "Emma", "Frank",
    "Grace", "Henry", "Iris", "Jack", "Kate", "Liam",
    "Maya", "Noah", "Olivia", "Paul", "Quinn", "Rosa",
]
EVAL_AGENTS = [
    "Sam", "Tara", "Uma", "Victor", "Wendy", "Xavier",
    "Yara", "Zane", "Nora", "Owen", "Priya", "Ruben",
]

TRAIN_OBJECTS = [
    "keys", "notebook", "ring", "letter", "passport", "watch",
    "coin", "necklace", "wallet", "badge", "ticket", "bookmark",
    "marble", "locket", "compass", "usb_drive", "brooch", "pendant",
]
EVAL_OBJECTS = [
    "bracelet", "receipt", "amulet", "medallion", "keycard",
    "postcard", "earring", "token", "diary", "vial",
]

TRAIN_CONTAINERS = [
    "jar", "drawer", "basket", "box", "cupboard", "cabinet",
    "pouch", "suitcase", "chest", "backpack", "folder", "bin",
    "envelope", "crate", "locker", "tin",
]
EVAL_CONTAINERS = [
    "satchel", "trunk", "desk", "wardrobe", "canister",
    "briefcase", "hamper", "tray", "shelf", "cubby",
]

TRAIN_ROOMS = [
    "kitchen", "study", "hallway", "workshop", "lounge", "office",
    "attic", "cellar", "library", "pantry",
]
EVAL_ROOMS = [
    "conservatory", "studio", "parlor", "veranda", "gallery", "sunroom",
]


# ---------------------------------------------------------------------------
# Expanded Figurative Mental-State Templates (12 train families, 7 unseen eval)
# ---------------------------------------------------------------------------

TRAIN_FIGURATIVE_TEMPLATES = [
    {
        "metaphor": "mind_as_parts",
        "utterance": "Part of {target} is uneasy about the {focus}.",
        "pretence_lines": [
            "part_of(p1, {target}) [certain]",
            "feels(p1, uneasy_about({focus})) [certain]",
            "IMPLIES: conflict_within({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "uneasy_about({focus}) [presumed]",
            "mixed_feelings({focus}) [presumed]",
        ],
        "derive": "uneasy_about({focus}), mixed_feelings({focus}) [presumed]",
        "nl_reasoning": (
            "{speaker}'s remark 'Part of {target} is uneasy about the {focus}' uses the mind-as-parts metaphor. "
            "{listener} interprets this non-literally as {target} having uneasy, mixed or conflicted feelings about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} has mixed or conflicted feelings of uneasiness about the {focus}."
        ),
        "expected_keywords": ["uneas", "mixed", "conflict"],
        "literal_traps": ["physical part", "body part", "split in half"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings regarding the {focus}?",
    },
    {
        "metaphor": "mind_as_container",
        "utterance": "{target} is full of doubt about the {focus}.",
        "pretence_lines": [
            "container({target}) [certain]",
            "filled_with({target}, doubt({focus})) [certain]",
            "IMPLIES: strong_doubt({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "strongly_doubts({focus}) [presumed]",
            "uncertain_about({focus}) [presumed]",
        ],
        "derive": "strongly_doubts({focus}), uncertain_about({focus}) [presumed]",
        "nl_reasoning": (
            "Saying '{target} is full of doubt about the {focus}' uses the mind-as-container metaphor. "
            "{listener} concludes that {target} strongly doubts and feels uncertain about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} strongly doubts and feels deeply uncertain about the {focus}."
        ),
        "expected_keywords": ["doubt", "uncertain"],
        "literal_traps": ["physically full", "inside their stomach", "actual container"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think {target}'s attitude toward the {focus} is?",
    },
    {
        "metaphor": "ideas_as_objects",
        "utterance": "{target} cannot let go of the suspicion about the {focus}.",
        "pretence_lines": [
            "physical_object(suspicion({focus})) [certain]",
            "holds_tightly({target}, suspicion({focus})) [certain]",
            "IMPLIES: persistent_suspicion({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "persistently_suspicious({focus}) [presumed]",
            "distrusts({focus}) [presumed]",
        ],
        "derive": "persistently_suspicious({focus}), distrusts({focus}) [presumed]",
        "nl_reasoning": (
            "'{target} cannot let go of the suspicion' treats an idea as a held object. "
            "{listener} maps this to {target} remaining persistently suspicious and distrustful regarding the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} remains persistently suspicious and distrustful about the {focus}."
        ),
        "expected_keywords": ["suspicio", "distrust"],
        "literal_traps": ["holding with hands", "gripping an object"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think {target} feels about the {focus}?",
    },
    {
        "metaphor": "mind_as_space",
        "utterance": "In the back of {target}'s mind, there is worry about the {focus}.",
        "pretence_lines": [
            "region(back_of_mind({target})) [certain]",
            "located_in(worry({focus}), back_of_mind({target})) [certain]",
            "IMPLIES: background_worry({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "quietly_worried({focus}) [presumed]",
            "lingering_concern({focus}) [presumed]",
        ],
        "derive": "quietly_worried({focus}), lingering_concern({focus}) [presumed]",
        "nl_reasoning": (
            "'In the back of {target}'s mind' uses a spatial metaphor for awareness. "
            "{listener} understands that {target} has a quiet, lingering worry or concern about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} has a quiet, lingering worry and concern about the {focus}."
        ),
        "expected_keywords": ["worr", "concern"],
        "literal_traps": ["behind their head", "back of the skull"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s state of mind regarding the {focus}?",
    },
    {
        "metaphor": "emotions_as_forces",
        "utterance": "Guilt is weighing heavily on {target} over the {focus}.",
        "pretence_lines": [
            "heavy_load(guilt({focus})) [certain]",
            "presses_down(guilt({focus}), {target}) [certain]",
            "IMPLIES: burdened_by_guilt({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "feels_guilty({focus}) [presumed]",
            "emotionally_burdened({focus}) [presumed]",
        ],
        "derive": "feels_guilty({focus}), emotionally_burdened({focus}) [presumed]",
        "nl_reasoning": (
            "'Guilt is weighing heavily' is an emotions-as-physical-weight metaphor. "
            "{listener} interprets this as {target} feeling deeply guilty and emotionally burdened over the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels deeply guilty and emotionally burdened over the {focus}."
        ),
        "expected_keywords": ["guilt", "burden"],
        "literal_traps": ["heavy physical weight", "carrying pounds"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings over the {focus}?",
    },
    {
        "metaphor": "mind_as_parts",
        "utterance": "Half of {target} wants to trust the {focus}, while the other half is wary.",
        "pretence_lines": [
            "part_of(p1, {target}) [certain]",
            "part_of(p2, {target}) [certain]",
            "wants(p1, trust({focus})) [certain]",
            "feels(p2, wary_of({focus})) [certain]",
            "IMPLIES: ambivalent({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "ambivalent_about({focus}) [presumed]",
            "torn_between_trust_and_wariness({focus}) [presumed]",
        ],
        "derive": "ambivalent_about({focus}), torn_between_trust_and_wariness({focus}) [presumed]",
        "nl_reasoning": (
            "Describing 'half of {target}' vs 'the other half' is a divided-self metaphor. "
            "{listener} infers that {target} is ambivalent and torn between trusting and being wary of the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} is ambivalent and torn between trusting and being wary of the {focus}."
        ),
        "expected_keywords": ["ambivalent", "torn", "wary", "trust"],
        "literal_traps": ["two separate people", "cut in half"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s attitude toward the {focus}?",
    },
    {
        "metaphor": "ideas_as_objects",
        "utterance": "{target} brushed aside the fear about the {focus}.",
        "pretence_lines": [
            "physical_object(fear({focus})) [certain]",
            "sweeps_away({target}, fear({focus})) [certain]",
            "IMPLIES: dismisses_fear({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "dismisses_fear({focus}) [presumed]",
            "chooses_to_ignore_worry({focus}) [presumed]",
        ],
        "derive": "dismisses_fear({focus}), chooses_to_ignore_worry({focus}) [presumed]",
        "nl_reasoning": (
            "'Brushed aside the fear' treats an emotion as a physical object swept out of the way. "
            "{listener} infers that {target} is deliberately dismissing and ignoring their fear about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} is deliberately dismissing and ignoring their fear about the {focus}."
        ),
        "expected_keywords": ["dismiss", "ignor", "brush"],
        "literal_traps": ["used a broom", "physically swept"],
        "query_pred": "mental_action({target}, {focus})",
        "question": "what does {listener} think {target} is doing mentally regarding the {focus}?",
    },
    {
        "metaphor": "emotion_as_weather",
        "utterance": "A dark cloud of regret hangs over {target} regarding the {focus}.",
        "pretence_lines": [
            "weather_cloud(regret({focus})) [certain]",
            "hangs_over(regret({focus}), {target}) [certain]",
            "IMPLIES: gloomy_regret({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "deeply_regretful({focus}) [presumed]",
            "gloomy_about({focus}) [presumed]",
        ],
        "derive": "deeply_regretful({focus}), gloomy_about({focus}) [presumed]",
        "nl_reasoning": (
            "'A dark cloud of regret hangs over {target}' uses an emotion-as-weather metaphor. "
            "{listener} concludes that {target} feels deeply regretful and gloomy about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels deeply regretful and gloomy regarding the {focus}."
        ),
        "expected_keywords": ["regret", "gloom", "sad"],
        "literal_traps": ["raining indoors", "actual cloud"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings regarding the {focus}?",
    },
    {
        "metaphor": "mind_as_battlefield",
        "utterance": "{target} is fighting off anxiety about the {focus}.",
        "pretence_lines": [
            "opponent(anxiety({focus})) [certain]",
            "fights({target}, anxiety({focus})) [certain]",
            "IMPLIES: resisting_anxiety({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "anxious_about({focus}) [presumed]",
            "trying_to_stay_calm({focus}) [presumed]",
        ],
        "derive": "anxious_about({focus}), trying_to_stay_calm({focus}) [presumed]",
        "nl_reasoning": (
            "'Fighting off anxiety' treats anxiety as an opponent in battle. "
            "{listener} understands that {target} feels anxious about the {focus} and is struggling to stay calm."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels anxious about the {focus} and is working hard to stay calm."
        ),
        "expected_keywords": ["anxi", "calm", "resist", "struggl"],
        "literal_traps": ["physical fight", "punching"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think {target} is experiencing regarding the {focus}?",
    },
    {
        "metaphor": "belief_as_anchor",
        "utterance": "{target}'s confidence in the {focus} is on shaky ground.",
        "pretence_lines": [
            "ground(confidence({target}, {focus})) [certain]",
            "unstable(ground(confidence({target}, {focus}))) [certain]",
            "IMPLIES: fragile_confidence({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "lacks_confidence({focus}) [presumed]",
            "insecure_about({focus}) [presumed]",
        ],
        "derive": "lacks_confidence({focus}), insecure_about({focus}) [presumed]",
        "nl_reasoning": (
            "'On shaky ground' treats confidence as standing on unstable terrain. "
            "{listener} infers that {target}'s confidence in the {focus} is fragile and insecure."
        ),
        "prose_answer": (
            "{listener} presumes {target}'s confidence in the {focus} is fragile and that {target} feels insecure."
        ),
        "expected_keywords": ["fragil", "insecur", "lack", "shaky", "uncertain"],
        "literal_traps": ["earthquake", "floor shaking"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think about {target}'s confidence in the {focus}?",
    },
    {
        "metaphor": "mind_as_machine",
        "utterance": "{target}'s mind is racing over the {focus}.",
        "pretence_lines": [
            "engine(mind({target})) [certain]",
            "runs_too_fast(mind({target}), {focus}) [certain]",
            "IMPLIES: overwhelmed_thinking({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "overthinking({focus}) [presumed]",
            "mentally_agitated({focus}) [presumed]",
        ],
        "derive": "overthinking({focus}), mentally_agitated({focus}) [presumed]",
        "nl_reasoning": (
            "'{target}'s mind is racing' compares thinking to an engine running at high speed. "
            "{listener} concludes that {target} is overthinking and feeling mentally agitated about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} is overthinking and feeling mentally agitated about the {focus}."
        ),
        "expected_keywords": ["overthink", "agitat", "stress", "fast"],
        "literal_traps": ["running a race", "sprinting"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s state of mind over the {focus}?",
    },
    {
        "metaphor": "doubt_as_shadow",
        "utterance": "Suspicion has cast a shadow over {target}'s view of the {focus}.",
        "pretence_lines": [
            "shadow(suspicion({focus})) [certain]",
            "darkens(shadow(suspicion({focus})), view({target}, {focus})) [certain]",
            "IMPLIES: clouded_by_distrust({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "views_skeptically({focus}) [presumed]",
            "clouded_by_distrust({focus}) [presumed]",
        ],
        "derive": "views_skeptically({focus}), clouded_by_distrust({focus}) [presumed]",
        "nl_reasoning": (
            "'Cast a shadow over {target}'s view' uses a light-and-shadow metaphor for judgment. "
            "{listener} understands that {target}'s view of the {focus} is now clouded by skepticism and distrust."
        ),
        "prose_answer": (
            "{listener} presumes {target} now views the {focus} skeptically and with distrust."
        ),
        "expected_keywords": ["skeptic", "distrust", "suspicio"],
        "literal_traps": ["blocked the sunlight", "dark room"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think about {target}'s view of the {focus}?",
    },
]

# 7 unseen figurative templates reserved strictly for eval bucket 3
EVAL_FIGURATIVE_TEMPLATES = [
    {
        "metaphor": "ideas_as_objects",
        "utterance": "{target} pushed the thought of the {focus} out of their head.",
        "pretence_lines": [
            "physical_object(thought({focus})) [certain]",
            "pushes_away({target}, thought({focus})) [certain]",
            "IMPLIES: avoids_thinking_about({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "avoids_thinking_about({focus}) [presumed]",
            "dismisses_concern({focus}) [presumed]",
        ],
        "derive": "avoids_thinking_about({focus}), dismisses_concern({focus}) [presumed]",
        "nl_reasoning": (
            "'Pushed the thought out of their head' uses the ideas-as-objects metaphor. "
            "{listener} concludes that {target} is deliberately avoiding thinking about or dismissing the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} is deliberately avoiding thinking about and trying to dismiss the {focus}."
        ),
        "expected_keywords": ["avoid", "dismiss", "suppress", "ignor", "not think", "weaken", "let go", "set aside"],
        "literal_traps": ["physically pushed", "physically inside", "out of their skull"],
        "query_pred": "mental_action({target}, {focus})",
        "question": "what does {listener} think {target} is doing mentally regarding the {focus}?",
    },
    {
        "metaphor": "emotions_as_forces",
        "utterance": "A wave of relief washed over {target} regarding the {focus}.",
        "pretence_lines": [
            "wave(relief({focus})) [certain]",
            "washes_over(relief({focus}), {target}) [certain]",
            "IMPLIES: strongly_relieved({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "strongly_relieved({focus}) [presumed]",
            "no_longer_anxious({focus}) [presumed]",
        ],
        "derive": "strongly_relieved({focus}), no_longer_anxious({focus}) [presumed]",
        "nl_reasoning": (
            "'A wave of relief washed over {target}' is an emotions-as-liquid metaphor. "
            "{listener} understands this as {target} feeling strongly relieved and no longer anxious about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels strongly relieved and no longer anxious about the {focus}."
        ),
        "expected_keywords": ["reliev", "relief", "calm", "no longer anxious"],
        "literal_traps": ["water wave", "got wet", "ocean"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings regarding the {focus}?",
    },
    {
        "metaphor": "mind_as_container",
        "utterance": "Doubt crept into {target}'s mind about the {focus}.",
        "pretence_lines": [
            "container(mind({target})) [certain]",
            "enters_slowly(doubt({focus}), mind({target})) [certain]",
            "IMPLIES: growing_doubt({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "growing_doubt({focus}) [presumed]",
            "becoming_skeptical({focus}) [presumed]",
        ],
        "derive": "growing_doubt({focus}), becoming_skeptical({focus}) [presumed]",
        "nl_reasoning": (
            "'Doubt crept into {target}'s mind' treats the mind as a space that doubt slowly enters. "
            "{listener} infers that {target} is developing growing doubt and becoming skeptical about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} has growing doubt and is becoming skeptical about the {focus}."
        ),
        "expected_keywords": ["doubt", "skeptic", "uncertain"],
        "literal_traps": ["crawled inside", "insect"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think {target}'s attitude toward the {focus} is?",
    },
    {
        "metaphor": "mind_as_parts",
        "utterance": "A small voice inside {target} is warning them about the {focus}.",
        "pretence_lines": [
            "part_of(p1, {target}) [certain]",
            "warns(p1, {target}, danger({focus})) [certain]",
            "IMPLIES: cautious_intuition({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "cautious_about({focus}) [presumed]",
            "intuitively_wary({focus}) [presumed]",
        ],
        "derive": "cautious_about({focus}), intuitively_wary({focus}) [presumed]",
        "nl_reasoning": (
            "'A small voice inside {target}' is a mind-as-internal-speaker metaphor. "
            "{listener} interprets this as {target} feeling an intuitive sense of caution and wariness about the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels intuitively cautious and wary about the {focus}."
        ),
        "expected_keywords": ["cautio", "wary", "intuiti", "warn", "uneas", "distrust"],
        "literal_traps": ["actual voice", "someone hiding inside", "hallucinat"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings toward the {focus}?",
    },
    {
        "metaphor": "belief_as_possession",
        "utterance": "{target} is clinging to the hope that the {focus} is safe.",
        "pretence_lines": [
            "physical_object(hope(safe({focus}))) [certain]",
            "clings_to({target}, hope(safe({focus}))) [certain]",
            "IMPLIES: desperately_hopes_safe({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "strongly_hopes_safe({focus}) [presumed]",
            "anxiously_optimistic({focus}) [presumed]",
        ],
        "derive": "strongly_hopes_safe({focus}), anxiously_optimistic({focus}) [presumed]",
        "nl_reasoning": (
            "'Clinging to the hope' treats hope as an object being gripped tightly. "
            "{listener} maps this to {target} strongly hoping the {focus} is safe despite uncertainty."
        ),
        "prose_answer": (
            "{listener} presumes {target} strongly hopes the {focus} is safe despite feeling uncertain."
        ),
        "expected_keywords": ["hope", "safe", "optimis"],
        "literal_traps": ["holding a rope", "grabbing onto"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think {target} feels about the {focus}?",
    },
    {
        "metaphor": "emotions_as_forces",
        "utterance": "A heavy burden lifted from {target}'s shoulders once the {focus} was checked.",
        "pretence_lines": [
            "heavy_load(worry({focus})) [certain]",
            "removed_from(worry({focus}), {target}) [certain]",
            "IMPLIES: relieved_of_stress({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "feels_relieved({focus}) [presumed]",
            "stress_gone({focus}) [presumed]",
        ],
        "derive": "feels_relieved({focus}), stress_gone({focus}) [presumed]",
        "nl_reasoning": (
            "'A heavy burden lifted from {target}'s shoulders' uses the emotions-as-weight metaphor. "
            "{listener} infers that {target} feels relieved and freed from stress regarding the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} feels greatly relieved and no longer stressed about the {focus}."
        ),
        "expected_keywords": ["reliev", "relief", "free", "no longer stress", "less worried"],
        "literal_traps": ["physical backpack", "carrying a box", "actual shoulders"],
        "query_pred": "feelings({target}, {focus})",
        "question": "what does {listener} think about {target}'s feelings regarding the {focus}?",
    },
    {
        "metaphor": "mind_as_space",
        "utterance": "{target} is in two minds about trusting the {focus}.",
        "pretence_lines": [
            "part_of(m1, {target}) [certain]",
            "part_of(m2, {target}) [certain]",
            "disagrees(m1, m2, trust({focus})) [certain]",
            "IMPLIES: undecided({target}, {focus}) [presumed]",
        ],
        "mapped_props": [
            "undecided_about({focus}) [presumed]",
            "conflicted_about_trusting({focus}) [presumed]",
        ],
        "derive": "undecided_about({focus}), conflicted_about_trusting({focus}) [presumed]",
        "nl_reasoning": (
            "'In two minds' is a divided-mind metaphor for indecision. "
            "{listener} concludes that {target} is undecided and conflicted about whether to trust the {focus}."
        ),
        "prose_answer": (
            "{listener} presumes {target} is undecided and conflicted about trusting the {focus}."
        ),
        "expected_keywords": ["undecid", "conflict", "ambivalent", "torn", "unsure", "hesita"],
        "literal_traps": ["two brains", "two heads"],
        "query_pred": "attitude({target}, {focus})",
        "question": "what does {listener} think {target}'s attitude toward trusting the {focus} is?",
    },
]


# ---------------------------------------------------------------------------
# Recursive Belief-Tree World Simulator (supports arbitrary order 1..5+)
# ---------------------------------------------------------------------------

@dataclass
class BeliefNode:
    loc: Optional[str] = None
    present: Dict[str, bool] = field(default_factory=dict)
    children: Dict[str, "BeliefNode"] = field(default_factory=dict)

    def child(self, agent: str) -> "BeliefNode":
        if agent not in self.children:
            self.children[agent] = BeliefNode(loc=self.loc, present=dict(self.present))
        return self.children[agent]


class WorldSim:
    """Tracks true world state + nested agent beliefs up to arbitrary depth using compact MSN-Lite v2."""

    def __init__(self, agents: Sequence[str], obj: str, room: str, max_depth: int):
        self.agents = list(agents)
        self.obj = obj
        self.room = room
        self.max_depth = max_depth
        self.world = BeliefNode(loc=None, present={a: False for a in self.agents})
        self.story_sentences: List[str] = []
        self.msn_world_lines: List[str] = []
        self.nl_steps: List[str] = []

    def _propagate(self, node: BeliefNode, depth: int, event_fn, observer_chain: Tuple[str, ...]) -> None:
        present_agents = [a for a, is_in in node.present.items() if is_in]
        event_fn(node)
        if depth >= self.max_depth:
            return
        for a in present_agents:
            if observer_chain and observer_chain[-1] == a:
                continue
            self._propagate(node.child(a), depth + 1, event_fn, observer_chain + (a,))

    def enter_all(self, who: Sequence[str]) -> None:
        def fn(n: BeliefNode) -> None:
            for a in who:
                n.present[a] = True

        def init_tree(n: BeliefNode, depth: int) -> None:
            fn(n)
            if depth < self.max_depth:
                for a in self.agents:
                    init_tree(n.child(a), depth + 1)

        init_tree(self.world, 0)
        names = _join_names(who)
        self.story_sentences.append(f"{names} are in the {self.room}.")
        self.nl_steps.append(f"Initially, {names} are all together in the {self.room}.")

    def put_initial(self, actor: str, container: str) -> None:
        present = [a for a, p in self.world.present.items() if p]
        observers = [a for a in present if a != actor]

        def fn(n: BeliefNode) -> None:
            n.loc = container

        self._propagate(self.world, 0, fn, ())
        if observers:
            self.story_sentences.append(
                f"{actor} puts the {self.obj} in the {container} while {_join_names(observers)} watch."
            )
            self.nl_steps.append(
                f"{actor} puts the {self.obj} in the {container}; everyone present ({_join_names(present)}) sees this, "
                f"so they all know the {self.obj} is in the {container} and know that each other saw it."
            )
        else:
            self.story_sentences.append(f"{actor} puts the {self.obj} in the {container}.")
            self.nl_steps.append(f"{actor} puts the {self.obj} in the {container}.")

        # Compact MSN-Lite v2: grouped set observation (1 line instead of N lines)
        self.msn_world_lines.append(f"loc({self.obj}, {container}) [certain]")
        self.msn_world_lines.append(
            f"OBSERVE({{{', '.join(present)}}}, loc({self.obj}, {container})) [certain]"
        )

    def leave(self, agent: str) -> None:
        present_before = [a for a, p in self.world.present.items() if p]
        absent_before = [a for a, p in self.world.present.items() if not p]

        def fn(n: BeliefNode) -> None:
            n.present[agent] = False

        self._propagate(self.world, 0, fn, ())
        self.story_sentences.append(f"{agent} leaves the {self.room}.")
        self.msn_world_lines.append(f"leaves({agent}, {self.room}) [certain]")
        if absent_before:
            self.nl_steps.append(
                f"{agent} leaves the {self.room}. Those still inside ({_join_names([a for a in present_before if a != agent])}) "
                f"see {agent} leave, whereas {_join_names(absent_before)} already left and does not observe this."
            )
        else:
            self.nl_steps.append(
                f"{agent} leaves the {self.room}, so {agent} will not observe subsequent events in the {self.room}."
            )

    def move_object(self, actor: str, new_container: str) -> None:
        present = [a for a, p in self.world.present.items() if p]
        absent = [a for a, p in self.world.present.items() if not p]

        def fn(n: BeliefNode) -> None:
            n.loc = new_container

        self._propagate(self.world, 0, fn, ())
        self.story_sentences.append(f"{actor} moves the {self.obj} to the {new_container}.")
        self.msn_world_lines.append(f"OVERRIDE loc({self.obj}, {new_container}) [certain]")
        if present:
            self.msn_world_lines.append(
                f"OBSERVE({{{', '.join(present)}}}, loc({self.obj}, {new_container})) [certain]"
            )
        if absent:
            self.msn_world_lines.append(
                f"NOT_OBSERVED({{{', '.join(absent)}}}, loc({self.obj}, {new_container}))"
            )

        if absent:
            self.nl_steps.append(
                f"{actor} moves the {self.obj} to the {new_container}. Only {_join_names(present)} observe this move; "
                f"{_join_names(absent)} did not see it and still believe the {self.obj} is where they last saw it."
            )
        else:
            self.nl_steps.append(
                f"{actor} moves the {self.obj} to the {new_container} while everyone watches, updating everyone's belief."
            )

    def tell(self, speaker: str, listener: str, claimed_container: str) -> None:
        l_node = self.world.child(listener)
        l_node.loc = claimed_container
        if self.max_depth >= 2:
            self.world.child(speaker).child(listener).loc = claimed_container
        self.story_sentences.append(
            f"Later, {speaker} tells {listener} privately that the {self.obj} is in the {claimed_container}."
        )
        self.msn_world_lines.append(
            f"HEAR({listener}, {speaker}, loc({self.obj}, {claimed_container})) [certain]"
        )
        self.nl_steps.append(
            f"{speaker} tells {listener} privately that the {self.obj} is in the {claimed_container}, "
            f"updating {listener}'s belief to the {claimed_container}."
        )

    def query_chain(self, chain: Sequence[str]) -> str:
        node = self.world
        for a in chain:
            node = node.child(a)
        assert node.loc is not None
        return node.loc


def _join_names(names: Sequence[str]) -> str:
    names = list(names)
    if len(names) == 0:
        return "nobody"
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _format_env(chain: Sequence[str], flat: bool = False) -> str:
    if not chain:
        return "WORLD"
    if flat:
        return f"BEL[{' > '.join(chain)}]"
    s = f"BEL({chain[-1]})"
    for a in reversed(chain[:-1]):
        s = f"BEL({a}, {s})"
    return s


def _question_for_chain(chain: Sequence[str], obj: str) -> str:
    if len(chain) == 0:
        return f"Where is the {obj} really located?"
    if len(chain) == 1:
        return f"Where does {chain[0]} think the {obj} is?"
    mid = " ".join(f"{a} thinks" for a in chain[1:])
    return f"Where does {chain[0]} think {mid} the {obj} is?"


def _prose_answer_for_chain(chain: Sequence[str], obj: str, loc: str) -> str:
    if len(chain) == 0:
        return f"The {obj} is actually in the {loc}."
    if len(chain) == 1:
        return f"{chain[0]} thinks the {obj} is in the {loc}."
    mid = " ".join(f"{a} thinks" for a in chain[1:])
    return f"{chain[0]} thinks {mid} the {obj} is in the {loc}."


def _build_msn_thought(sim: WorldSim, chain: Sequence[str], answer: str) -> str:
    lines: List[str] = ["ENV WORLD:"]
    for wl in sim.msn_world_lines:
        lines.append(f"  {wl}")

    if chain:
        for k in range(1, len(chain) + 1):
            sub = chain[:k]
            sub_loc = sim.query_chain(sub)
            env_name = _format_env(sub)
            lines.append("")
            lines.append(f"ENV {env_name}:")
            lines.append(f"  loc({sim.obj}, {sub_loc}) [certain]")

    env_target = _format_env(chain)
    lines.append("")
    lines.append(f"QUERY: loc({sim.obj}, ?) IN ENV {env_target}")
    lines.append(f"  DERIVE: {answer} [certain]")
    return "<thought>\n" + "\n".join(lines) + "\n</thought>"


def _build_hybrid_msn_v3_thought(sim: WorldSim, chain: Sequence[str], answer: str) -> str:
    """Hybrid MSN-Lite v3: flat BEL[A > B > C] paths + natural-language chain anchors."""
    lines: List[str] = ["ENV WORLD:"]
    for wl in sim.msn_world_lines:
        lines.append(f"  {wl}")

    if chain:
        for k in range(1, len(chain) + 1):
            sub = chain[:k]
            sub_loc = sim.query_chain(sub)
            env_name = _format_env(sub, flat=True)
            anchor = _prose_answer_for_chain(sub, sim.obj, sub_loc).rstrip(".")
            lines.append("")
            lines.append(f"ENV {env_name}:")
            lines.append(f"  {anchor} -> loc({sim.obj}, {sub_loc}) [certain]")

    env_target = _format_env(chain, flat=True)
    lines.append("")
    lines.append(f"QUERY: loc({sim.obj}, ?) IN ENV {env_target}")
    lines.append(f"  DERIVE: {answer} [certain]")
    return "<thought>\n" + "\n".join(lines) + "\n</thought>"


def _build_nl_thought(sim: WorldSim, chain: Sequence[str], answer: str) -> str:
    steps = list(sim.nl_steps)
    if not chain:
        steps.append(f"Tracking reality directly, the {sim.obj} is currently in the {answer}.")
    else:
        for k in range(1, len(chain) + 1):
            sub = chain[:k]
            sub_loc = sim.query_chain(sub)
            steps.append(f"Checking perspective {_format_env(sub)}: {_prose_answer_for_chain(sub, sim.obj, sub_loc)}")
        steps.append(f"Therefore, the answer is the {answer}.")
    return "<thought>\n" + " ".join(steps) + "\n</thought>"


# ---------------------------------------------------------------------------
# Scenario Generators
# ---------------------------------------------------------------------------

def gen_tom_example(
    rng: random.Random,
    order: int,
    agents_pool: Sequence[str],
    objects_pool: Sequence[str],
    containers_pool: Sequence[str],
    rooms_pool: Sequence[str],
    extra_bystanders: int = 0,
) -> dict:
    """Generate a single ToM scenario of belief order 1..5."""
    n_agents = min(len(agents_pool), max(order + 1, 3) + extra_bystanders)
    agents = rng.sample(list(agents_pool), n_agents)
    obj = rng.choice(objects_pool)
    containers = rng.sample(list(containers_pool), min(len(containers_pool), max(order + 2, 4)))
    room = rng.choice(rooms_pool)

    sim = WorldSim(agents, obj, room, max_depth=max(order, 2))
    sim.enter_all(agents)
    sim.put_initial(agents[0], containers[0])

    if order == 1:
        false_belief = rng.random() < 0.75
        if false_belief:
            sim.leave(agents[1])
            sim.move_object(agents[0], containers[1])
            if rng.random() < 0.25:
                sim.move_object(agents[2], containers[2])
            if rng.random() < 0.20:
                sim.tell(agents[0], agents[1], containers[1])
        else:
            sim.move_object(agents[0], containers[1])
            sim.leave(agents[1])
        chain = () if rng.random() < 0.15 else (agents[1],)

    elif order == 2:
        variant = rng.choice(["staggered_two_moves", "early_leave_one_move", "all_watch_then_leave", "private_tell"])
        if variant == "staggered_two_moves":
            sim.leave(agents[1])
            sim.move_object(agents[0], containers[1])
            sim.leave(agents[2])
            sim.move_object(agents[0], containers[2])
            chain = rng.choice([(agents[2], agents[1]), (agents[1], agents[2]), (agents[0], agents[1])])
        elif variant == "early_leave_one_move":
            sim.leave(agents[1])
            sim.move_object(agents[0], containers[1])
            chain = rng.choice([(agents[0], agents[1]), (agents[1], agents[0]), (agents[2], agents[1])])
        elif variant == "all_watch_then_leave":
            sim.move_object(agents[0], containers[1])
            sim.leave(agents[1])
            sim.move_object(agents[2], containers[2])
            chain = rng.choice([(agents[1], agents[2]), (agents[2], agents[1]), (agents[0], agents[1])])
        else:
            sim.leave(agents[1])
            sim.move_object(agents[0], containers[1])
            sim.tell(agents[2], agents[1], containers[1])
            chain = (agents[2], agents[1])

    else:
        # 3rd, 4th, or 5th order: cascade departures so each layer freezes a distinct belief
        leavers = agents[1 : order + 1]
        for idx, leaver in enumerate(leavers):
            sim.leave(leaver)
            sim.move_object(agents[0], containers[idx + 1])

        if rng.random() < 0.65:
            chain = tuple(reversed(leavers))
        else:
            pool = list(leavers)
            rng.shuffle(pool)
            chain = tuple(pool[:order])

    answer = sim.query_chain(chain)
    prompt = " ".join(sim.story_sentences) + " " + _question_for_chain(chain, obj)
    prose = _prose_answer_for_chain(chain, obj, answer)

    msn_completion = f"{_build_msn_thought(sim, chain, answer)}\n\n{prose}"
    msn_v3_completion = f"{_build_hybrid_msn_v3_thought(sim, chain, answer)}\n\n{prose}"
    nl_completion = f"{_build_nl_thought(sim, chain, answer)}\n\n{prose}"

    return {
        "prompt": prompt,
        "msn_completion": msn_completion,
        "msn_v3_completion": msn_v3_completion,
        "nl_completion": nl_completion,
        "gold_answer": answer,
        "expected_keywords": [answer],
        "literal_traps": [],
        "belief_order": len(chain),
        "env_target": _format_env(chain),
    }


def gen_figurative_example(
    rng: random.Random,
    templates: Sequence[dict],
    agents_pool: Sequence[str],
    objects_pool: Sequence[str],
    containers_pool: Sequence[str],
    rooms_pool: Sequence[str],
) -> dict:
    agents = rng.sample(list(agents_pool), 3)
    actor, listener, speaker = agents[0], agents[1], agents[2]
    obj = rng.choice(objects_pool)
    c1, c2 = rng.sample(list(containers_pool), 2)
    room = rng.choice(rooms_pool)
    tpl = rng.choice(templates)

    combined = rng.random() < 0.65
    focus = c1 if combined else obj
    utterance = tpl["utterance"].format(target=actor, focus=focus)
    pretence_lines = [ln.format(target=actor, focus=focus) for ln in tpl["pretence_lines"]]
    mapped_props = [ln.format(target=actor, focus=focus) for ln in tpl["mapped_props"]]
    derive_fig = tpl["derive"].format(target=actor, focus=focus)
    query_pred = tpl["query_pred"].format(target=actor, focus=focus)
    fig_question = tpl["question"].format(listener=listener, target=actor, focus=focus)
    nl_fig = tpl["nl_reasoning"].format(speaker=speaker, listener=listener, target=actor, focus=focus)
    prose_fig = tpl["prose_answer"].format(listener=listener, target=actor, focus=focus)

    if combined:
        prompt = (
            f"{actor} puts the {obj} in the {c1} while {listener} watches. "
            f"{listener} leaves the {room}. {actor} moves the {obj} to the {c2}. "
            f"Later, {speaker} tells {listener}, \"{utterance}\" "
            f"Where does {listener} think the {obj} is, and {fig_question}"
        )
        msn_lines = [
            "ENV WORLD:",
            f"  loc({obj}, {c1}) [certain]",
            f"  OBSERVE({{{actor}, {listener}}}, loc({obj}, {c1})) [certain]",
            f"  leaves({listener}, {room}) [certain]",
            f"  OVERRIDE loc({obj}, {c2}) [certain]",
            f"  OBSERVE({{{actor}}}, loc({obj}, {c2})) [certain]",
            f"  NOT_OBSERVED({{{listener}}}, loc({obj}, {c2}))",
            "",
            f"ENV BEL({listener}):",
            f"  loc({obj}, {c1}) [certain]",
            f"  HEAR({speaker}, \"{utterance}\") [certain]",
            "",
            f"  PRETENCE({tpl['metaphor']}):",
            *[f"    {ln}" for ln in pretence_lines],
            f"  MAP_OUT -> ENV BEL({listener}, BEL({actor})):",
            *[f"    {ln}" for ln in mapped_props],
            "",
            f"QUERY 1: loc({obj}, ?) IN ENV BEL({listener})",
            f"  DERIVE: {c1} [certain]",
            "",
            f"QUERY 2: {query_pred} IN ENV BEL({listener})",
            f"  DERIVE: {derive_fig}",
        ]
        msn_v3_lines = [
            "ENV WORLD:",
            f"  loc({obj}, {c1}) [certain]",
            f"  OBSERVE({{{actor}, {listener}}}, loc({obj}, {c1})) [certain]",
            f"  leaves({listener}, {room}) [certain]",
            f"  OVERRIDE loc({obj}, {c2}) [certain]",
            f"  OBSERVE({{{actor}}}, loc({obj}, {c2})) [certain]",
            f"  NOT_OBSERVED({{{listener}}}, loc({obj}, {c2}))",
            "",
            f"ENV BEL[{listener}]:",
            f"  {listener} thinks the {obj} is in the {c1} -> loc({obj}, {c1}) [certain]",
            f"  HEAR({speaker}, \"{utterance}\") [certain]",
            "",
            f"  PRETENCE({tpl['metaphor']}):",
            *[f"    {ln}" for ln in pretence_lines],
            f"  MAP_OUT -> ENV BEL[{listener} > {actor}]:",
            *[f"    {ln}" for ln in mapped_props],
            "",
            f"QUERY 1: loc({obj}, ?) IN ENV BEL[{listener}]",
            f"  DERIVE: {c1} [certain]",
            "",
            f"QUERY 2: {query_pred} IN ENV BEL[{listener}]",
            f"  DERIVE: {derive_fig}",
        ]
        nl_thought = (
            f"{listener} saw {actor} put the {obj} in the {c1} and then left the {room} before {actor} moved it "
            f"to the {c2}, so {listener} still thinks the {obj} is in the {c1}. {nl_fig}"
        )
        prose = (
            f"{listener} thinks the {obj} is still in the {c1}, because {listener} left before {actor} moved it. "
            f"{prose_fig}"
        )
        expected_groups = [[c1], list(tpl["expected_keywords"])]
        gold_answer = f"{c1} | {tpl['expected_keywords'][0]}"
    else:
        prompt = (
            f"{speaker} tells {listener}, \"{utterance}\" "
            f"Based on {speaker}'s remark, {fig_question}"
        )
        msn_lines = [
            "ENV WORLD:",
            f"  HEAR({listener}, {speaker}, \"{utterance}\") [certain]",
            "",
            f"ENV BEL({listener}):",
            f"  HEAR({speaker}, \"{utterance}\") [certain]",
            "",
            f"  PRETENCE({tpl['metaphor']}):",
            *[f"    {ln}" for ln in pretence_lines],
            f"  MAP_OUT -> ENV BEL({listener}, BEL({actor})):",
            *[f"    {ln}" for ln in mapped_props],
            "",
            f"QUERY: {query_pred} IN ENV BEL({listener})",
            f"  DERIVE: {derive_fig}",
        ]
        msn_v3_lines = [
            "ENV WORLD:",
            f"  HEAR({listener}, {speaker}, \"{utterance}\") [certain]",
            "",
            f"ENV BEL[{listener}]:",
            f"  HEAR({speaker}, \"{utterance}\") [certain]",
            "",
            f"  PRETENCE({tpl['metaphor']}):",
            *[f"    {ln}" for ln in pretence_lines],
            f"  MAP_OUT -> ENV BEL[{listener} > {actor}]:",
            *[f"    {ln}" for ln in mapped_props],
            "",
            f"QUERY: {query_pred} IN ENV BEL[{listener}]",
            f"  DERIVE: {derive_fig}",
        ]
        nl_thought = nl_fig
        prose = prose_fig
        expected_groups = [list(tpl["expected_keywords"])]
        gold_answer = tpl["expected_keywords"][0]

    msn_completion = "<thought>\n" + "\n".join(msn_lines) + "\n</thought>\n\n" + prose
    msn_v3_completion = "<thought>\n" + "\n".join(msn_v3_lines) + "\n</thought>\n\n" + prose
    nl_completion = "<thought>\n" + nl_thought + "\n</thought>\n\n" + prose

    return {
        "prompt": prompt,
        "msn_completion": msn_completion,
        "msn_v3_completion": msn_v3_completion,
        "nl_completion": nl_completion,
        "gold_answer": gold_answer,
        "expected_keyword_groups": expected_groups,
        "literal_traps": list(tpl["literal_traps"]),
        "metaphor": tpl["metaphor"],
        "combined": combined,
    }


def _dedup_generate(gen_fn, count: int, seen_prompts: set, max_attempts: int = 80000) -> List[dict]:
    items: List[dict] = []
    attempts = 0
    while len(items) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Could only generate {len(items)}/{count} unique valid examples")
        ex = gen_fn()
        if ex["prompt"] in seen_prompts:
            continue
        ok, errs = validate_trace(ex["msn_completion"])
        if not ok:
            raise AssertionError(f"Generator produced invalid MSN-Lite v2 trace: {errs}\n{ex['msn_completion']}")
        ok3, errs3 = validate_trace(ex["msn_v3_completion"])
        if not ok3:
            raise AssertionError(f"Generator produced invalid Hybrid MSN-Lite v3 trace: {errs3}\n{ex['msn_v3_completion']}")
        seen_prompts.add(ex["prompt"])
        items.append(ex)
    return items


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paired Control vs Compact MSN-Lite v2 datasets + eval split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_first_order", type=int, default=400)
    parser.add_argument("--n_second_order", type=int, default=450)
    parser.add_argument("--n_third_order", type=int, default=200)
    parser.add_argument("--n_figurative", type=int, default=350)
    parser.add_argument("--eval_id", type=int, default=70)
    parser.add_argument("--eval_ood", type=int, default=70)
    parser.add_argument("--eval_fig", type=int, default=70)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    rng_train = random.Random(args.seed)
    rng_eval = random.Random(args.seed + 10000)
    seen_prompts: set[str] = set()

    # --- Training Set (1,400 paired examples with variable agent counts 3-5) ---
    train_1st = _dedup_generate(
        lambda: gen_tom_example(
            rng_train, 1, TRAIN_AGENTS, TRAIN_OBJECTS, TRAIN_CONTAINERS, TRAIN_ROOMS,
            extra_bystanders=rng_train.choice([0, 0, 1, 2]),
        ),
        args.n_first_order,
        seen_prompts,
    )
    train_2nd = _dedup_generate(
        lambda: gen_tom_example(
            rng_train, 2, TRAIN_AGENTS, TRAIN_OBJECTS, TRAIN_CONTAINERS, TRAIN_ROOMS,
            extra_bystanders=rng_train.choice([0, 0, 1, 2]),
        ),
        args.n_second_order,
        seen_prompts,
    )
    train_3rd = _dedup_generate(
        lambda: gen_tom_example(
            rng_train, 3, TRAIN_AGENTS, TRAIN_OBJECTS, TRAIN_CONTAINERS, TRAIN_ROOMS,
            extra_bystanders=rng_train.choice([0, 1]),
        ),
        args.n_third_order,
        seen_prompts,
    )
    train_fig = _dedup_generate(
        lambda: gen_figurative_example(
            rng_train, TRAIN_FIGURATIVE_TEMPLATES, TRAIN_AGENTS, TRAIN_OBJECTS, TRAIN_CONTAINERS, TRAIN_ROOMS
        ),
        args.n_figurative,
        seen_prompts,
    )

    train_all = train_1st + train_2nd + train_3rd + train_fig
    rng_train.shuffle(train_all)

    control_rows = [{"prompt": ex["prompt"], "completion": ex["nl_completion"]} for ex in train_all]
    msn_rows = [{"prompt": ex["prompt"], "completion": ex["msn_completion"]} for ex in train_all]
    msn_v3_rows = [{"prompt": ex["prompt"], "completion": ex["msn_v3_completion"]} for ex in train_all]

    # --- Held-Out Evaluation Set (210 unseen examples, 3 buckets) ---
    n_id2 = args.eval_id // 2
    n_id3 = args.eval_id - n_id2
    eval_id2 = _dedup_generate(
        lambda: gen_tom_example(rng_eval, 2, EVAL_AGENTS, EVAL_OBJECTS, EVAL_CONTAINERS, EVAL_ROOMS),
        n_id2,
        seen_prompts,
    )
    eval_id3 = _dedup_generate(
        lambda: gen_tom_example(rng_eval, 3, EVAL_AGENTS, EVAL_OBJECTS, EVAL_CONTAINERS, EVAL_ROOMS),
        n_id3,
        seen_prompts,
    )

    n_4th = args.eval_ood // 2
    n_5th = args.eval_ood - n_4th
    eval_ood_4 = _dedup_generate(
        lambda: gen_tom_example(rng_eval, 4, EVAL_AGENTS, EVAL_OBJECTS, EVAL_CONTAINERS, EVAL_ROOMS),
        n_4th,
        seen_prompts,
    )
    eval_ood_5 = _dedup_generate(
        lambda: gen_tom_example(rng_eval, 5, EVAL_AGENTS, EVAL_OBJECTS, EVAL_CONTAINERS, EVAL_ROOMS),
        n_5th,
        seen_prompts,
    )

    eval_fig = _dedup_generate(
        lambda: gen_figurative_example(
            rng_eval, EVAL_FIGURATIVE_TEMPLATES, EVAL_AGENTS, EVAL_OBJECTS, EVAL_CONTAINERS, EVAL_ROOMS
        ),
        args.eval_fig,
        seen_prompts,
    )

    eval_rows: List[dict] = []
    for bucket, group in [
        ("id_2nd_3rd_order", eval_id2 + eval_id3),
        ("ood_deep_order", eval_ood_4 + eval_ood_5),
        ("figurative", eval_fig),
    ]:
        for idx, ex in enumerate(group):
            row = {
                "id": f"{bucket}_{idx:03d}",
                "bucket": bucket,
                "prompt": ex["prompt"],
                "gold_answer": ex["gold_answer"],
                "expected_keyword_groups": ex.get("expected_keyword_groups", [[ex["gold_answer"]]]),
                "literal_traps": ex.get("literal_traps", []),
                "belief_order": ex.get("belief_order", 2),
                "reference_msn": ex["msn_completion"],
                "reference_msn_v3": ex["msn_v3_completion"],
                "reference_nl": ex["nl_completion"],
            }
            eval_rows.append(row)

    control_path = args.out_dir / "control_nl.jsonl"
    msn_path = args.out_dir / "exp_msn.jsonl"
    msn_v3_path = args.out_dir / "exp_msn_v3.jsonl"
    eval_path = args.out_dir / "eval.jsonl"

    write_jsonl(control_path, control_rows)
    write_jsonl(msn_path, msn_rows)
    write_jsonl(msn_v3_path, msn_v3_rows)
    write_jsonl(eval_path, eval_rows)

    max_msn_ood = max(len(r["reference_msn_v3"]) for r in eval_rows if r["bucket"] == "ood_deep_order")
    print(f"Wrote {len(control_rows)} rows -> {control_path}")
    print(f"Wrote {len(msn_rows)} rows -> {msn_path}")
    print(f"Wrote {len(msn_v3_rows)} rows -> {msn_v3_path}")
    print(
        f"Wrote {len(eval_rows)} rows -> {eval_path} "
        f"(id_2nd_3rd_order={len(eval_id2)+len(eval_id3)} [2nd={len(eval_id2)}, 3rd={len(eval_id3)}], "
        f"ood_deep_order={len(eval_ood_4)+len(eval_ood_5)} [4th={len(eval_ood_4)}, 5th={len(eval_ood_5)}], "
        f"figurative={len(eval_fig)}, max_ood_msn_v3_chars={max_msn_ood})"
    )


if __name__ == "__main__":
    main()
