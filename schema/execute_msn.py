"""Deterministic symbolic belief-state executor for MSN-Lite (v1-v4 + v5).

Parses the `ENV WORLD:` event stream and `QUERY:` line from an MSN-Lite `<thought>` trace,
executes arbitrary-depth recursive epistemic updates deterministically, and returns the exact
logically entailed answer for `ENV WORLD`, `ENV BEL[A]`, or `ENV BEL[A > B > C > ...]`.

Supported primitives:
  - Initial / world locations : loc(obj, container) [certain]
  - Typed room locations (v5.1): in_room(target, room) [certain] (strictly separate from containers)
  - Moves                     : OVERRIDE loc(obj, container) [certain] | OVERRIDE in_room(target, room) [certain]
  - Presence / departures     : enters(A, room), leaves(A, room)
  - Public observations       : OBSERVE({A, B, ...}, loc(obj, c) | in_room(t, r)) [certain]
  - Non-observations          : NOT_OBSERVED({C, ...}, loc(obj, c) | in_room(t, r))
  - Secret witnessing (v4)    : SECRET_OBSERVE(B, loc(obj, c) | in_room(t, r)) [certain]
  - Honest & deceptive tells  : TELL(A, B, loc(obj, c) | in_room(t, r)) [certain|presumed|deceptive]
  - Distrust blocking (v4)    : DISTRUST(B, A) [certain]
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from schema.validate_msn import extract_thought  # noqa: E402


# ---------------------------------------------------------------------------
# Recursive Belief Tree (arbitrary depth, faithful to Barnden partitioned envs)
# ---------------------------------------------------------------------------

class BeliefNode:
    """Recursive epistemic state node: holds an agent's belief about object locations
    plus nested child BeliefNodes representing what this agent believes other agents believe."""

    def __init__(self) -> None:
        self.loc: Dict[str, str] = {}
        self.children: Dict[str, "BeliefNode"] = {}

    def set_recursive(self, obj: str, val: str, witnesses: Set[str], depth: int, parent: Optional[str] = None) -> None:
        self.loc[obj] = val
        if depth <= 0:
            return
        for w in witnesses:
            if w == parent:
                continue
            if w not in self.children:
                self.children[w] = BeliefNode()
            self.children[w].set_recursive(obj, val, witnesses, depth - 1, parent=w)

    def query(self, chain: Sequence[str], obj: str) -> Optional[str]:
        if not chain:
            return self.loc.get(obj)
        nxt = chain[0]
        child = self.children.get(nxt)
        if child is None:
            return self.loc.get(obj)
        res = child.query(chain[1:], obj)
        return res if res is not None else self.loc.get(obj)


class SymbolicBeliefEngine:
    """Executes parsed MSN-Lite `ENV WORLD:` events deterministically to arbitrary belief depth."""

    def __init__(self, max_depth: int = 6) -> None:
        self.max_depth = max_depth
        self.world_loc: Dict[str, str] = {}
        self.present: Set[str] = set()
        self.all_agents: Set[str] = set()
        self.distrust: Set[Tuple[str, str]] = set()  # (listener, speaker)
        self.beliefs: Dict[str, BeliefNode] = {}
        self.last_obj: Optional[str] = None
        self.last_loc: Optional[str] = None

    def _ensure_agent(self, a: str) -> None:
        a = a.strip()
        if not a:
            return
        self.all_agents.add(a)
        if a not in self.beliefs:
            self.beliefs[a] = BeliefNode()

    def _norm(self, s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower().replace("_", " "))

    def handle_enter(self, agents: Sequence[str]) -> None:
        for a in agents:
            self._ensure_agent(a)
            self.present.add(a)

    def handle_leave(self, agents: Sequence[str]) -> None:
        for a in agents:
            self._ensure_agent(a)
            self.present.discard(a)

    def handle_world_loc(self, obj: str, container: str) -> None:
        o = self._norm(obj)
        c = container.strip()
        self.world_loc[o] = c
        self.last_obj = o
        self.last_loc = c

    def handle_observe(self, witnesses: Sequence[str], obj: str, container: str) -> None:
        o = self._norm(obj)
        c = container.strip()
        w_set = {w.strip() for w in witnesses if w.strip()}
        for w in w_set:
            self._ensure_agent(w)
            self.present.add(w)
        # Keep world synced if an OBSERVE appears without a preceding OVERRIDE
        self.world_loc[o] = c
        self.last_obj = o
        self.last_loc = c
        # Common-knowledge update among witnesses: every witness updates their belief and
        # believes all co-witnesses also updated theirs (recursively up to max_depth).
        capped = set(list(w_set)[:12])
        for w in capped:
            self.beliefs[w].set_recursive(o, c, capped, self.max_depth - 1, parent=w)

    def handle_secret_observe(self, spy: str, obj: str, container: str) -> None:
        o = self._norm(obj)
        c = container.strip()
        spy = spy.strip()
        self._ensure_agent(spy)
        # Spy learns the true location AND knows everyone currently present (who publicly observed) knows it,
        # WITHOUT anyone else updating their belief about the spy!
        self.beliefs[spy].loc[o] = c
        for other in self.present:
            if other != spy:
                if other not in self.beliefs[spy].children:
                    self.beliefs[spy].children[other] = BeliefNode()
                self.beliefs[spy].children[other].set_recursive(o, c, self.present, self.max_depth - 2)

    def handle_distrust(self, listener: str, speaker: str) -> None:
        listener, speaker = listener.strip(), speaker.strip()
        self._ensure_agent(listener)
        self._ensure_agent(speaker)
        self.distrust.add((listener, speaker))

    def handle_tell(self, speaker: str, listener: str, obj: str, container: str, deceptive: bool = False) -> None:
        speaker, listener = speaker.strip(), listener.strip()
        o = self._norm(obj)
        c = container.strip()
        self._ensure_agent(speaker)
        self._ensure_agent(listener)

        # If non-deceptive and speaker has no prior belief recorded for this object, speaker holds it too
        if (not deceptive) and (o not in self.beliefs[speaker].loc):
            self.beliefs[speaker].loc[o] = c

        # If listener distrusts speaker, listener rejects the claim and keeps prior belief!
        if (listener, speaker) in self.distrust:
            return

        # Listener adopts the told location (and thinks speaker believes it too)
        self.beliefs[listener].loc[o] = c
        if speaker not in self.beliefs[listener].children:
            self.beliefs[listener].children[speaker] = BeliefNode()
        self.beliefs[listener].children[speaker].loc[o] = c

        # Speaker believes listener adopted the told location
        if listener not in self.beliefs[speaker].children:
            self.beliefs[speaker].children[listener] = BeliefNode()
        self.beliefs[speaker].children[listener].loc[o] = c

    def _norm_key(self, pred_type: str, obj: str) -> str:
        base = self._norm(obj)
        return f"room::{base}" if pred_type.lower() in ("in_room", "room_of") else base

    def query(self, chain: Sequence[str], obj: str, pred_type: str = "loc") -> Optional[str]:
        o = self._norm_key(pred_type, obj)
        if not chain:
            res = self.world_loc.get(o)
            if res is not None:
                return res
            # Transitive fallback for in_room(obj): check in_room(container_of_obj)
            if pred_type.lower() in ("in_room", "room_of"):
                cont = self.world_loc.get(self._norm(obj))
                if cont:
                    return self.world_loc.get(self._norm_key("in_room", cont))
            return None
        # Match agent name case-insensitively
        name_map = {a.lower(): a for a in self.all_agents}
        norm_chain = [name_map.get(a.strip().lower(), a.strip()) for a in chain]
        root = self.beliefs.get(norm_chain[0])
        if root is None:
            return None
        res = root.query(norm_chain[1:], o)
        if res is not None:
            return res
        # Transitive fallback for in_room(obj): check agent's belief about container -> room of container
        if pred_type.lower() in ("in_room", "room_of"):
            cont = root.query(norm_chain[1:], self._norm(obj))
            if cont:
                r_cont = root.query(norm_chain[1:], self._norm_key("in_room", cont))
                if r_cont is not None:
                    return r_cont
                r_world = self.world_loc.get(self._norm_key("in_room", cont))
                if r_world is not None:
                    return r_world
        # Fallback: try matching by last word of object if alias drifted (e.g. "locket" vs "silver stage locket")
        prefix = "room::" if pred_type.lower() in ("in_room", "room_of") else ""
        o_bare = self._norm(obj)
        o_head = o_bare.split()[-1] if o_bare else ""
        for k in list(self.world_loc.keys()):
            if prefix and not k.startswith(prefix):
                continue
            if (not prefix) and k.startswith("room::"):
                continue
            k_bare = k[len(prefix):]
            if k_bare.split()[-1] == o_head:
                r2 = root.query(norm_chain[1:], k)
                if r2 is not None:
                    return r2
        return None


# ---------------------------------------------------------------------------
# MSN-Lite `ENV WORLD:` + `QUERY:` Parser
# ---------------------------------------------------------------------------

RE_LOC = re.compile(r"(loc|in_room|room_of)\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)", re.I)
RE_OBSERVE = re.compile(r"^(?:OBSERVE|PUBLIC_OBSERVE)\(\s*\{?([^})]+)\}?\s*,\s*(loc|in_room|room_of)\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*\)", re.I)
RE_SECRET_OBS = re.compile(r"^SECRET_OBSERVE\(\s*\{?([^})]+)\}?\s*,\s*(loc|in_room|room_of)\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*\)", re.I)
RE_TELL = re.compile(r"^TELL\(\s*([^,()]+?)\s*,\s*\{?([^})]+)\}?\s*,\s*(loc|in_room|room_of)\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*\)", re.I)
RE_HEAR = re.compile(r"^HEAR\(\s*\{?([^})]+)\}?\s*,\s*([^,()]+?)\s*,\s*(loc|in_room|room_of)\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*\)", re.I)
RE_DISTRUST = re.compile(r"^DISTRUST\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)", re.I)
RE_LEAVE = re.compile(r"^leaves?\(\s*(?:\{([^}]+)\}|([^,)]+))(?:\s*,\s*[^)]+)?\)", re.I)
RE_ENTER = re.compile(r"^enters?\(\s*(?:\{([^}]+)\}|([^,)]+))(?:\s*,\s*[^)]+)?\)", re.I)
RE_QUERY = re.compile(r"^QUERY(?:\s+\d+)?:\s*(loc|in_room|room_of)\(\s*([^,()]+?)(?:\s*,\s*\?)?\s*\)\s*IN\s+(?:ENV\s+)?(WORLD|BEL\(.+\)|BEL\[.+\])\s*$", re.I)


def strip_native_thinking(text: str) -> str:
    """Truncate at end-of-turn special tokens, then return text after the final thinking tag."""
    for eot in ("<turn|>", "<end_of_turn>", "<|im_end|>", "<eos>", "<|endoftext|>"):
        if eot in text:
            text = text.split(eot, 1)[0]
    for delim in ("</think>", "<channel|>"):
        if delim in text:
            after = text.rsplit(delim, 1)[1].strip()
            if after:
                return after
    if text.count("<|thought|>") >= 2:
        after = text.rsplit("<|thought|>", 1)[1].strip()
        if after:
            return after
    return text


def _pred_key(pred_name: str, obj: str) -> str:
    return f"room::{obj}" if pred_name.lower() in ("in_room", "room_of") else obj


def _split_agents(raw: str) -> List[str]:
    return [a.strip() for a in raw.strip("{} ").split(",") if a.strip()]


def parse_env_chain(env_str: str) -> List[str]:
    s = env_str.strip()
    if s.upper() == "WORLD":
        return []
    # Flat v3/v4 format: BEL[A > B > C]
    m = re.match(r"^BEL\[(.+)\]$", s)
    if m:
        return [a.strip() for a in m.group(1).split(">") if a.strip()]
    # Nested v1/v2 format: BEL(A, BEL(B, BEL(C)))
    if s.startswith("BEL("):
        return re.findall(r"BEL\(\s*([A-Za-z0-9_' -]+?)\s*(?:,|\))", s)
    return []


def execute_trace(text: str, max_depth: int = 6) -> Tuple[Optional[str], dict]:
    """Parse `<thought>` (or raw trace), execute `ENV WORLD:` deterministically, and answer `QUERY:`.

    Returns `(predicted_location, debug_info)`.
    """
    raw_post = strip_native_thinking(text)
    thought = extract_thought(raw_post) or raw_post
    # Remove any leftover special tokens like <eos>, <end_of_turn>, <|im_end|>
    thought = re.sub(r"<\|?/?[a-zA-Z0-9_]+\|?>", "", thought)
    # Strip markdown code fences, bold markers, and leading bullet prefixes if present
    cleaned = []
    for raw in thought.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("```"):
            continue
        ln = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", ln)
        ln = ln.strip("`").strip()
        cleaned.append(ln)
    lines = cleaned

    # Collect the FINAL ENV WORLD block and FINAL matching QUERY line (immune to draft blocks inside thinking)
    in_world = False
    world_lines: List[str] = []
    query_pred_type: str = "loc"
    query_obj: Optional[str] = None
    query_chain: Optional[List[str]] = None

    for ln in lines:
        if ln.upper().startswith("ENV WORLD:"):
            in_world = True
            world_lines = []
            continue
        if ln.upper().startswith("ENV ") and not ln.upper().startswith("ENV WORLD:"):
            in_world = False
            continue
        if ln.upper().startswith("TARGET:"):
            continue
        if ln.upper().startswith("QUERY"):
            in_world = False
            mq = RE_QUERY.match(ln)
            if mq:
                query_pred_type = "in_room" if mq.group(1).lower() in ("in_room", "room_of") else "loc"
                query_obj = mq.group(2).strip()
                query_chain = parse_env_chain(mq.group(3).strip())
            continue
        if in_world:
            world_lines.append(ln)

    if not world_lines or query_obj is None or query_chain is None:
        return None, {"parsed": False, "reason": "missing_world_or_query", "n_world_lines": len(world_lines)}

    # Pre-scan DISTRUST so order within ENV WORLD (before or after TELL) still blocks deceptive claims
    eff_depth = min(10, max(2, len(query_chain)))
    engine = SymbolicBeliefEngine(max_depth=eff_depth)
    events_executed = 0

    for ln in world_lines:
        md = RE_DISTRUST.match(ln)
        if md:
            engine.handle_distrust(md.group(1), md.group(2))

    # Execute events in order
    for idx, ln in enumerate(world_lines):
        if ln.upper().startswith("NOT_OBSERVED("):
            # Also register mentioned agents so they exist in engine
            m_ag = re.match(r"NOT_OBSERVED\(\s*\{?([^})]+)\}?", ln, re.I)
            if m_ag:
                for a in _split_agents(m_ag.group(1)):
                    engine._ensure_agent(a)
            continue

        md = RE_DISTRUST.match(ln)
        if md:
            engine.handle_distrust(md.group(1), md.group(2))
            events_executed += 1
            continue

        ms = RE_SECRET_OBS.match(ln)
        if ms:
            key = _pred_key(ms.group(2), ms.group(3))
            for spy in _split_agents(ms.group(1)):
                engine.handle_secret_observe(spy, key, ms.group(4))
            events_executed += 1
            continue

        mo = RE_OBSERVE.match(ln)
        if mo:
            key = _pred_key(mo.group(2), mo.group(3))
            engine.handle_observe(_split_agents(mo.group(1)), key, mo.group(4))
            events_executed += 1
            continue

        mt = RE_TELL.match(ln)
        if mt:
            deceptive = "[deceptive]" in ln.lower()
            key = _pred_key(mt.group(3), mt.group(4))
            for listener in _split_agents(mt.group(2)):
                engine.handle_tell(mt.group(1), listener, key, mt.group(5), deceptive=deceptive)
            events_executed += 1
            continue

        mh = RE_HEAR.match(ln)
        if mh:
            deceptive = "[deceptive]" in ln.lower()
            key = _pred_key(mh.group(3), mh.group(4))
            for listener in _split_agents(mh.group(1)):
                engine.handle_tell(mh.group(2), listener, key, mh.group(5), deceptive=deceptive)
            events_executed += 1
            continue

        ml = RE_LEAVE.match(ln)
        if ml:
            engine.handle_leave(_split_agents(ml.group(1) or ml.group(2)))
            events_executed += 1
            continue

        me = RE_ENTER.match(ln)
        if me:
            engine.handle_enter(_split_agents(me.group(1) or me.group(2)))
            events_executed += 1
            continue

        # Plain loc(obj, c) / in_room(obj, r) or OVERRIDE ...
        mloc = RE_LOC.search(ln)
        if mloc and (ln.lower().startswith(("loc(", "in_room(", "room_of(")) or ln.upper().startswith("OVERRIDE ")):
            key = _pred_key(mloc.group(1), mloc.group(2))
            container = mloc.group(3)
            engine.handle_world_loc(key, container)
            # If the NEXT line is NOT an explicit OBSERVE, auto-update currently present agents
            next_ln = world_lines[idx + 1] if idx + 1 < len(world_lines) else ""
            if not RE_OBSERVE.match(next_ln):
                if engine.present:
                    engine.handle_observe(list(engine.present), key, container)
            events_executed += 1
            continue

    pred = engine.query(query_chain, query_obj, pred_type=query_pred_type)
    return pred, {
        "parsed": True,
        "events_executed": events_executed,
        "query_pred_type": query_pred_type,
        "query_obj": query_obj,
        "query_chain": query_chain,
        "world_loc": dict(engine.world_loc),
    }


def _self_test() -> None:
    import json

    # 1. Test on all 140 non-figurative gold traces in data/eval.jsonl (2nd, 3rd, 4th, 5th order!)
    eval_rows = [json.loads(l) for l in (ROOT / "data" / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tom_rows = [r for r in eval_rows if r["bucket"] != "figurative"]
    ok_v2 = ok_v3 = 0
    for r in tom_rows:
        gold = r["gold_answer"].strip().lower()
        p2, _ = execute_trace(r["reference_msn"])
        p3, _ = execute_trace(r["reference_msn_v3"])
        if p2 and p2.strip().lower() == gold:
            ok_v2 += 1
        if p3 and p3.strip().lower() == gold:
            ok_v3 += 1
    print(f"[self-test] eval.jsonl ToM (orders 2-5): v2={ok_v2}/{len(tom_rows)} ({100*ok_v2/len(tom_rows):.1f}%) | v3={ok_v3}/{len(tom_rows)} ({100*ok_v3/len(tom_rows):.1f}%)")
    assert ok_v2 == len(tom_rows) and ok_v3 == len(tom_rows), "Failed eval.jsonl gold self-test!"

    # 2. Test on all non-figurative gold traces in data/exp_msn_v4.jsonl (deception, distrust, secret_observe, multi-word!)
    v4_rows = [json.loads(l) for l in (ROOT / "data" / "exp_msn_v4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v4_tom = [r for r in v4_rows if "PRETENCE(" not in r["completion"]]
    ok_v4 = 0
    fails = []
    for i, r in enumerate(v4_tom):
        m_der = re.search(r"DERIVE:\s*(.+?)\s*\[(certain|presumed|possible|negated)\]", r["completion"])
        assert m_der
        gold = m_der.group(1).strip().lower()
        pred, dbg = execute_trace(r["completion"])
        if pred and pred.strip().lower() == gold:
            ok_v4 += 1
        else:
            fails.append((i, gold, pred, dbg))
    print(f"[self-test] exp_msn_v4.jsonl non-figurative (deception/distrust/secret_observe/multiword): {ok_v4}/{len(v4_tom)} ({100*ok_v4/len(v4_tom):.1f}%)")
    if fails:
        print("  Sample fail:", fails[0])
        sys.exit(1)

    # 3. Test v5.1 typed room-vs-container isolation + native thinking tag stripping
    v51_trace = (
        "<think>Draft: ENV WORLD:\n  loc(clay seal, wrong box) [certain]\n</think>\n"
        "TARGET: object=clay seal, type=container\n"
        "ENV WORLD:\n"
        "  in_room(clay seal, supply trailer) [certain]\n"
        "  OBSERVE({Tariq, Helena}, in_room(clay seal, supply trailer)) [certain]\n"
        "  loc(clay seal, khaki canvas satchel) [certain]\n"
        "  OBSERVE({Tariq, Helena}, loc(clay seal, khaki canvas satchel)) [certain]\n"
        "  OVERRIDE in_room(clay seal, cataloging tent) [certain]\n"
        "  OBSERVE({Tariq, Helena}, in_room(clay seal, cataloging tent)) [certain]\n"
        "QUERY: loc(clay seal, ?) IN ENV BEL[Helena]\n"
    )
    p_cont, _ = execute_trace(v51_trace)
    assert p_cont == "khaki canvas satchel", f"Room overwrote container! got {p_cont!r}"
    p_room, _ = execute_trace(v51_trace.replace("QUERY: loc(clay seal, ?)", "QUERY: in_room(clay seal, ?)"))
    assert p_room == "cataloging tent", f"in_room failed! got {p_room!r}"
    print("[self-test] v5.1 typed room-vs-container + thinking stripping: PASSED!")
    print("[self-test] ALL 100.0% PASSED!")


if __name__ == "__main__":
    _self_test()
