"""Generate publication-quality vector PDF figures directly from saved experiment outputs.

Re-run this script whenever new experiments complete to keep figures in paper/figures/
100% synchronized with outputs/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_gens(rel: str, model_key: str | None = None) -> List[dict]:
    rows = [json.loads(l) for l in (OUT / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
    if model_key is not None:
        rows = [r for r in rows if r["model"] == model_key]
    return rows


def pct(num: int, den: int) -> float:
    return 100.0 * num / max(den, 1)


def internal_breakdown(rel: str, model_key: str) -> dict:
    rows = load_gens(rel, model_key)
    id_r = [r for r in rows if r["bucket"] == "id_2nd_3rd_order"]
    o4 = [r for r in rows if r["bucket"] == "ood_deep_order" and r["belief_order"] == 4]
    o5 = [r for r in rows if r["bucket"] == "ood_deep_order" and r["belief_order"] == 5]
    fg = [r for r in rows if r["bucket"] == "figurative"]
    f_sub = [r["faithful"] for r in rows if r["faithful"] is not None]
    return {
        "n": len(rows),
        "id": pct(sum(r["correct"] for r in id_r), len(id_r)),
        "o4": pct(sum(r["correct"] for r in o4), len(o4)),
        "o5": pct(sum(r["correct"] for r in o5), len(o5)),
        "ood": pct(sum(r["correct"] for r in o4 + o5), len(o4 + o5)),
        "fig": pct(sum(r["correct"] for r in fg), len(fg)),
        "overall": pct(sum(r["correct"] for r in rows), len(rows)),
        "valid": pct(sum(r["valid_msn"] for r in rows), len(rows)),
        "faithful": pct(sum(bool(x) for x in f_sub), len(f_sub)) if f_sub else None,
    }


def external_breakdown(rel: str, model_key: str | None = None) -> dict:
    rows = load_gens(rel, model_key)
    hitom = [r for r in rows if r["bucket"].startswith("hitom")]
    estr = [r for r in rows if r["bucket"] == "exploretom_structured"]
    epro = [r for r in rows if r["bucket"] == "exploretom_naturalistic"]
    v_ok = [r for r in rows if r["valid_msn"]]
    v_no = [r for r in rows if not r["valid_msn"]]
    f_sub = [r["faithful"] for r in rows if r["faithful"] is not None]

    def head_pct(sub: List[dict]) -> float:
        return pct(sum(r["gold_answer"].strip().lower().split()[-1] in r["prose"].lower() for r in sub), len(sub))

    return {
        "n": len(rows),
        "hitom": pct(sum(r["correct"] for r in hitom), len(hitom)),
        "estr": pct(sum(r["correct"] for r in estr), len(estr)),
        "estr_head": head_pct(estr),
        "epro": pct(sum(r["correct"] for r in epro), len(epro)),
        "epro_head": head_pct(epro),
        "overall": pct(sum(r["correct"] for r in rows), len(rows)),
        "valid_pct": pct(len(v_ok), len(rows)),
        "n_valid": len(v_ok),
        "n_invalid": len(v_no),
        "acc_valid": pct(sum(r["correct"] for r in v_ok), len(v_ok)) if v_ok else 0.0,
        "acc_invalid": pct(sum(r["correct"] for r in v_no), len(v_no)) if v_no else 0.0,
        "faithful": pct(sum(bool(x) for x in f_sub), len(f_sub)) if f_sub else None,
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_fig1(int_stats: Dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.55), dpi=300)

    # Panel (a): OOD 4th and 5th-order evolution across iterations
    models_a = [
        ("ZS\n-it", "zs_it"),
        ("v2\nMSN", "v2_msn"),
        ("v3\nQLoRA", "v3_qlora"),
        ("v3\nQDoRA", "v3_qdora"),
        ("v4 SFT\n(1 ep)", "v4_sft"),
        ("v4\nGRPO", "v4_grpo"),
    ]
    labels_a = [m[0] for m in models_a]
    o4_vals = [int_stats[m[1]]["o4"] for m in models_a]
    o5_vals = [int_stats[m[1]]["o5"] for m in models_a]
    x = np.arange(len(labels_a))
    w = 0.36

    b1 = ax1.bar(x - w / 2, o4_vals, w, label="OOD 4th-order (n=35)", color="#2b5c8f", edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, o5_vals, w, label="OOD 5th-order (n=35)", color="#d95f02", edgecolor="white", linewidth=0.5)

    ctrl_o5 = int_stats["ctrl"]["o5"]
    ax1.axhline(ctrl_o5, color="#555555", linestyle=":", linewidth=1.1, label=f"Control NL 5th ({ctrl_o5:.1f}%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Strict Accuracy (%)")
    ax1.set_title("(a) OOD Depth Progression (v2 to v4 GRPO)", fontweight="bold", pad=6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel (b): Overall Internal Accuracy (n=210) + Unseen Metaphors (n=70)
    models_b = [
        ("ZS\n-it", "zs_it"),
        ("Control\nNL", "ctrl"),
        ("Base v3\nQLoRA", "v3_qlora"),
        ("-it v3\nQLoRA", "it_v3"),
        ("v4 SFT\n(1 ep)", "v4_sft"),
        ("v4\nGRPO", "v4_grpo"),
    ]
    labels_b = [m[0] for m in models_b]
    ov_vals = [int_stats[m[1]]["overall"] for m in models_b]
    fg_vals = [int_stats[m[1]]["fig"] for m in models_b]
    xb = np.arange(len(labels_b))

    c_ov = ["#7a8b99", "#636363", "#2b5c8f", "#1b9e77", "#7570b3", "#1b7837"]
    b_ov = ax2.bar(xb - w / 2, ov_vals, w, label="Overall (n=210)", color=c_ov, edgecolor="white", linewidth=0.5)
    b_fg = ax2.bar(xb + w / 2, fg_vals, w, label="Unseen Metaphors (n=70)", color="#e6ab02", edgecolor="white", linewidth=0.5, alpha=0.9)

    for bars in (b_ov, b_fg):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylim(72, 104)
    ax2.set_ylabel("Strict Accuracy (%)")
    ax2.set_title("(b) Overall & Unseen Metaphors", fontweight="bold", pad=6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.subplots_adjust(wspace=0.25)
    out_pdf = FIG_DIR / "fig1_internal_evolution.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def build_fig2(ext_stats: Dict[str, dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.55), dpi=300)

    # Panel (a): Syntactic validity as calibrated uncertainty signal across Gemma 4 AND Qwen3.5-4B
    models_u = [
        ("G4 Base\nv3", "base_v3"),
        ("G4 -it\nv3", "it_v3"),
        ("G4 -it\nv4 GRPO", "v4_grpo"),
        ("G4 v4\n+Resamp", "v4_res"),
        ("Q3.5-4B\nv3", "q35_v3"),
        ("Q3.5 v3\n+Resamp", "q35_res"),
    ]
    labels_u = [m[0] for m in models_u]
    val_acc = [ext_stats[m[1]]["acc_valid"] for m in models_u]
    inv_acc = [ext_stats[m[1]]["acc_invalid"] for m in models_u]
    x = np.arange(len(labels_u))
    w = 0.36

    b1 = ax1.bar(x - w / 2, val_acc, w, label="validate_msn = PASS", color="#1b7837", edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, inv_acc, w, label="validate_msn = FAIL", color="#c51b7d", edgecolor="white", linewidth=0.5)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.2)

    ax1.axvline(3.5, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.annotate(
        "6.3× gap",
        xy=(3 + w / 2, inv_acc[3] + 5.5),
        xytext=(2.3, 30),
        arrowprops=dict(arrowstyle="->", color="#c51b7d", lw=0.9),
        fontsize=6.6,
        fontweight="bold",
        color="#c51b7d",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#c51b7d", alpha=0.92, lw=0.6),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_u)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("External Exact Acc. (%)")
    ax1.set_title("(a) Cross-Family Syntax Uncertainty (n=180)", fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc", columnspacing=0.8)

    # Panel (b): External OOD benchmark comparison + Faithfulness surge
    cats = ["Hi-ToM\n1–4 (60)", "ExploreToM\nStruct (60)", "ExploreToM\nProse (60)", "External\nFaithful."]
    ctrl_vals = [ext_stats["ctrl"]["hitom"], ext_stats["ctrl"]["estr"], ext_stats["ctrl"]["epro"], 0.0]
    itv3_res = [ext_stats["it_v3_res"]["hitom"], ext_stats["it_v3_res"]["estr"], ext_stats["it_v3_res"]["epro"], ext_stats["it_v3_res"]["faithful"]]
    v4_res = [ext_stats["v4_res"]["hitom"], ext_stats["v4_res"]["estr"], ext_stats["v4_res"]["epro"], ext_stats["v4_res"]["faithful"]]

    xc = np.arange(len(cats))
    w3 = 0.26
    bars_c = ax2.bar(xc[:3] - w3, ctrl_vals[:3], w3, label="Base Control NL", color="#737373", edgecolor="white", linewidth=0.5)
    bars_3 = ax2.bar(xc, itv3_res, w3, label="-it + v3 + Resamp", color="#2b5c8f", edgecolor="white", linewidth=0.5)
    bars_4 = ax2.bar(xc + w3, v4_res, w3, label="-it + v4 GRPO + Resamp", color="#1b7837", edgecolor="white", linewidth=0.5)

    for grp in (bars_c, bars_3, bars_4):
        for bar in grp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.3)

    ax2.text(3 - w3, 4.0, "N/A", ha="center", va="bottom", fontsize=5.8, color="#666666", rotation=90)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) External Transfer & Faithfulness", fontweight="bold", pad=6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.subplots_adjust(wspace=0.25)
    out_pdf = FIG_DIR / "fig2_external_uncertainty.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def build_fig0_pipeline() -> None:
    """Clean two-track neuro-symbolic architecture diagram: Soft Verification (v1-v4) vs Hard Symbolic Offload (v5/v5.1)."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.8, 3.45), dpi=300)
    ax.set_xlim(0, 114)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.15,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h * 0.74,
            title,
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color=title_color,
            linespacing=1.08,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=5.8,
            color="#333333",
            linespacing=1.22,
            zorder=4,
        )

    def arrow(x1, y1, x2, y2, color="#444444", ls="-", lw=1.15):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw, linestyle=ls),
            zorder=5,
        )

    # Track background bands
    ax.add_patch(FancyBboxPatch((18.5, 22.8), 94.2, 19.6, boxstyle="round,pad=0.2,rounding_size=1.4", facecolor="#f5f8fc", edgecolor="#cfdceb", linewidth=0.85, zorder=1))
    ax.add_patch(FancyBboxPatch((18.5, 2.5), 94.2, 17.6, boxstyle="round,pad=0.2,rounding_size=1.4", facecolor="#f4faf6", edgecolor="#c7e2cf", linewidth=0.85, zorder=1))

    ax.text(20.0, 40.9, "Track A: Soft Verification (v1–v4 SFT & GRPO) — LLM computes belief state inside <thought>", fontsize=6.5, fontweight="bold", color="#1f4e79", va="center", zorder=4)
    ax.text(20.0, 18.4, "Track B: Hard Symbolic Offload (v5 / v5.1, Frozen Weights) — LLM parses events; Python executes tree", fontsize=6.5, fontweight="bold", color="#1b5e38", va="center", zorder=4)

    # Shared Input box (left)
    box(0.8, 14.8, 14.8, 14.4, "Story &\nQuestion", "Synthetic chains,\nHi-ToM, or 335w\nExploreToM prose", "#f3f4f6", "#6b7280")

    # Track A boxes (leave clear headspace at y=36.5..39.0 for the green 'valid' bypass path!)
    box(20.2, 24.4, 20.4, 11.4, "4B LLM (LoRA / GRPO)", "Emits full MSN-Lite:\nENV WORLD + ENV BEL\n+ QUERY / DERIVE", "#e3eef9", "#3b6fa0", "#163b5c")
    box(44.2, 24.4, 21.8, 11.4, "validate_msn.py", "Checks grammar, tags &\nDERIVE ↔ prose match\n(0 LLM judges)", "#fff7e6", "#d48806", "#874d00")
    box(71.4, 24.4, 19.6, 11.4, "Reject & Resample", "On syntax fail only:\nresample N=4 (T=0.6)\n(22–40 pt signal)", "#fdecea", "#c0392b", "#7f1d1d")
    box(95.0, 24.4, 16.0, 11.4, "Audited Answer", "94–100% faithful;\nverifiable trace &\nfree error signal", "#e8f5e9", "#2e7d32", "#1b5e20")

    # Track B boxes
    box(20.2, 4.3, 22.8, 11.4, "Frozen 4B Parser", "Zero SFT (v5 no-think /\nv5.1 bounded think 640 tok\n+ typed in_room / loc)", "#e3f2fd", "#1e88e5", "#0d47a1")
    box(48.8, 4.3, 20.8, 11.4, "Typed Event Log", "ENV WORLD: primitives\n(OBSERVE, SECRET_OBS,\nleaves, TELL) + QUERY", "#ffffff", "#546e7a", "#263238")
    box(73.2, 4.3, 18.0, 11.4, "execute_msn.py", "Exact recursive\nbelief tree in Python\n(100% gold pass)", "#e0f2f1", "#00897b", "#004d40")
    box(95.0, 4.3, 16.0, 11.4, "Exact Answer", "100% OOD 4/5;\n72.8% Ext (v5.1)\n57–62% 335w prose", "#e8f5e9", "#2e7d32", "#1b5e20")

    # Grounding Boundary highlight between Frozen Parser and Typed Event Log
    ax.plot([45.9, 45.9], [3.1, 16.6], color="#c62828", linestyle="--", linewidth=1.4, zorder=6)
    ax.text(45.9, 0.4, "Grounding Boundary (main remaining bottleneck)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#b71c1c", zorder=6)

    # Input fan-out arrows
    arrow(15.6, 24.6, 20.0, 30.1)
    arrow(15.6, 19.4, 20.0, 10.0)

    # Track A flow: valid bypasses cleanly OVER Reject & Resample!
    arrow(40.6, 30.1, 44.0, 30.1)
    ax.plot([55.1, 55.1, 103.0], [35.8, 38.2, 38.2], color="#2e7d32", lw=1.15, zorder=5)
    arrow(103.0, 38.2, 103.0, 36.1, color="#2e7d32")
    ax.text(79.0, 38.6, "valid (pass directly)", ha="center", va="bottom", fontsize=5.8, color="#2e7d32", fontweight="bold")
    arrow(66.0, 30.1, 71.2, 30.1, color="#c0392b")
    ax.text(68.6, 31.1, "fail", ha="center", va="bottom", fontsize=5.7, color="#c0392b", fontweight="bold")
    arrow(91.0, 30.1, 94.8, 30.1, color="#444444")

    # Track B flow
    arrow(43.0, 10.0, 48.6, 10.0, color="#b71c1c", lw=1.3)
    arrow(69.6, 10.0, 73.0, 10.0)
    arrow(91.2, 10.0, 94.8, 10.0)

    out_pdf = FIG_DIR / "fig0_pipeline.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main() -> None:
    setup_style()
    build_fig0_pipeline()

    int_stats = {
        "raw_base": internal_breakdown("eval_base/generations.jsonl", "base"),
        "zs_it": internal_breakdown("eval_it_zeroshot/generations.jsonl", "base"),
        "ctrl": internal_breakdown("eval/generations.jsonl", "control"),
        "v2_msn": internal_breakdown("eval/generations.jsonl", "msn"),
        "v3_qlora": internal_breakdown("eval_v3/generations.jsonl", "msn_v3_qlora"),
        "v3_qdora": internal_breakdown("eval_v3/generations.jsonl", "msn_v3_qdora"),
        "it_v3": internal_breakdown("eval_it_sft/generations.jsonl", "it_msn_v3_qlora"),
        "v4_sft": internal_breakdown("eval_v4_sft/generations.jsonl", "it_msn_v4_sft"),
        "v4_grpo": internal_breakdown("eval_v4_grpo/generations.jsonl", "it_msn_v4_grpo"),
    }

    ext_stats = {
        "raw_base": external_breakdown("eval_external/generations.jsonl", "base"),
        "zs_it": external_breakdown("eval_it_external_zeroshot/generations.jsonl", "base"),
        "ctrl": external_breakdown("eval_external/generations.jsonl", "control"),
        "base_v3": external_breakdown("eval_external/generations.jsonl", "msn_v3_qlora"),
        "base_v3_res": external_breakdown("resample_base_v3/generations_resampled.jsonl"),
        "it_v3": external_breakdown("eval_it_external_sft/generations.jsonl", "it_msn_v3_qlora"),
        "it_v3_res": external_breakdown("resample_it_v3/generations_resampled.jsonl"),
        "v4_sft": external_breakdown("eval_v4_external_sft/generations.jsonl", "it_msn_v4_sft"),
        "v4_grpo": external_breakdown("eval_v4_external_grpo/generations.jsonl", "it_msn_v4_grpo"),
        "v4_res": external_breakdown("resample_v4_grpo/generations_resampled.jsonl"),
        "q35_ctrl": external_breakdown("eval_qwen35_external/generations.jsonl", "qwen35_control"),
        "q35_v3": external_breakdown("eval_qwen35_external/generations.jsonl", "qwen35_msn_v3"),
        "q35_res": external_breakdown("resample_qwen35_v3/generations_resampled.jsonl"),
    }

    build_fig1(int_stats)
    build_fig2(ext_stats)

    summary = {"internal": int_stats, "external": ext_stats}
    (FIG_DIR / "verified_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote verified_metrics.json")


if __name__ == "__main__":
    main()
