"""GRPO RLVR training script for Gemma 4 E4B-it with MSN-Lite v4 verifiable rewards.

Starts from a gentle v4 SFT LoRA adapter (or fresh LoRA if --init_adapter_dir is omitted)
and optimizes a 3-component verifiable composite reward using `trl.GRPOTrainer`:
  1. +0.30 : MSN-Lite schema validity (`schema/validate_msn.py`) [+0.05 partial for closed </thought>]
  2. +0.20 : Scratchpad faithfulness (`DERIVE:` agrees verbatim with final prose after `</thought>`)
  3. +1.00 : Correct final answer (fail-closed on unclosed `</thought>`, -0.20 on literal metaphor trap)

All reward functions are 100% deterministic, fast, and zero-LLM-judge.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, List

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_adapters import (  # noqa: E402
    extract_derived_values,
    extract_prose,
    score_answer,
    score_faithfulness,
)
from schema.validate_msn import validate_trace  # noqa: E402
from train_sft import find_text_decoder_lora_targets, load_causal_or_vlm, render_prompt  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="GRPO RLVR for Gemma 4 E4B-it MSN-Lite v4")
    p.add_argument("--model_id", type=str, default="google/gemma-4-E4B-it")
    p.add_argument("--init_adapter_dir", type=str, default=None, help="SFT LoRA adapter checkpoint to initialize from")
    p.add_argument("--dataset", type=str, default="data/grpo_prompts_v4.jsonl")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=-1, help="Override total optimizer steps (e.g. 5 for smoke test)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=4, help="Per-device batch size (must be divisible by num_generations in TRL)")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--max_prompt_length", type=int, default=640)
    p.add_argument("--max_completion_length", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_chat_template", action="store_true")
    p.add_argument("--no_4bit", action="store_true")
    return p.parse_args()


def _completion_to_str(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(c)


def reward_syntax(completions: List[Any], **kwargs) -> List[float]:
    """+0.30 for strict MSN-Lite schema validity; +0.05 partial credit for closing </thought>."""
    rewards: List[float] = []
    for c in completions:
        text = _completion_to_str(c)
        ok, _ = validate_trace(text)
        if ok:
            rewards.append(0.30)
        elif "<thought>" in text and "</thought>" in text:
            rewards.append(0.05)
        else:
            rewards.append(0.0)
    return rewards


def reward_faithfulness(completions: List[Any], **kwargs) -> List[float]:
    """+0.20 if every DERIVE value matches final prose faithfully (encourages keeping full adjectives)."""
    rewards: List[float] = []
    for c in completions:
        text = _completion_to_str(c)
        prose, closed = extract_prose(text, require_closed_thought=True)
        if not closed or not prose:
            rewards.append(0.0)
            continue
        faithful = score_faithfulness(text, prose)
        if not faithful:
            rewards.append(0.0)
            continue
        # Extra check: if DERIVE is a multi-word location, verify full phrase appears in prose (not stripped)
        derived = extract_derived_values(text)
        low_prose = prose.lower()
        exact_all = True
        for val in derived:
            if "(" not in val:
                v_clean = val.strip().lower()
                if v_clean and v_clean not in low_prose and v_clean.replace("_", " ") not in low_prose:
                    exact_all = False
                    break
        rewards.append(0.20 if exact_all else 0.10)
    return rewards


def reward_accuracy(
    completions: List[Any],
    gold_answer: List[str],
    expected_keyword_groups: List[Any],
    literal_traps: List[Any],
    **kwargs,
) -> List[float]:
    """+1.00 for exact correct answer after closed </thought>, -0.20 for literal metaphor trap."""
    rewards: List[float] = []
    for c, gold, groups, traps in zip(completions, gold_answer, expected_keyword_groups, literal_traps):
        text = _completion_to_str(c)
        prose, closed = extract_prose(text, require_closed_thought=True)
        if not closed or not prose:
            rewards.append(0.0)
            continue
        row = {
            "gold_answer": gold,
            "expected_keyword_groups": groups,
            "literal_traps": traps,
        }
        correct, hit_trap = score_answer(prose, row)
        if hit_trap:
            rewards.append(-0.20)
        elif correct:
            rewards.append(1.00)
        else:
            rewards.append(0.0)
    return rewards


def main() -> None:
    args = parse_args()
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(
            f"[grpo:gpu] {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | bf16={use_bf16} | 4bit={not args.no_4bit}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Keep all submodules on cuda:0 (NO CPU vision/audio offload) because GRPO calls model.generate().
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    load_kwargs = {
        "device_map": device_map,
        "dtype": compute_dtype,
        "token": hf_token,
    }
    if not args.no_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = load_causal_or_vlm(args.model_id, **load_kwargs)
    model.config.use_cache = False

    for param in model.parameters():
        param.requires_grad = False

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.init_adapter_dir and Path(args.init_adapter_dir).exists():
        print(f"[grpo] Initializing policy LoRA from SFT adapter: {args.init_adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter_dir, is_trainable=True)
    else:
        print("[grpo] Initializing fresh text-decoder LoRA adapter", flush=True)
        target_modules = find_text_decoder_lora_targets(model)
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    model.print_trainable_parameters()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"[grpo:mem] Allocated after model+adapter load: {torch.cuda.memory_allocated() / (1024**3):.2f} GiB", flush=True)

    raw_rows = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted = []
    for r in raw_rows:
        formatted.append(
            {
                "prompt": render_prompt(r["prompt"], tokenizer, args.use_chat_template),
                "gold_answer": r["gold_answer"],
                "expected_keyword_groups": r.get("expected_keyword_groups", [[r["gold_answer"]]]),
                "literal_traps": r.get("literal_traps", []),
            }
        )
    train_ds = Dataset.from_list(formatted)
    print(f"[grpo] Loaded {len(train_ds)} RLVR prompts from {args.dataset}", flush=True)

    grpo_fields = set(GRPOConfig.__dataclass_fields__.keys())
    print(f"[grpo] TRL GRPOConfig fields sample: has_beta={'beta' in grpo_fields}, has_gen_bs={'generation_batch_size' in grpo_fields}", flush=True)

    cfg_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=3 if args.max_steps > 0 else 10,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        bf16=use_bf16,
        fp16=False,
        logging_steps=1,
        save_strategy="no",
        optim="paged_adamw_8bit" if not args.no_4bit else "adamw_torch",
        seed=args.seed,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if "max_prompt_length" in grpo_fields:
        cfg_kwargs["max_prompt_length"] = args.max_prompt_length
    if "beta" in grpo_fields:
        cfg_kwargs["beta"] = args.beta
    if "generation_batch_size" in grpo_fields:
        # Ensure generation_batch_size is divisible by num_generations
        cfg_kwargs["generation_batch_size"] = max(args.batch_size, args.num_generations)
    if "log_completions" in grpo_fields:
        cfg_kwargs["log_completions"] = False
    if "use_vllm" in grpo_fields:
        cfg_kwargs["use_vllm"] = False

    # Filter strictly to fields accepted by installed TRL GRPOConfig
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in grpo_fields}
    training_args = GRPOConfig(**cfg_kwargs)

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs = dict(
        model=model,
        reward_funcs=[reward_syntax, reward_faithfulness, reward_accuracy],
        args=training_args,
        train_dataset=train_ds,
    )
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    train_result = trainer.train()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    metrics = {
        "model_id": args.model_id,
        "init_adapter_dir": args.init_adapter_dir,
        "dataset": args.dataset,
        "num_prompts": len(train_ds),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "num_generations": args.num_generations,
        "beta": args.beta,
        "global_step": train_result.global_step,
        "train_loss": getattr(train_result, "training_loss", None),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "log_history_tail": trainer.state.log_history[-10:],
    }
    (out_path / "grpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[grpo:done] Saved GRPO adapter to {args.output_dir} in {metrics['elapsed_sec']}s | peak VRAM: {metrics['peak_vram_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
