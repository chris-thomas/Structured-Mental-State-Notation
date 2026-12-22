"""QLoRA SFT training script for Gemma 4 E4B (MSN-Lite vs Control NL CoT)."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


TEXT_PROJ_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    # Qwen3.5 Gated DeltaNet linear-attention projections (no-op on standard Transformers)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
)
NON_TEXT_KEYWORDS = ("vision", "visual", "audio", "embed_vision", "embed_audio", "multi_modal_projector")


def load_causal_or_vlm(model_id: str, **load_kwargs):
    """Load standard CausalLM or multimodal ConditionalGeneration (e.g. Gemma 4, Qwen3.5)."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except ValueError as e:
        if "Unrecognized configuration class" in str(e) or "AutoModelForCausalLM" in str(e):
            from transformers import AutoModelForImageTextToText

            print(f"[load] Falling back to AutoModelForImageTextToText for {model_id}", flush=True)
            return AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA SFT for Gemma 4 E4B (MSN-Lite vs Control)")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E4B")
    parser.add_argument("--dataset", type=str, required=True, help="Path to training JSONL file")
    parser.add_argument("--eval_dataset", type=str, default=None, help="Optional eval JSONL file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save LoRA adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=-1, help="Override total optimizer steps (e.g. 5 for smoke test)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit QLoRA and train bf16 LoRA (e.g. on G4 96GB)")
    parser.add_argument("--use_dora", action="store_true", help="Enable Weight-Decomposed LoRA (QDoRA when combined with 4-bit)")
    parser.add_argument("--use_chat_template", action="store_true", help="Format prompts with tokenizer.apply_chat_template (for -it models)")
    parser.add_argument("--save_strategy", choices=("no", "epoch"), default="no", help="Checkpoint save strategy (use 'epoch' to keep per-epoch adapters)")
    return parser.parse_args()


def find_text_decoder_lora_targets(model) -> list[str] | str:
    """Target linear projections strictly inside the text decoder (freeze vision/audio encoders)."""
    matched_text = []
    skipped_multimodal = []

    for name, _module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in TEXT_PROJ_NAMES:
            continue
        low = name.lower()
        if any(k in low for k in NON_TEXT_KEYWORDS):
            skipped_multimodal.append(name)
        else:
            matched_text.append(name)

    print(
        f"[lora] Found {len(matched_text)} text-decoder projection modules "
        f"(excluded {len(skipped_multimodal)} vision/audio modules)."
    )
    if skipped_multimodal:
        print(f"[lora] Example excluded module: {skipped_multimodal[0]}")
    if matched_text:
        print(f"[lora] Example targeted module: {matched_text[0]}")
        # If multimodal towers exist with colliding leaf names, pass explicit full module paths
        # so PEFT never attaches LoRA weights to vision/audio encoders.
        if skipped_multimodal:
            return matched_text
    return list(TEXT_PROJ_NAMES)


def render_prompt(prompt: str, tokenizer, use_chat_template: bool) -> str:
    if not use_chat_template:
        return f"User: {prompt}\n\nAssistant:\n"
    msgs = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # Strip leading BOS if present so TRL tokenizer doesn't prepend a duplicate BOS token
    if tokenizer.bos_token and rendered.startswith(tokenizer.bos_token):
        rendered = rendered[len(tokenizer.bos_token) :]
    return rendered


def format_prompt_completion(example, tokenizer, use_chat_template: bool) -> dict[str, str]:
    # TRL SFTTrainer appends eos_token automatically for prompt/completion datasets.
    return {
        "prompt": render_prompt(example["prompt"], tokenizer, use_chat_template),
        "completion": example["completion"],
    }


def format_text(example, tokenizer, use_chat_template: bool) -> dict[str, str]:
    return {
        "text": f"{render_prompt(example['prompt'], tokenizer, use_chat_template)}{example['completion']}{tokenizer.eos_token}"
    }


def main():
    args = parse_args()
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if torch.cuda.is_available():
        print(f"[gpu] {torch.cuda.get_device_name(0)} | bf16={use_bf16} | 4bit={not args.no_4bit}")
    else:
        print("[gpu] WARNING: CUDA not available; running on CPU")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs = {
        "device_map": "auto",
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

    # Freeze all base weights and keep Gemma 4's large Per-Layer Embeddings (PLE) in bf16/fp16.
    # Avoids prepare_model_for_kbit_training()'s default fp32 upcast of embeddings (+8-10 GB VRAM).
    for param in model.parameters():
        param.requires_grad = False

    # Move unused multimodal encoders to CPU during text-only SFT to maximize VRAM headroom on 24 GB GPUs.
    for tower_name in ("vision_tower", "visual", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"):
        parent = getattr(model, "model", model)
        if hasattr(parent, tower_name) and getattr(parent, tower_name) is not None:
            getattr(parent, tower_name).to("cpu")
            print(f"[mem] Offloaded frozen {tower_name} to CPU")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"[mem] Allocated after base load: {torch.cuda.memory_allocated() / (1024**3):.2f} GiB")

    target_modules = find_text_decoder_lora_targets(model)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        use_dora=args.use_dora,
    )
    model = get_peft_model(model, lora_config)
    # Keep trainable LoRA weights (~35M params = ~0.13 GiB) in fp32 for GradScaler (T4 fp16) & bf16 stability
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    model.print_trainable_parameters()

    sft_fields = set(SFTConfig.__dataclass_fields__.keys())
    supports_completion_only = "completion_only_loss" in sft_fields

    raw_train = load_dataset("json", data_files=args.dataset, split="train")
    if supports_completion_only:
        train_ds = raw_train.map(
            lambda x: format_prompt_completion(x, tokenizer, args.use_chat_template),
            remove_columns=raw_train.column_names,
        )
    else:
        train_ds = raw_train.map(
            lambda x: format_text(x, tokenizer, args.use_chat_template),
            remove_columns=raw_train.column_names,
        )

    eval_ds = None
    if args.eval_dataset:
        raw_eval = load_dataset("json", data_files=args.eval_dataset, split="train")
        eval_ds = raw_eval.map(
            (lambda x: format_prompt_completion(x, tokenizer, args.use_chat_template))
            if supports_completion_only
            else (lambda x: format_text(x, tokenizer, args.use_chat_template)),
            remove_columns=raw_eval.column_names,
        )

    eff_batch = max(1, args.batch_size * args.grad_accum)
    est_total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, math.ceil(len(train_ds) / eff_batch) * args.epochs)
    )
    warmup_steps = max(1, int(0.05 * est_total_steps))

    cfg_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=use_bf16,
        fp16=False,  # Gemma 4 uses internal bf16 ops incompatible with fp16 GradScaler; T4 still runs 4-bit + fp16 bnb compute safely without GradScaler.
        logging_steps=1 if args.max_steps > 0 else 5,
        save_strategy=args.save_strategy,
        optim="paged_adamw_8bit" if not args.no_4bit else "adamw_torch",
        seed=args.seed,
        report_to="none",
    )

    if "max_length" in sft_fields:
        cfg_kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in sft_fields:
        cfg_kwargs["max_seq_length"] = args.max_seq_len

    if supports_completion_only:
        cfg_kwargs["completion_only_loss"] = True
    else:
        cfg_kwargs["dataset_text_field"] = "text"

    if eval_ds is not None:
        cfg_kwargs["eval_strategy"] = "epoch" if args.max_steps <= 0 else "no"

    training_args = SFTConfig(**cfg_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.save_strategy == "epoch":
        import shutil

        ckpts = sorted(
            [p for p in out_path.glob("checkpoint-*") if p.is_dir()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
        )
        if ckpts:
            ep1_dir = out_path / "epoch_1"
            ep1_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
                src = ckpts[0] / fname
                if src.exists():
                    shutil.copy2(src, ep1_dir / fname)
            print(f"Copied epoch-1 adapter from {ckpts[0].name} -> {ep1_dir}")

    trainable_params, total_params = model.get_nb_trainable_parameters()
    metrics = {
        "model_id": args.model_id,
        "dataset": args.dataset,
        "num_examples": len(train_ds),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "global_step": train_result.global_step,
        "training_loss": float(train_result.training_loss),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "use_dora": bool(args.use_dora),
        "use_chat_template": bool(args.use_chat_template),
        "completion_only_loss": supports_completion_only,
        "elapsed_sec": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    (out_path / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved adapter + metrics to {args.output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
