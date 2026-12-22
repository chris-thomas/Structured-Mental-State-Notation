"""Headless Google Colab runner for the Gemma 4 E4B (MSN-Lite vs Control) experiment.

Powered by AnswerDotAI/fastcolab. Uses a local Python >=3.11 venv (.venv).

Authentication (in priority order):
  1. --token-path <path> or FASTCOLAB_TOKEN_PATH: OAuth authorized-user JSON file
  2. --account <email> or FASTCOLAB_ACCOUNT: gclientid token (`gclientid-auth <email> --preset colab`)
  3. --adc: Google Cloud Application Default Credentials (`gcloud auth application-default login ...`)

Examples:
  .venv\\Scripts\\python.exe colab_runner.py usage
  .venv\\Scripts\\python.exe colab_runner.py ping --hw cpu
  .venv\\Scripts\\python.exe colab_runner.py ping --hw l4
  .venv\\Scripts\\python.exe colab_runner.py smoke --hw l4
  .venv\\Scripts\\python.exe colab_runner.py train --hw l4 --run both
  .venv\\Scripts\\python.exe colab_runner.py stop-all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from fastcolab import Colab, outs_text
import fastcolab.envs  # noqa: F401 - patches rt.install, venv helpers
import fastcolab.extras  # noqa: F401 - patches c.usage, c.stop_all, rt.sh, rt.sys_info, upload_dir/download_dir

ROOT = Path(__file__).resolve().parent
REMOTE_WORK = "/content/work"
UPLOAD_EXCLUDES = (
    ".git",
    "__pycache__",
    ".venv",
    ".tools",
    ".ipynb_checkpoints",
    "node_modules",
    ".DS_Store",
    "*.pyc",
    "outputs",
    "logs",
)


async def connect_colab(args: argparse.Namespace) -> Colab:
    token_path = args.token_path or os.environ.get("FASTCOLAB_TOKEN_PATH")
    account = args.account or os.environ.get("FASTCOLAB_ACCOUNT")
    use_drive = not args.no_drive and not args.adc

    if args.adc:
        import google.auth

        creds, project = google.auth.default(
            scopes=[
                "openid",
                "https://www.googleapis.com/auth/cloud-platform",
                "https://www.googleapis.com/auth/userinfo.email",
                "https://www.googleapis.com/auth/colaboratory",
            ]
        )
        print(f"[auth] Using gcloud ADC (quota project: {project or getattr(creds, 'quota_project_id', 'unset')})")
        return await Colab.connect(creds=creds, drive=False)

    if token_path:
        print(f"[auth] Using token file: {token_path}")
        return await Colab.connect(token_path=token_path, drive=use_drive)

    if account:
        print(f"[auth] Using gclientid account: {account}")
        return await Colab.connect(account=account, drive=use_drive)

    raise SystemExit(
        "No Colab credentials configured.\n"
        "Set FASTCOLAB_ACCOUNT=<email> (after running `.venv\\Scripts\\gclientid` and "
        "`.venv\\Scripts\\gclientid-auth <email> --preset colab`), pass `--account <email>`, "
        "or pass `--adc` after `gcloud auth application-default login`."
    )


def _launch_subprocess_code(cmd: list[str], cwd: str, env_overrides: dict[str, str]) -> str:
    """Generate small Python driver code for `rt.launch()` that streams a subprocess unbuffered."""
    return f"""
import os, subprocess, sys
env = dict(os.environ)
env.update({env_overrides!r})
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
print("Running:", {cmd!r}, flush=True)
proc = subprocess.Popen(
    {cmd!r},
    cwd={cwd!r},
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
print(f"\\n[exit_code={{rc}}]", flush=True)
sys.exit(rc)
"""


async def cmd_usage(args: argparse.Namespace) -> None:
    c = await connect_colab(args)
    tier = await c.subscription()
    print(f"Subscription tier : {tier or 'unknown'}")
    try:
        u = await c.usage()
        print(f"Compute balance   : {u.balance:.2f} units")
        print(f"Current burn rate : {u.rate_hourly:.2f} units/hr ({u.assignments_count} active)")
        print(f"Eligible GPUs     : {', '.join(u.eligible_gpus) or 'none'}")
        print(f"Eligible TPUs     : {', '.join(u.eligible_tpus) or 'none'}")
    except PermissionError as e:
        print(f"[warn] Could not read live balance: {e}")

    specs = await c.specs()
    print(f"Eligible specs    : {[(s.variant, s.accelerator, s.shape) for s in specs]}")

    rts = await c.runtimes()
    if not rts:
        print("Active runtimes   : none")
    else:
        print(f"Active runtimes ({len(rts)}):")
        for rt in rts:
            print(f"  - {rt}")


async def cmd_stop_all(args: argparse.Namespace) -> None:
    c = await connect_colab(args)
    stopped = await c.stop_all(dry_run=args.dry_run)
    label = "Would stop" if args.dry_run else "Stopped"
    print(f"{label} {len(stopped)} runtime(s): {list(stopped)}")


async def start_with_fallback(c: Colab, hw_arg: str, rounds: int = 3, retry_wait: float = 20.0):
    """Try comma-separated hardware aliases in order (e.g. 'l4,g4,a100'), retrying on NO_RUNTIMES."""
    candidates = [h.strip() for h in hw_arg.split(",") if h.strip()]
    last_err = None
    for rnd in range(1, rounds + 1):
        for hw in candidates:
            print(f"[colab] Starting runtime hw={hw!r} (round {rnd}/{rounds}) ...", flush=True)
            try:
                return await c.start(hw)
            except RuntimeError as e:
                if "NO_RUNTIMES" in str(e):
                    last_err = e
                    print(f"[colab] hw={hw!r} currently unavailable (NO_RUNTIMES)...", flush=True)
                    continue
                raise
        if rnd < rounds:
            print(f"[colab] All candidates busy; waiting {retry_wait:.0f}s before round {rnd + 1}/{rounds}...", flush=True)
            await asyncio.sleep(retry_wait)
    raise last_err


async def cmd_ping(args: argparse.Namespace) -> None:
    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        outs = await rt.exec(
            "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), "
            "'| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', "
            "'| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
        )
        print(outs_text(outs).strip())
    print("[colab] Runtime deleted cleanly.")


async def _prepare_runtime(rt, reqs_path: Path) -> None:
    print(f"[sync] Uploading workspace from {ROOT} -> {REMOTE_WORK} ...", flush=True)
    for attempt in range(1, 4):
        try:
            await rt.upload_dir(ROOT, REMOTE_WORK, exclude=UPLOAD_EXCLUDES, clear=True)
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"[sync] Retry {attempt}/3 for upload_dir ({type(e).__name__})...", flush=True)
            await asyncio.sleep(5.0)
    print(f"[deps] Installing {reqs_path.name} via uv on Colab ...", flush=True)
    out = await rt.install(reqs=reqs_path, timeout=600)
    if out.strip():
        print(out.strip())


async def _run_remote_job(rt, name: str, cmd: list[str], env_overrides: dict[str, str], poll: float = 5.0) -> int:
    remote_log = f"content/logs/{name}.log"
    remote_exit = f"content/logs/{name}.exit"
    code = _launch_subprocess_code(cmd, REMOTE_WORK, env_overrides)
    print(f"\n[job:{name}] Launching detached job (log=/{remote_log}) ...", flush=True)
    for attempt in range(1, 4):
        try:
            job = await rt.launch(code, log=remote_log, exit_file=remote_exit)
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"[job:{name}] Transient launch error ({type(e).__name__}, retry {attempt}/3)...", flush=True)
            await asyncio.sleep(5.0)

    # Resilient poll loop: tolerate transient proxy ReadTimeouts / network blips during heavy model I/O
    consecutive_errors = 0
    while True:
        try:
            chunk = await job.tail()
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
            st, rc = await job.status()
            consecutive_errors = 0
            if rc is not None:
                rem = await job.tail()
                if rem:
                    sys.stdout.write(rem)
                    sys.stdout.flush()
                break
            if st == "idle":
                # Give the remote wrapper a brief moment to finish writing its exit file
                await asyncio.sleep(1.0)
                st, rc = await job.status()
                if rc is not None:
                    rem = await job.tail()
                    if rem:
                        sys.stdout.write(rem)
                        sys.stdout.flush()
                    break
            if st in ("gone", "idle"):
                raise RuntimeError(f"Detached job kernel ended in state {st!r} without writing {job.exit_file}")
        except Exception as e:
            etype = type(e).__name__
            emsg = str(e)
            transient = (
                any(k in etype for k in ("Timeout", "Connect", "Transport", "RemoteProtocol", "Network"))
                or any(code in emsg for code in ("HTTP 502", "HTTP 503", "HTTP 504", "HTTP 429", "502", "503", "504"))
            )
            if transient and consecutive_errors < 12:
                consecutive_errors += 1
                print(f"\n[job:{name}] Transient poll error ({etype}: {emsg[:80]}, retry {consecutive_errors}/12)...", flush=True)
                await asyncio.sleep(min(15.0, poll * consecutive_errors))
                continue
            raise
        await asyncio.sleep(poll)

    local_log = ROOT / "logs" / f"{name}.log"
    try:
        await rt.download(remote_log, local_log)
        print(f"[job:{name}] Saved log to {local_log}")
    except Exception as e:
        print(f"[job:{name}] Warning: failed to download log: {e}")
    return rc


async def cmd_smoke(args: argparse.Namespace) -> None:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B.")

    dataset_rel = args.dataset
    if not (ROOT / dataset_rel).exists():
        raise SystemExit(f"Dataset not found locally: {ROOT / dataset_rel}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw) as rt:
        print(f"[colab] Started {rt}")
        print(json.dumps(dict(await rt.sys_info()), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")
        cmd = [
            "python3",
            "-u",
            "train_sft.py",
            "--model_id",
            args.model_id,
            "--dataset",
            dataset_rel,
            "--output_dir",
            "outputs/smoke-test",
            "--epochs",
            "1",
            "--batch_size",
            str(args.batch_size),
            "--grad_accum",
            str(args.grad_accum),
        ]
        if args.max_steps:
            cmd += ["--max_steps", str(args.max_steps)]
        if args.use_dora:
            cmd.append("--use_dora")
        if args.use_chat_template:
            cmd.append("--use_chat_template")
        rc = await _run_remote_job(rt, "smoke", cmd, {"HF_TOKEN": hf_token}, poll=3.0)
        if rc != 0:
            raise SystemExit(f"Smoke test failed with exit code {rc}")
    print("[colab] Smoke test passed and runtime deleted cleanly.")


async def cmd_train(args: argparse.Namespace) -> None:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B.")

    runs: list[tuple[str, str, str]] = []
    if args.run in ("control", "both"):
        runs.append(("control", args.control_dataset, "outputs/gemma4-e4b-control"))
    if args.run in ("msn", "both"):
        runs.append(("msn", args.msn_dataset, "outputs/gemma4-e4b-msn"))

    for _, ds_rel, _ in runs:
        if not (ROOT / ds_rel).exists():
            raise SystemExit(f"Dataset not found locally: {ROOT / ds_rel}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        # Auto-tune micro-batch, grad_accum (keeping eff_batch=16), and eval batch to GPU VRAM.
        # Keep 4-bit NF4 QLoRA consistent across runs for a fair A/B comparison and to avoid Colab's torchao version clash.
        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        no_4bit = False
        if args.auto_tune and vram_gb >= 75:
            batch_size, grad_accum, eval_bs = 8, 2, 32
        elif args.auto_tune and vram_gb >= 38:
            batch_size, grad_accum, eval_bs = 4, 4, 24
        elif args.auto_tune and vram_gb >= 20:
            batch_size, grad_accum, eval_bs = 2, 8, 16
        elif args.auto_tune:
            batch_size, grad_accum, eval_bs = 1, 16, 8
        else:
            batch_size, grad_accum, eval_bs = args.batch_size, args.grad_accum, 8

        print(
            f"[tune] vram={vram_gb:.1f}GB -> batch_size={batch_size}, grad_accum={grad_accum} "
            f"(eff={batch_size * grad_accum}), no_4bit={no_4bit}, eval_batch_size={eval_bs}",
            flush=True,
        )

        for run_name, ds_rel, out_rel in runs:
            cmd = [
                "python3",
                "-u",
                "train_sft.py",
                "--model_id",
                args.model_id,
                "--dataset",
                ds_rel,
                "--output_dir",
                out_rel,
                "--epochs",
                str(args.epochs),
                "--lr",
                str(args.lr),
                "--batch_size",
                str(batch_size),
                "--grad_accum",
                str(grad_accum),
                "--max_seq_len",
                str(args.max_seq_len),
            ]
            if no_4bit:
                cmd.append("--no_4bit")
            if args.use_dora:
                cmd.append("--use_dora")
            rc = await _run_remote_job(rt, f"train_{run_name}", cmd, {"HF_TOKEN": hf_token}, poll=5.0)
            if rc != 0:
                raise SystemExit(f"Training run {run_name!r} failed with exit code {rc}")

            local_out = ROOT / out_rel
            print(f"[sync] Downloading {REMOTE_WORK}/{out_rel} -> {local_out} ...")
            await rt.download_dir(f"{REMOTE_WORK}/{out_rel}", local_out, exclude=("checkpoint-*",))

            if args.drive_folder:
                try:
                    archive = f"/tmp/{run_name}_adapter.tar.gz"
                    await rt.sh(f"tar --exclude='checkpoint-*' -czf {archive} -C {REMOTE_WORK}/{out_rel} .")
                    await rt.to_drive(archive, args.drive_folder, name=f"gemma4-e4b-{run_name}.tar.gz")
                    print(f"[drive] Backed up gemma4-e4b-{run_name}.tar.gz -> Drive:{args.drive_folder}")
                except Exception as e:
                    print(f"[drive] Warning: optional Drive backup failed ({e}); local adapter already saved.")

        if args.eval:
            eval_script = ROOT / "eval_adapters.py"
            if not eval_script.exists():
                print("[warn] --eval requested, but eval_adapters.py does not exist yet; skipping.")
            else:
                # Ensure any previously trained local adapter (e.g. control when running --run msn --eval)
                # is present on the remote VM before evaluation.
                for prev_rel in ("outputs/gemma4-e4b-control", "outputs/gemma4-e4b-msn"):
                    local_prev = ROOT / prev_rel
                    if local_prev.is_dir() and (local_prev / "adapter_config.json").exists():
                        already_ran = any(out_rel == prev_rel for _, _, out_rel in runs)
                        if not already_ran:
                            print(f"[sync] Uploading existing local adapter {local_prev} -> {REMOTE_WORK}/{prev_rel} ...")
                            await rt.upload_dir(local_prev, f"{REMOTE_WORK}/{prev_rel}", exclude=("checkpoint-*",))

                eval_cmd = [
                    "python3",
                    "-u",
                    "eval_adapters.py",
                    "--model_id",
                    args.model_id,
                    "--batch_size",
                    str(eval_bs),
                ]
                if no_4bit:
                    eval_cmd.append("--no_4bit")
                rc = await _run_remote_job(rt, "eval", eval_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"Evaluation failed with exit code {rc}")
                await rt.download_dir(f"{REMOTE_WORK}/outputs/eval", ROOT / "outputs" / "eval")

    print("[colab] All runs finished and runtime deleted cleanly.")


async def _upload_adapter_weights(rt, local_dir: Path, remote_dir: str, chunk_mb: int = 4) -> None:
    """Upload only the minimal PEFT adapter files using a generous 120s per-chunk HTTP timeout."""
    import base64
    from urllib.parse import quote
    from jupyasyncclient.http import http_client

    needed = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
    rdir = remote_dir.lstrip("/")
    chunk_size = chunk_mb * 1024 * 1024
    await rt.sh(["mkdir", "-p", remote_dir])

    for fname in needed:
        p = local_dir / fname
        if not p.exists():
            continue
        rpath = f"{rdir}/{fname}"
        data = p.read_bytes()
        size_mb = len(data) / (1024 * 1024)
        n = max(1, (len(data) + chunk_size - 1) // chunk_size)
        print(f"[sync] Uploading {p.relative_to(ROOT)} ({size_mb:.1f} MB, {n} chunk(s), 120s timeout) ...", flush=True)
        qpath = quote(rpath, safe="/")
        async with http_client(rt.url, headers=rt.headers, timeout=120.0) as hc:
            for i in range(n):
                piece = base64.b64encode(data[i * chunk_size : (i + 1) * chunk_size]).decode("ascii")
                payload = {"type": "file", "format": "base64", "content": piece}
                if n > 1:
                    payload["chunk"] = -1 if i == n - 1 else i + 1
                for attempt in range(1, 4):
                    try:
                        resp = await hc.put(f"/api/contents/{qpath}", json=payload)
                        if resp.status_code >= 400:
                            raise RuntimeError(f"PUT /api/contents/{qpath} chunk {i+1}/{n} -> HTTP {resp.status_code}: {resp.text[:200]}")
                        break
                    except Exception as e:
                        if attempt == 3:
                            raise
                        print(f"[sync] Retry {attempt}/3 on {fname} chunk {i+1}/{n} ({type(e).__name__})...", flush=True)
                        await asyncio.sleep(3.0)


async def cmd_eval(args: argparse.Namespace) -> None:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B.")

    adapters = [
        ("control", ROOT / "outputs" / "gemma4-e4b-control", f"{REMOTE_WORK}/outputs/gemma4-e4b-control"),
        ("msn", ROOT / "outputs" / "gemma4-e4b-msn", f"{REMOTE_WORK}/outputs/gemma4-e4b-msn"),
    ]
    found = [(name, ldir, rdir) for name, ldir, rdir in adapters if (ldir / "adapter_config.json").exists()]
    if not found:
        raise SystemExit("No trained adapters found locally under outputs/gemma4-e4b-{control,msn}.")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        for _name, ldir, rdir in found:
            await _upload_adapter_weights(rt, ldir, rdir)

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        eval_bs = args.batch_size or (32 if vram_gb >= 75 else (24 if vram_gb >= 38 else (16 if vram_gb >= 20 else 8)))
        eval_cmd = [
            "python3",
            "-u",
            "eval_adapters.py",
            "--model_id",
            args.model_id,
            "--batch_size",
            str(eval_bs),
        ]
        if args.include_base:
            eval_cmd.append("--include_base")
        if args.limit > 0:
            eval_cmd += ["--limit", str(args.limit)]

        rc = await _run_remote_job(rt, "eval", eval_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Evaluation failed with exit code {rc}")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval", ROOT / "outputs" / "eval")

    print("[colab] Evaluation finished, results downloaded, and runtime deleted cleanly.")


async def cmd_v3_ablation(args: argparse.Namespace) -> None:
    """Train Hybrid MSN-Lite v3 with QLoRA AND QDoRA on one warm VM, then run strict 210-example eval on both."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B.")

    ds_rel = args.dataset
    if not (ROOT / ds_rel).exists():
        raise SystemExit(f"Dataset not found locally: {ROOT / ds_rel}")

    runs = [
        ("msn_v3_qlora", False, "outputs/gemma4-e4b-msn-v3-qlora"),
        ("msn_v3_qdora", True, "outputs/gemma4-e4b-msn-v3-qdora"),
    ]

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            batch_size, grad_accum, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            batch_size, grad_accum, eval_bs = 4, 4, 24
        elif vram_gb >= 20:
            batch_size, grad_accum, eval_bs = 2, 8, 16
        else:
            batch_size, grad_accum, eval_bs = 1, 16, 8

        print(
            f"[tune] vram={vram_gb:.1f}GB -> batch_size={batch_size}, grad_accum={grad_accum} "
            f"(eff={batch_size * grad_accum}), eval_batch_size={eval_bs}",
            flush=True,
        )

        for run_name, use_dora, out_rel in runs:
            cmd = [
                "python3",
                "-u",
                "train_sft.py",
                "--model_id",
                args.model_id,
                "--dataset",
                ds_rel,
                "--output_dir",
                out_rel,
                "--epochs",
                str(args.epochs),
                "--lr",
                str(args.lr),
                "--batch_size",
                str(batch_size),
                "--grad_accum",
                str(grad_accum),
                "--max_seq_len",
                str(args.max_seq_len),
            ]
            if use_dora:
                cmd.append("--use_dora")
            rc = await _run_remote_job(rt, f"train_{run_name}", cmd, {"HF_TOKEN": hf_token}, poll=5.0)
            if rc != 0:
                raise SystemExit(f"Training run {run_name!r} failed with exit code {rc}")

            local_out = ROOT / out_rel
            print(f"[sync] Downloading {REMOTE_WORK}/{out_rel} -> {local_out} ...", flush=True)
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(f"{REMOTE_WORK}/{out_rel}", local_out, exclude=("checkpoint-*",))
                    break
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {out_rel} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        eval_cmd = [
            "python3",
            "-u",
            "eval_adapters.py",
            "--model_id",
            args.model_id,
            "--batch_size",
            str(eval_bs),
            "--out_dir",
            "outputs/eval_v3",
            "--adapters",
            "msn_v3_qlora=outputs/gemma4-e4b-msn-v3-qlora",
            "msn_v3_qdora=outputs/gemma4-e4b-msn-v3-qdora",
        ]
        rc = await _run_remote_job(rt, "eval_v3", eval_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"v3 Evaluation failed with exit code {rc}")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval_v3", ROOT / "outputs" / "eval_v3")

    print("[colab] v3 QLoRA vs QDoRA ablation finished, results downloaded, and runtime deleted cleanly.")


async def cmd_stress_test(args: argparse.Namespace) -> None:
    """Run (A) raw Base model on data/eval.jsonl and (B) Base + Control + v3 Hybrid QLoRA on data/eval_external.jsonl."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B.")

    ext_path = ROOT / "data" / "eval_external.jsonl"
    if not ext_path.exists():
        raise SystemExit(f"Missing {ext_path}; run `python data/build_external_eval.py` first.")

    adapters = [
        ("control", ROOT / "outputs" / "gemma4-e4b-control", f"{REMOTE_WORK}/outputs/gemma4-e4b-control"),
        ("msn_v3_qlora", ROOT / "outputs" / "gemma4-e4b-msn-v3-qlora", f"{REMOTE_WORK}/outputs/gemma4-e4b-msn-v3-qlora"),
    ]
    for name, ldir, _ in adapters:
        if not (ldir / "adapter_config.json").exists():
            raise SystemExit(f"Missing trained adapter {name} at {ldir}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        for _name, ldir, rdir in adapters:
            await _upload_adapter_weights(rt, ldir, rdir)

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        eval_bs = args.batch_size or (32 if vram_gb >= 75 else (24 if vram_gb >= 38 else (16 if vram_gb >= 20 else 8)))

        # Part A: Raw Base model on our 210-row eval.jsonl (for complete pre-SFT baseline)
        base_cmd = [
            "python3",
            "-u",
            "eval_adapters.py",
            "--model_id",
            args.model_id,
            "--eval_file",
            "data/eval.jsonl",
            "--out_dir",
            "outputs/eval_base",
            "--batch_size",
            str(eval_bs),
            "--max_new_tokens",
            "512",
            "--include_base",
            "--adapters",
        ]
        rc = await _run_remote_job(rt, "eval_base", base_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Base eval failed with exit code {rc}")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval_base", ROOT / "outputs" / "eval_base")

        # Part B: Base + Control + v3 Hybrid MSN-Lite QLoRA on external Hi-ToM + ExploreToM
        ext_cmd = [
            "python3",
            "-u",
            "eval_adapters.py",
            "--model_id",
            args.model_id,
            "--eval_file",
            "data/eval_external.jsonl",
            "--out_dir",
            "outputs/eval_external",
            "--batch_size",
            str(eval_bs),
            "--max_new_tokens",
            "1024",
            "--include_base",
            "--adapters",
            "control=outputs/gemma4-e4b-control",
            "msn_v3_qlora=outputs/gemma4-e4b-msn-v3-qlora",
        ]
        rc = await _run_remote_job(rt, "eval_external", ext_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"External eval failed with exit code {rc}")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval_external", ROOT / "outputs" / "eval_external")

    print("[colab] Reality stress-test finished, results downloaded, and runtime deleted cleanly.")


async def cmd_it_experiment(args: argparse.Namespace) -> None:
    """Zero-shot google/gemma-4-E4B-it baseline + QLoRA Hybrid MSN-Lite v3 fine-tune + internal & external eval on one VM."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B-it.")

    for rel in (args.dataset, "data/eval.jsonl", "data/eval_external.jsonl"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            batch_size, grad_accum, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            batch_size, grad_accum, eval_bs = 4, 4, 24
        elif vram_gb >= 20:
            batch_size, grad_accum, eval_bs = 2, 8, 16
        else:
            batch_size, grad_accum, eval_bs = 1, 16, 8

        print(
            f"[tune] vram={vram_gb:.1f}GB -> batch_size={batch_size}, grad_accum={grad_accum}, eval_batch_size={eval_bs}",
            flush=True,
        )

        # 1. Zero-shot gemma-4-E4B-it on our 210-row eval.jsonl
        zs_int_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", args.model_id,
            "--eval_file", "data/eval.jsonl",
            "--out_dir", "outputs/eval_it_zeroshot",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "512",
            "--use_chat_template",
            "--include_base",
            "--adapters",
        ]
        rc = await _run_remote_job(rt, "eval_it_zeroshot", zs_int_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Zero-shot -it internal eval failed (rc={rc})")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval_it_zeroshot", ROOT / "outputs" / "eval_it_zeroshot")

        # 2. Zero-shot gemma-4-E4B-it on 180-row Hi-ToM + ExploreToM
        zs_ext_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", args.model_id,
            "--eval_file", "data/eval_external.jsonl",
            "--out_dir", "outputs/eval_it_external_zeroshot",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "512",
            "--use_chat_template",
            "--include_base",
            "--adapters",
        ]
        rc = await _run_remote_job(rt, "eval_it_ext_zeroshot", zs_ext_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Zero-shot -it external eval failed (rc={rc})")
        await rt.download_dir(
            f"{REMOTE_WORK}/outputs/eval_it_external_zeroshot", ROOT / "outputs" / "eval_it_external_zeroshot"
        )

        # 3. Fine-tune gemma-4-E4B-it with Hybrid MSN-Lite v3 QLoRA (3 epochs)
        out_rel = "outputs/gemma4-e4b-it-msn-v3-qlora"
        train_cmd = [
            "python3", "-u", "train_sft.py",
            "--model_id", args.model_id,
            "--dataset", args.dataset,
            "--output_dir", out_rel,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch_size", str(batch_size),
            "--grad_accum", str(grad_accum),
            "--max_seq_len", str(args.max_seq_len),
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "train_it_msn_v3", train_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"gemma-4-E4B-it SFT failed (rc={rc})")
        for attempt in range(1, 4):
            try:
                await rt.download_dir(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel, exclude=("checkpoint-*",))
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"[sync] Retry {attempt}/3 downloading {out_rel} ({type(e).__name__})...", flush=True)
                await asyncio.sleep(5.0)

        # 4. Eval fine-tuned gemma-4-E4B-it + Hybrid MSN-Lite v3 on 210-row eval.jsonl
        sft_int_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", args.model_id,
            "--eval_file", "data/eval.jsonl",
            "--out_dir", "outputs/eval_it_sft",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "1024",
            "--use_chat_template",
            "--adapters", f"it_msn_v3_qlora={out_rel}",
        ]
        rc = await _run_remote_job(rt, "eval_it_sft", sft_int_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"SFT -it internal eval failed (rc={rc})")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/eval_it_sft", ROOT / "outputs" / "eval_it_sft")

        # 5. Eval fine-tuned gemma-4-E4B-it + Hybrid MSN-Lite v3 on 180-row Hi-ToM + ExploreToM
        sft_ext_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", args.model_id,
            "--eval_file", "data/eval_external.jsonl",
            "--out_dir", "outputs/eval_it_external_sft",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "1024",
            "--use_chat_template",
            "--adapters", f"it_msn_v3_qlora={out_rel}",
        ]
        rc = await _run_remote_job(rt, "eval_it_ext_sft", sft_ext_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"SFT -it external eval failed (rc={rc})")
        await rt.download_dir(
            f"{REMOTE_WORK}/outputs/eval_it_external_sft", ROOT / "outputs" / "eval_it_external_sft"
        )

    print("[colab] gemma-4-E4B-it zero-shot + SFT experiment finished and runtime deleted cleanly.")


async def cmd_resample_eval(args: argparse.Namespace) -> None:
    """Run Reject-and-Resample (N=4, T=0.6) on failed-syntax external rows for Base-v3 and/or -it-v3 adapters."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    jobs = [
        (
            "resample_base_v3",
            "google/gemma-4-E4B",
            ROOT / "outputs" / "gemma4-e4b-msn-v3-qlora",
            f"{REMOTE_WORK}/outputs/gemma4-e4b-msn-v3-qlora",
            ROOT / "outputs" / "eval_external" / "generations.jsonl",
            "content/work/inputs/base_v3_gens.jsonl",
            "msn_v3_qlora",
            "outputs/resample_base_v3",
            False,
        ),
        (
            "resample_it_v3",
            "google/gemma-4-E4B-it",
            ROOT / "outputs" / "gemma4-e4b-it-msn-v3-qlora",
            f"{REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v3-qlora",
            ROOT / "outputs" / "eval_it_external_sft" / "generations.jsonl",
            "content/work/inputs/it_v3_gens.jsonl",
            "it_msn_v3_qlora",
            "outputs/resample_it_v3",
            True,
        ),
    ]
    if args.which == "base":
        jobs = [jobs[0]]
    elif args.which == "it":
        jobs = [jobs[1]]

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")
        await rt.sh(["mkdir", "-p", f"{REMOTE_WORK}/inputs"])

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        rs_bs = 24 if vram_gb >= 38 else (16 if vram_gb >= 20 else 8)

        for jname, model_id, l_adir, r_adir, l_gens, r_gens, lbl, out_rel, use_ct in jobs:
            await _upload_adapter_weights(rt, l_adir, r_adir)
            await rt.upload(l_gens, r_gens)
            cmd = [
                "python3", "-u", "eval_resample.py",
                "--model_id", model_id,
                "--adapter_dir", r_adir,
                "--eval_file", "data/eval_external.jsonl",
                "--baseline_gens", "/" + r_gens,
                "--baseline_model_label", lbl,
                "--out_dir", out_rel,
                "--batch_size", str(rs_bs),
                "--max_retries", str(args.max_retries),
                "--temperature", str(args.temperature),
            ]
            if use_ct:
                cmd.append("--use_chat_template")
            rc = await _run_remote_job(rt, jname, cmd, {"HF_TOKEN": hf_token}, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed with exit code {rc}")
            await rt.download_dir(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

    print("[colab] Reject-and-Resample eval finished and runtime deleted cleanly.")


async def cmd_grpo_smoke(args: argparse.Namespace) -> None:
    """Run a 5-step GRPO RLVR smoke test on Colab to verify TRL GRPOTrainer + Gemma 4 VRAM & reward variance."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    init_local = ROOT / args.init_adapter
    if not (init_local / "adapter_config.json").exists():
        raise SystemExit(f"Init adapter not found: {init_local}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        r_init = f"{REMOTE_WORK}/{args.init_adapter}"
        await _upload_adapter_weights(rt, init_local, r_init)

        cmd = [
            "python3", "-u", "train_grpo.py",
            "--model_id", args.model_id,
            "--init_adapter_dir", r_init,
            "--dataset", args.dataset,
            "--output_dir", "outputs/grpo-smoke",
            "--max_steps", str(args.max_steps),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--num_generations", str(args.num_generations),
            "--max_completion_length", str(args.max_completion_length),
            "--lr", str(args.lr),
            "--beta", str(args.beta),
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "grpo_smoke", cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"GRPO smoke test failed (rc={rc})")
        await rt.download_dir(f"{REMOTE_WORK}/outputs/grpo-smoke", ROOT / "outputs" / "grpo-smoke", exclude=("*.safetensors", "*.bin"))

    print("[colab] GRPO smoke test passed and runtime deleted cleanly.")


async def cmd_v4_pipeline(args: argparse.Namespace) -> None:
    """Full Experiment B on one warm GPU: gentle v4 SFT -> SFT evals -> GRPO RLVR -> GRPO evals -> Reject-and-Resample."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    for rel in (args.sft_dataset, args.grpo_dataset, "data/eval.jsonl", "data/eval_external.jsonl"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            sft_bs, sft_ga, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            sft_bs, sft_ga, eval_bs = 4, 4, 24
        else:
            sft_bs, sft_ga, eval_bs = 2, 8, 16

        print(f"[tune] vram={vram_gb:.1f}GB -> sft_bs={sft_bs}, sft_ga={sft_ga}, eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path, exclude=()):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path, exclude=exclude)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        # Stage 1: Gentle v4 SFT (1 epoch, lr=1e-4 to preserve ExploreToM prose capability)
        sft_rel = "outputs/gemma4-e4b-it-msn-v4-sft"
        sft_cmd = [
            "python3", "-u", "train_sft.py",
            "--model_id", args.model_id,
            "--dataset", args.sft_dataset,
            "--output_dir", sft_rel,
            "--epochs", str(args.sft_epochs),
            "--lr", str(args.sft_lr),
            "--batch_size", str(sft_bs),
            "--grad_accum", str(sft_ga),
            "--max_seq_len", "1024",
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "v4_sft_train", sft_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"v4 SFT failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{sft_rel}", ROOT / sft_rel, exclude=("checkpoint-*",))

        # Stage 2: Eval v4-SFT on internal (210) + external (180)
        for jname, ev_file, out_rel in [
            ("eval_v4_sft_int", "data/eval.jsonl", "outputs/eval_v4_sft"),
            ("eval_v4_sft_ext", "data/eval_external.jsonl", "outputs/eval_v4_external_sft"),
        ]:
            cmd = [
                "python3", "-u", "eval_adapters.py",
                "--model_id", args.model_id,
                "--eval_file", ev_file,
                "--out_dir", out_rel,
                "--batch_size", str(eval_bs),
                "--max_new_tokens", "1024",
                "--use_chat_template",
                "--adapters", f"it_msn_v4_sft={sft_rel}",
            ]
            rc = await _run_remote_job(rt, jname, cmd, {"HF_TOKEN": hf_token}, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

        # Stage 3: GRPO RLVR starting from v4-SFT
        grpo_rel = "outputs/gemma4-e4b-it-msn-v4-grpo"
        grpo_cmd = [
            "python3", "-u", "train_grpo.py",
            "--model_id", args.model_id,
            "--init_adapter_dir", f"{REMOTE_WORK}/{sft_rel}",
            "--dataset", args.grpo_dataset,
            "--output_dir", grpo_rel,
            "--epochs", str(args.grpo_epochs),
            "--max_steps", str(args.grpo_max_steps),
            "--lr", str(args.grpo_lr),
            "--batch_size", str(args.grpo_batch_size),
            "--grad_accum", str(args.grpo_grad_accum),
            "--num_generations", str(args.grpo_num_generations),
            "--max_completion_length", str(args.grpo_max_completion_length),
            "--temperature", str(args.grpo_temperature),
            "--beta", str(args.grpo_beta),
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "v4_grpo_train", grpo_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"v4 GRPO failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{grpo_rel}", ROOT / grpo_rel, exclude=("checkpoint-*",))

        # Stage 4: Eval v4-GRPO on internal (210) + external (180)
        for jname, ev_file, out_rel in [
            ("eval_v4_grpo_int", "data/eval.jsonl", "outputs/eval_v4_grpo"),
            ("eval_v4_grpo_ext", "data/eval_external.jsonl", "outputs/eval_v4_external_grpo"),
        ]:
            cmd = [
                "python3", "-u", "eval_adapters.py",
                "--model_id", args.model_id,
                "--eval_file", ev_file,
                "--out_dir", out_rel,
                "--batch_size", str(eval_bs),
                "--max_new_tokens", "1024",
                "--use_chat_template",
                "--adapters", f"it_msn_v4_grpo={grpo_rel}",
            ]
            rc = await _run_remote_job(rt, jname, cmd, {"HF_TOKEN": hf_token}, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

        # Stage 5: Reject-and-Resample (N=4, T=0.6) on remaining failed-syntax external rows of v4-GRPO
        rs_out = "outputs/resample_v4_grpo"
        rs_cmd = [
            "python3", "-u", "eval_resample.py",
            "--model_id", args.model_id,
            "--adapter_dir", f"{REMOTE_WORK}/{grpo_rel}",
            "--eval_file", "data/eval_external.jsonl",
            "--baseline_gens", f"{REMOTE_WORK}/outputs/eval_v4_external_grpo/generations.jsonl",
            "--baseline_model_label", "it_msn_v4_grpo",
            "--out_dir", rs_out,
            "--batch_size", str(eval_bs),
            "--max_retries", "4",
            "--temperature", "0.6",
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "resample_v4_grpo", rs_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"v4 GRPO Reject-and-Resample failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{rs_out}", ROOT / rs_out)

    print("[colab] Full Experiment B (v4 SFT -> GRPO -> Evals -> Resample) finished and runtime deleted cleanly.")


async def cmd_fresh_exploretom(args: argparse.Namespace) -> None:
    """Infill 60 fresh official ExploreToM DSL structures with neutral Qwen2.5-7B-Instruct,
    lock data/eval_exploretom_fresh.jsonl (120 rows), and evaluate all key checkpoints on one VM."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    struct_local = ROOT / "data" / "exploretom_fresh_structures.jsonl"
    if not struct_local.exists():
        raise SystemExit(f"Missing {struct_local}. Run `python data/build_fresh_exploretom.py --mode structures` first.")

    adapters_needed = [
        ("control", ROOT / "outputs" / "gemma4-e4b-control", f"{REMOTE_WORK}/outputs/gemma4-e4b-control"),
        ("it_v3", ROOT / "outputs" / "gemma4-e4b-it-msn-v3-qlora", f"{REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v3-qlora"),
        ("it_v4_sft", ROOT / "outputs" / "gemma4-e4b-it-msn-v4-sft", f"{REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v4-sft"),
        ("it_v4_grpo", ROOT / "outputs" / "gemma4-e4b-it-msn-v4-grpo", f"{REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v4-grpo"),
    ]
    for name, ldir, _ in adapters_needed:
        if not (ldir / "adapter_config.json").exists():
            raise SystemExit(f"Missing adapter {name} at {ldir}")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")
        # Install tiny deps needed by third_party/ExploreToM/story_structure_infiller.py
        await rt.sh(["uv", "pip", "install", "--system", "-q", "dill", "openai"])

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        eval_bs = 24 if vram_gb >= 38 else (16 if vram_gb >= 20 else 8)

        async def _safe_download(remote_path: str, local_path: Path):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        # 1. Infill 60 fresh official ExploreToM structures -> data/eval_exploretom_fresh.jsonl (120 rows)
        infill_cmd = [
            "python3", "-u", "data/build_fresh_exploretom.py",
            "--mode", "infill",
            "--structures_file", "data/exploretom_fresh_structures.jsonl",
            "--out_file", "data/eval_exploretom_fresh.jsonl",
            "--infiller_model", args.infiller_model,
        ]
        rc = await _run_remote_job(rt, "infill_fresh_exploretom", infill_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Fresh ExploreToM infilling failed (rc={rc})")
        # Download the locked fresh evaluation file immediately
        await rt.download("content/work/data/eval_exploretom_fresh.jsonl", ROOT / "data" / "eval_exploretom_fresh.jsonl")
        print("[sync] Downloaded locked data/eval_exploretom_fresh.jsonl", flush=True)

        # Upload trained adapters
        for _, ldir, rdir in adapters_needed:
            await _upload_adapter_weights(rt, ldir, rdir)

        # 2. Eval Base + Control (NL CoT) on fresh ExploreToM
        ctrl_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", "google/gemma-4-E4B",
            "--eval_file", "data/eval_exploretom_fresh.jsonl",
            "--out_dir", "outputs/eval_fresh_exploretom_base",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "1024",
            "--adapters", f"control={REMOTE_WORK}/outputs/gemma4-e4b-control",
        ]
        rc = await _run_remote_job(rt, "eval_fresh_ctrl", ctrl_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Fresh ExploreToM Control eval failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/outputs/eval_fresh_exploretom_base", ROOT / "outputs" / "eval_fresh_exploretom_base")

        # 3. Eval Zero-Shot -it + (-it v3, -it v4 SFT, -it v4 GRPO) in one load of gemma-4-E4B-it!
        it_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", "google/gemma-4-E4B-it",
            "--eval_file", "data/eval_exploretom_fresh.jsonl",
            "--out_dir", "outputs/eval_fresh_exploretom_it",
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "1024",
            "--use_chat_template",
            "--include_base",
            "--adapters",
            f"it_msn_v3_qlora={REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v3-qlora",
            f"it_msn_v4_sft={REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v4-sft",
            f"it_msn_v4_grpo={REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v4-grpo",
        ]
        rc = await _run_remote_job(rt, "eval_fresh_it_suite", it_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Fresh ExploreToM -it suite eval failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/outputs/eval_fresh_exploretom_it", ROOT / "outputs" / "eval_fresh_exploretom_it")

        # 4. Reject-and-Resample (N=4, T=0.6) on failed-syntax rows of -it + v4 GRPO on fresh ExploreToM
        rs_cmd = [
            "python3", "-u", "eval_resample.py",
            "--model_id", "google/gemma-4-E4B-it",
            "--adapter_dir", f"{REMOTE_WORK}/outputs/gemma4-e4b-it-msn-v4-grpo",
            "--eval_file", "data/eval_exploretom_fresh.jsonl",
            "--baseline_gens", f"{REMOTE_WORK}/outputs/eval_fresh_exploretom_it/generations.jsonl",
            "--baseline_model_label", "it_msn_v4_grpo",
            "--out_dir", "outputs/resample_fresh_v4_grpo",
            "--batch_size", str(eval_bs),
            "--max_retries", "4",
            "--temperature", "0.6",
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "resample_fresh_v4_grpo", rs_cmd, {"HF_TOKEN": hf_token}, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Fresh ExploreToM Reject-and-Resample failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/outputs/resample_fresh_v4_grpo", ROOT / "outputs" / "resample_fresh_v4_grpo")

    print("[colab] Fresh official ExploreToM generation & full evaluation finished and runtime deleted cleanly.")


async def cmd_qwen35_experiment(args: argparse.Namespace) -> None:
    """Cross-family replication on Qwen/Qwen3.5-4B (Gated DeltaNet Hybrid):
    1) Zero-shot eval on internal (210) + external public (180) + fresh official ExploreToM (120)
    2) Paired A/B QLoRA SFT: Control (NL CoT) vs Hybrid MSN-Lite v3 on identical 1,400 prompts
    3) Full eval of both adapters on all 3 benchmarks (510 total prompts) + Reject-and-Resample (N=4) on external."""
    hf_token = os.environ.get("HF_TOKEN")
    for rel in ("data/control_nl.jsonl", "data/exp_msn_v3.jsonl", "data/eval.jsonl", "data/eval_external.jsonl", "data/eval_exploretom_fresh.jsonl"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    env = {"HF_TOKEN": hf_token} if hf_token else {}

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            bs, ga, eval_bs = 8, 2, 48
        elif vram_gb >= 20:
            # Qwen3.5-4B 4-bit uses only 3.74 GB peak VRAM at bs=2, so bs=4 / eval_bs=32 fits comfortably on L4
            bs, ga, eval_bs = 4, 4, 32
        else:
            bs, ga, eval_bs = 2, 8, 16
        print(f"[tune] vram={vram_gb:.1f}GB -> bs={bs}, ga={ga}, eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path, exclude=()):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path, exclude=exclude)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        # Stage 1: Paired A/B QLoRA SFT on Qwen/Qwen3.5-4B (Control NL vs Hybrid MSN-Lite v3)
        ctrl_rel = "outputs/qwen35-4b-control"
        msn_rel = "outputs/qwen35-4b-msn-v3-qlora"
        for jname, ds_rel, out_rel in [
            ("train_qwen35_control", "data/control_nl.jsonl", ctrl_rel),
            ("train_qwen35_msn_v3", "data/exp_msn_v3.jsonl", msn_rel),
        ]:
            tcmd = [
                "python3", "-u", "train_sft.py",
                "--model_id", args.model_id,
                "--dataset", ds_rel,
                "--output_dir", out_rel,
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--batch_size", str(bs),
                "--grad_accum", str(ga),
                "--max_seq_len", "1024",
                "--use_chat_template",
            ]
            rc = await _run_remote_job(rt, jname, tcmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel, exclude=("checkpoint-*",))

        # Stage 2: Evaluate Zero-Shot Qwen3.5-4B + Control + Hybrid MSN-Lite v3 across all 3 benchmarks!
        for jname, ev_file, out_rel in [
            ("eval_qwen35_int", "data/eval.jsonl", "outputs/eval_qwen35_internal"),
            ("eval_qwen35_ext", "data/eval_external.jsonl", "outputs/eval_qwen35_external"),
            ("eval_qwen35_fresh", "data/eval_exploretom_fresh.jsonl", "outputs/eval_qwen35_fresh_exploretom"),
        ]:
            ecmd = [
                "python3", "-u", "eval_adapters.py",
                "--model_id", args.model_id,
                "--eval_file", ev_file,
                "--out_dir", out_rel,
                "--batch_size", str(eval_bs),
                "--max_new_tokens", "1024",
                "--use_chat_template",
                "--include_base",
                "--adapters",
                f"qwen35_control={ctrl_rel}",
                f"qwen35_msn_v3={msn_rel}",
            ]
            rc = await _run_remote_job(rt, jname, ecmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

        # Stage 3: Reject-and-Resample (N=4, T=0.6) on failed-syntax external rows of Qwen3.5-4B MSN-Lite v3
        rs_out = "outputs/resample_qwen35_v3"
        rs_cmd = [
            "python3", "-u", "eval_resample.py",
            "--model_id", args.model_id,
            "--adapter_dir", f"{REMOTE_WORK}/{msn_rel}",
            "--eval_file", "data/eval_external.jsonl",
            "--baseline_gens", f"{REMOTE_WORK}/outputs/eval_qwen35_external/generations.jsonl",
            "--baseline_model_label", "qwen35_msn_v3",
            "--out_dir", rs_out,
            "--batch_size", str(eval_bs),
            "--max_retries", "4",
            "--temperature", "0.6",
            "--use_chat_template",
        ]
        rc = await _run_remote_job(rt, "resample_qwen35_v3", rs_cmd, env, poll=5.0)
        if rc != 0:
            raise SystemExit(f"Qwen3.5-4B Reject-and-Resample failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{rs_out}", ROOT / rs_out)

    print("[colab] Full Qwen3.5-4B comparative experiment finished and runtime deleted cleanly.")


async def cmd_v5_neurosymbolic(args: argparse.Namespace) -> None:
    """v5 Hard Neural -> Symbolic Offload (Zero Training):
    Runs off-the-shelf google/gemma-4-E4B-it AND Qwen/Qwen3.5-4B strictly as semantic parsers
    feeding schema/execute_msn.py across all 3 locked benchmarks (440 ToM prompts each)."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B-it.")
    for rel in ("data/eval.jsonl", "data/eval_external.jsonl", "data/eval_exploretom_fresh.jsonl", "eval_v5_neurosymbolic.py", "schema/execute_msn.py"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    env = {"HF_TOKEN": hf_token}
    models = []
    if args.which in ("both", "gemma"):
        models.append(("gemma4_it", "google/gemma-4-E4B-it"))
    if args.which in ("both", "qwen"):
        models.append(("qwen35_4b", "Qwen/Qwen3.5-4B"))

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        eval_bs = 32 if vram_gb >= 75 else (16 if vram_gb >= 20 else 8)
        if args.batch_size > 0:
            eval_bs = args.batch_size
        print(f"[tune] vram={vram_gb:.1f}GB -> eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        for tag, model_id in models:
            out_base = args.out_prefix or ("outputs/eval_v5_1_neurosymbolic" if args.prompt_version == "v5.1" else "outputs/eval_v5_neurosymbolic")
            out_rel = f"{out_base}/{tag}"
            cmd = [
                "python3", "-u", "eval_v5_neurosymbolic.py",
                "--model_id", model_id,
                "--out_dir", out_rel,
                "--batch_size", str(eval_bs),
                "--max_new_tokens", str(args.max_new_tokens),
                "--max_retries", str(args.max_retries),
                "--temperature", str(args.temperature),
                "--prompt_version", args.prompt_version,
            ]
            if args.enable_thinking:
                cmd.append("--enable_thinking")
            if args.think_budget > 0:
                cmd += ["--think_budget", str(args.think_budget), "--parse_budget", str(args.parse_budget)]
            if args.limit > 0:
                cmd += ["--limit", str(args.limit)]
            job_tag = f"{args.prompt_version.replace('.', '_')}_{tag}"
            rc = await _run_remote_job(rt, job_tag, cmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{args.prompt_version} neurosymbolic eval failed for {model_id} (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

    print("[colab] v5 Neural -> Symbolic Offload benchmark finished and runtime deleted cleanly.")


async def cmd_it_control(args: argparse.Namespace) -> None:
    """Like-for-like Gemma 4 -it Control (NL CoT, 3 ep, lr=2e-4) mirror of -it + v3 Hybrid MSN.
    Uses --save_strategy epoch so we evaluate BOTH Epoch 1 and Epoch 3 across all 510 locked prompts
    (internal 210 + public external 180 + fresh official ExploreToM 120) on one VM."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to pull google/gemma-4-E4B-it.")
    for rel in ("data/control_nl.jsonl", "data/eval.jsonl", "data/eval_external.jsonl", "data/eval_exploretom_fresh.jsonl"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    env = {"HF_TOKEN": hf_token}
    out_rel = "outputs/gemma4-e4b-it-control-nl"

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            bs, ga, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            bs, ga, eval_bs = 4, 4, 24
        elif vram_gb >= 20:
            bs, ga, eval_bs = 2, 8, 16
        else:
            bs, ga, eval_bs = 1, 16, 8
        print(f"[tune] vram={vram_gb:.1f}GB -> bs={bs}, ga={ga}, eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path, exclude=()):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path, exclude=exclude)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        # 1. Train 3-epoch Control NL CoT on google/gemma-4-E4B-it with save_strategy=epoch
        train_cmd = [
            "python3", "-u", "train_sft.py",
            "--model_id", args.model_id,
            "--dataset", "data/control_nl.jsonl",
            "--output_dir", out_rel,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch_size", str(bs),
            "--grad_accum", str(ga),
            "--max_seq_len", str(args.max_seq_len),
            "--use_chat_template",
            "--save_strategy", "epoch",
        ]
        rc = await _run_remote_job(rt, "train_it_control_nl", train_cmd, env, poll=5.0)
        if rc != 0:
            raise SystemExit(f"gemma-4-E4B-it Control NL SFT failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel, exclude=("checkpoint-*",))

        # 2. Evaluate BOTH Epoch 1 and Epoch 3 across all 3 locked benchmarks (510 prompts total)
        adapters = [f"it_control_ep1={out_rel}/epoch_1", f"it_control_ep3={out_rel}"]
        eval_jobs = [
            ("eval_it_control_internal", "data/eval.jsonl", "outputs/eval_it_control_internal"),
            ("eval_it_control_external", "data/eval_external.jsonl", "outputs/eval_it_control_external"),
            ("eval_it_control_fresh", "data/eval_exploretom_fresh.jsonl", "outputs/eval_it_control_fresh"),
        ]
        for jname, eval_file, eval_out in eval_jobs:
            cmd = [
                "python3", "-u", "eval_adapters.py",
                "--model_id", args.model_id,
                "--eval_file", eval_file,
                "--out_dir", eval_out,
                "--batch_size", str(eval_bs),
                "--max_new_tokens", "1024",
                "--use_chat_template",
                "--adapters", *adapters,
            ]
            rc = await _run_remote_job(rt, jname, cmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"{jname} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{eval_out}", ROOT / eval_out)

    print("[colab] Gemma 4 -it Control NL (ep1 + ep3) training & 510-prompt eval finished cleanly.")


async def cmd_review_experiments(args: argparse.Namespace) -> None:
    """Single-VM Colab suite addressing peer-review Points 1 & 2:
      Stage A (holdout2 infill): Infill 60 untouched Holdout #2 ExploreToM structures with Qwen2.5-7B-Instruct.
      Stage B (holdout2 blind eval): Evaluate frozen Gemma 4 -it and Qwen3.5-4B (Zero-Shot, v5, v5.1) untouched.
      Stage C (anti-forgetting replay ablation): Train Gemma 4 -it on 1:1 MSN-Lite v3 + Alpaca-cleaned replay
              (2,800 rows, lr=5e-5, 2 epochs, save_strategy=epoch) and eval Ep 1 & Ep 2 on all 4 benchmarks (630 prompts).
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")
    for rel in (
        "data/exploretom_holdout2_structures.jsonl",
        "data/exp_msn_v3.jsonl",
        "data/eval.jsonl",
        "data/eval_external.jsonl",
        "data/eval_exploretom_fresh.jsonl",
    ):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing required local file: {ROOT / rel}")

    env = {"HF_TOKEN": hf_token}
    do_holdout = args.stage in ("all", "holdout2")
    do_replay = args.stage in ("all", "replay")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 75:
            bs, ga, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            bs, ga, eval_bs = 4, 4, 24
        elif vram_gb >= 20:
            bs, ga, eval_bs = 2, 8, 16
        else:
            bs, ga, eval_bs = 1, 16, 8
        print(f"[tune] vram={vram_gb:.1f}GB -> bs={bs}, ga={ga}, eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path, exclude=()):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path, exclude=exclude)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        holdout_rel = "data/eval_exploretom_holdout2.jsonl"

        if do_holdout:
            # Stage A: Infill 60 untouched Holdout #2 stories if not already present locally
            if (ROOT / holdout_rel).exists():
                print(f"[holdout2] {holdout_rel} already exists locally; skipping infill.", flush=True)
            else:
                infill_cmd = [
                    "python3", "-u", "data/build_fresh_exploretom.py",
                    "--mode", "infill",
                    "--structures_file", "data/exploretom_holdout2_structures.jsonl",
                    "--out_file", holdout_rel,
                    "--id_prefix", "exploretom_holdout2",
                    "--seed", "4099",
                    "--infiller_model", "Qwen/Qwen2.5-7B-Instruct",
                ]
                rc = await _run_remote_job(rt, "infill_holdout2", infill_cmd, env, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"Holdout #2 infill failed (rc={rc})")
                await rt.download(f"content/work/{holdout_rel}", ROOT / holdout_rel)
                print(f"[holdout2] Downloaded {holdout_rel}", flush=True)

            # Stage B: Strictly blind evaluation of frozen Gemma4-it & Qwen3.5-4B (Zero-Shot, v5, v5.1)
            models = [
                ("gemma4_it", "google/gemma-4-E4B-it"),
                ("qwen35_4b", "Qwen/Qwen3.5-4B"),
            ]
            for tag, model_id in models:
                # B1: Zero-Shot Neural CoT
                zs_out = f"outputs/eval_holdout2/zeroshot_{tag}"
                zs_cmd = [
                    "python3", "-u", "eval_adapters.py",
                    "--model_id", model_id,
                    "--eval_file", holdout_rel,
                    "--out_dir", zs_out,
                    "--batch_size", str(eval_bs),
                    "--max_new_tokens", "1024",
                    "--use_chat_template",
                    "--include_base",
                    "--adapters",
                ]
                rc = await _run_remote_job(rt, f"h2_zs_{tag}", zs_cmd, env, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"Holdout #2 zero-shot failed for {tag} (rc={rc})")
                await _safe_download(f"{REMOTE_WORK}/{zs_out}", ROOT / zs_out)

                # B2: v5 (parse-only, no-think)
                v5_out = f"outputs/eval_holdout2/v5_{tag}"
                v5_cmd = [
                    "python3", "-u", "eval_v5_neurosymbolic.py",
                    "--model_id", model_id,
                    "--out_dir", v5_out,
                    "--batch_size", str(eval_bs),
                    "--max_new_tokens", "512",
                    "--max_retries", "2",
                    "--temperature", "0.6",
                    "--prompt_version", "v5",
                    "--custom_eval", holdout_rel,
                    "--custom_bench_name", "holdout2",
                ]
                rc = await _run_remote_job(rt, f"h2_v5_{tag}", v5_cmd, env, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"Holdout #2 v5 failed for {tag} (rc={rc})")
                await _safe_download(f"{REMOTE_WORK}/{v5_out}", ROOT / v5_out)

                # B3: v5.1 (bounded thinking 640+512 + typed in_room/loc)
                v51_out = f"outputs/eval_holdout2/v5_1_{tag}"
                v51_cmd = [
                    "python3", "-u", "eval_v5_neurosymbolic.py",
                    "--model_id", model_id,
                    "--out_dir", v51_out,
                    "--batch_size", str(eval_bs),
                    "--max_new_tokens", "512",
                    "--max_retries", "2",
                    "--temperature", "0.6",
                    "--prompt_version", "v5.1",
                    "--enable_thinking",
                    "--think_budget", "640",
                    "--parse_budget", "512",
                    "--custom_eval", holdout_rel,
                    "--custom_bench_name", "holdout2",
                ]
                rc = await _run_remote_job(rt, f"h2_v51_{tag}", v51_cmd, env, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"Holdout #2 v5.1 failed for {tag} (rc={rc})")
                await _safe_download(f"{REMOTE_WORK}/{v51_out}", ROOT / v51_out)

        if do_replay:
            # Stage C: ULMFiT/Replay Anti-Forgetting SFT Ablation (1:1 Alpaca-cleaned replay, lr=5e-5, 2 ep)
            rc = await _run_remote_job(
                rt, "build_replay_ds", ["python3", "-u", "data/build_replay_dataset.py"], env, poll=3.0
            )
            if rc != 0:
                raise SystemExit(f"build_replay_dataset.py failed (rc={rc})")

            replay_out = "outputs/gemma4-e4b-it-msn-v3-replay"
            train_cmd = [
                "python3", "-u", "train_sft.py",
                "--model_id", "google/gemma-4-E4B-it",
                "--dataset", "data/exp_msn_v3_replay.jsonl",
                "--output_dir", replay_out,
                "--epochs", str(args.replay_epochs),
                "--lr", str(args.replay_lr),
                "--batch_size", str(bs),
                "--grad_accum", str(ga),
                "--max_seq_len", "1024",
                "--use_chat_template",
                "--save_strategy", "epoch",
            ]
            rc = await _run_remote_job(rt, "train_it_msn_v3_replay", train_cmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"Replay SFT failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{replay_out}", ROOT / replay_out, exclude=("checkpoint-*",))

            adapters = [f"it_msn_v3_replay_ep1={replay_out}/epoch_1", f"it_msn_v3_replay_ep2={replay_out}"]
            eval_jobs = [
                ("eval_it_replay_internal", "data/eval.jsonl", "outputs/eval_it_replay_internal"),
                ("eval_it_replay_external", "data/eval_external.jsonl", "outputs/eval_it_replay_external"),
                ("eval_it_replay_fresh", "data/eval_exploretom_fresh.jsonl", "outputs/eval_it_replay_fresh"),
            ]
            if (ROOT / holdout_rel).exists() or do_holdout:
                eval_jobs.append(("eval_it_replay_holdout2", holdout_rel, "outputs/eval_it_replay_holdout2"))

            for jname, eval_file, eval_out in eval_jobs:
                cmd = [
                    "python3", "-u", "eval_adapters.py",
                    "--model_id", "google/gemma-4-E4B-it",
                    "--eval_file", eval_file,
                    "--out_dir", eval_out,
                    "--batch_size", str(eval_bs),
                    "--max_new_tokens", "1024",
                    "--use_chat_template",
                    "--adapters", *adapters,
                ]
                rc = await _run_remote_job(rt, jname, cmd, env, poll=5.0)
                if rc != 0:
                    raise SystemExit(f"{jname} failed (rc={rc})")
                await _safe_download(f"{REMOTE_WORK}/{eval_out}", ROOT / eval_out)

    print("[colab] Review experiments (Holdout #2 + Replay anti-forgetting ablation) finished cleanly.")


async def cmd_tomi_eval(args: argparse.Namespace) -> None:
    """Run ToMi (Fixed & Disambiguated 600 + D1 400 + D2 600 + D3 400 = 2,000 items) on Colab.

    Evaluates untouched Zero-Shot Neural, v5, and v5.1 on gemma-4-E4B-it and/or Qwen3.5-4B.
    Outputs download strictly into gitignored outputs/eval_tomi/ (never pushed to public repo).
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    tomi_rel = "data/eval_tomi.jsonl"
    tomi_local = ROOT / tomi_rel
    if not tomi_local.exists():
        raise SystemExit(f"Missing {tomi_local}; run `python data/build_tomi_eval.py` first.")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")
        await rt.upload(tomi_local, f"content/work/{tomi_rel}")
        env = {"HF_TOKEN": hf_token}

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        v5_bs = args.batch_size if args.batch_size > 0 else (64 if vram_gb >= 60 else (32 if vram_gb >= 38 else 16))
        v51_bs = args.batch_size if args.batch_size > 0 else (48 if vram_gb >= 60 else (24 if vram_gb >= 38 else 12))
        zs_bs = v5_bs

        async def _safe_download(remote_dir: str, local_dir: Path) -> None:
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_dir, local_dir)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_dir} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        models = []
        if args.which in ("both", "gemma"):
            models.append(("gemma4_it", "google/gemma-4-E4B-it"))
        if args.which in ("both", "qwen"):
            models.append(("qwen35_4b", "Qwen/Qwen3.5-4B"))

        modes = args.modes.split(",")
        for tag, model_id in models:
            if "zs" in modes:
                out_rel = f"outputs/eval_tomi/zeroshot_{tag}"
                if (ROOT / out_rel / "summary.json").exists() or (ROOT / out_rel / "metrics.json").exists():
                    print(f"[tomi] Skipping {out_rel} (already exists locally)", flush=True)
                else:
                    cmd = [
                        "python3", "-u", "eval_adapters.py",
                        "--model_id", model_id,
                        "--eval_file", tomi_rel,
                        "--out_dir", out_rel,
                        "--batch_size", str(zs_bs),
                        "--max_new_tokens", "1024",
                        "--use_chat_template",
                        "--include_base",
                        "--adapters",
                    ]
                    rc = await _run_remote_job(rt, f"tomi_zs_{tag}", cmd, env, poll=5.0)
                    if rc != 0:
                        raise SystemExit(f"tomi_zs_{tag} failed (rc={rc})")
                    await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

            if "v5" in modes:
                out_rel = f"outputs/eval_tomi/v5_{tag}"
                if (ROOT / out_rel / "summary.json").exists():
                    print(f"[tomi] Skipping {out_rel} (already exists locally)", flush=True)
                else:
                    cmd = [
                        "python3", "-u", "eval_v5_neurosymbolic.py",
                        "--model_id", model_id,
                        "--out_dir", out_rel,
                        "--batch_size", str(v5_bs),
                        "--max_new_tokens", "512",
                        "--max_retries", "2",
                        "--temperature", "0.6",
                        "--prompt_version", "v5",
                        "--custom_eval", tomi_rel,
                        "--custom_bench_name", "tomi",
                    ]
                    rc = await _run_remote_job(rt, f"tomi_v5_{tag}", cmd, env, poll=5.0)
                    if rc != 0:
                        raise SystemExit(f"tomi_v5_{tag} failed (rc={rc})")
                    await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

            if "v51" in modes:
                out_rel = f"outputs/eval_tomi/v5_1_{tag}"
                if (ROOT / out_rel / "summary.json").exists():
                    print(f"[tomi] Skipping {out_rel} (already exists locally)", flush=True)
                else:
                    cmd = [
                        "python3", "-u", "eval_v5_neurosymbolic.py",
                        "--model_id", model_id,
                        "--out_dir", out_rel,
                        "--batch_size", str(v51_bs),
                        "--max_new_tokens", "512",
                        "--max_retries", "2",
                        "--temperature", "0.6",
                        "--prompt_version", "v5.1",
                        "--enable_thinking",
                        "--think_budget", "640",
                        "--parse_budget", "512",
                        "--custom_eval", tomi_rel,
                        "--custom_bench_name", "tomi",
                    ]
                    rc = await _run_remote_job(rt, f"tomi_v51_{tag}", cmd, env, poll=5.0)
                    if rc != 0:
                        raise SystemExit(f"tomi_v51_{tag} failed (rc={rc})")
                    await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel)

    print("[colab] ToMi evaluation finished cleanly (all traces saved locally in gitignored outputs/eval_tomi/).")


async def cmd_v3_factorial(args: argparse.Namespace) -> None:
    """Run the 2x2 factorial ablation on Gemma Base (flat-only & v2+anchor) + 210-item internal eval."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    c = await connect_colab(args)
    async with await start_with_fallback(c, args.hw, rounds=args.rounds) as rt:
        print(f"[colab] Started {rt}")
        info = await rt.sys_info()
        print(json.dumps(dict(info), indent=2))
        await _prepare_runtime(rt, ROOT / "requirements.txt")
        env = {"HF_TOKEN": hf_token}

        vram_gb = float(info["gpus"][0]["vram_gb"]) if info.get("gpus") else 0.0
        if vram_gb >= 60:
            bs, ga, eval_bs = 8, 2, 32
        elif vram_gb >= 38:
            bs, ga, eval_bs = 4, 4, 24
        elif vram_gb >= 20:
            bs, ga, eval_bs = 2, 8, 16
        else:
            bs, ga, eval_bs = 1, 16, 8
        print(f"[tune] vram={vram_gb:.1f}GB -> bs={bs}, ga={ga}, eval_bs={eval_bs}", flush=True)

        async def _safe_download(remote_path: str, local_path: Path, exclude=()):
            for attempt in range(1, 4):
                try:
                    await rt.download_dir(remote_path, local_path, exclude=exclude)
                    return
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"[sync] Retry {attempt}/3 downloading {remote_path} ({type(e).__name__})...", flush=True)
                    await asyncio.sleep(5.0)

        arms = [
            ("v3_flat_only", "data/exp_msn_v3_flat_only.jsonl", "outputs/gemma4-e4b-msn-v3-flat-only"),
            ("v2_anchor", "data/exp_msn_v2_anchor.jsonl", "outputs/gemma4-e4b-msn-v2-anchor"),
        ]
        for tag, ds_rel, out_rel in arms:
            await rt.upload(ROOT / ds_rel, f"content/work/{ds_rel}")
            train_cmd = [
                "python3", "-u", "train_sft.py",
                "--model_id", args.model_id,
                "--dataset", ds_rel,
                "--output_dir", out_rel,
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--batch_size", str(bs),
                "--grad_accum", str(ga),
                "--max_seq_len", str(args.max_seq_len),
            ]
            rc = await _run_remote_job(rt, f"train_{tag}", train_cmd, env, poll=5.0)
            if rc != 0:
                raise SystemExit(f"train_{tag} failed (rc={rc})")
            await _safe_download(f"{REMOTE_WORK}/{out_rel}", ROOT / out_rel, exclude=("checkpoint-*",))

        eval_out = "outputs/eval_v3_factorial"
        eval_cmd = [
            "python3", "-u", "eval_adapters.py",
            "--model_id", args.model_id,
            "--eval_file", "data/eval.jsonl",
            "--out_dir", eval_out,
            "--batch_size", str(eval_bs),
            "--max_new_tokens", "1024",
            "--adapters",
            "msn_v3_flat_only=outputs/gemma4-e4b-msn-v3-flat-only",
            "msn_v2_anchor=outputs/gemma4-e4b-msn-v2-anchor",
        ]
        rc = await _run_remote_job(rt, "eval_v3_factorial", eval_cmd, env, poll=5.0)
        if rc != 0:
            raise SystemExit(f"eval_v3_factorial failed (rc={rc})")
        await _safe_download(f"{REMOTE_WORK}/{eval_out}", ROOT / eval_out)

    print("[colab] v3 2x2 factorial ablation finished cleanly.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Headless Colab orchestrator via fastcolab")
    p.add_argument("--account", help="Google account email authorized via gclientid (or FASTCOLAB_ACCOUNT)")
    p.add_argument("--token-path", help="Path to OAuth authorized-user JSON (or FASTCOLAB_TOKEN_PATH)")
    p.add_argument("--adc", action="store_true", help="Use gcloud Application Default Credentials")
    p.add_argument("--no-drive", action="store_true", help="Disable Google Drive client attachment")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("usage", help="Show Colab balance, eligible GPUs, and active runtimes")

    p_stop = sub.add_parser("stop-all", help="Delete all active Colab runtimes on this account")
    p_stop.add_argument("--dry-run", action="store_true", help="List runtimes without deleting")

    p_ping = sub.add_parser("ping", help="Provision a runtime, check GPU/PyTorch, and tear down")
    p_ping.add_argument("--hw", default="cpu", help="Hardware alias: cpu, t4, l4, a100, g4, h100 (default: cpu)")

    p_smoke = sub.add_parser("smoke", help="Run a quick end-to-end training smoke test on Colab")
    p_smoke.add_argument("--hw", default="l4", help="Hardware alias (default: l4)")
    p_smoke.add_argument("--model-id", default="google/gemma-4-E4B")
    p_smoke.add_argument("--dataset", default="data/sample_exp_msn.jsonl")
    p_smoke.add_argument("--max-steps", type=int, default=0, help="Optional --max_steps passed to train_sft.py")
    p_smoke.add_argument("--batch-size", type=int, default=1)
    p_smoke.add_argument("--grad-accum", type=int, default=4)
    p_smoke.add_argument("--use-dora", action="store_true", help="Enable QDoRA (use_dora=True)")
    p_smoke.add_argument("--use-chat-template", action="store_true", help="Enable chat template formatting")

    p_train = sub.add_parser("train", help="Run Control and/or MSN-Lite QLoRA training on Colab")
    p_train.add_argument("--hw", default="l4", help="Hardware alias (default: l4; also supports g4, a100, h100)")
    p_train.add_argument("--run", choices=("control", "msn", "both"), default="both")
    p_train.add_argument("--model-id", default="google/gemma-4-E4B")
    p_train.add_argument("--control-dataset", default="data/control_nl.jsonl")
    p_train.add_argument("--msn-dataset", default="data/exp_msn.jsonl")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--lr", type=float, default=2e-4)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=8)
    p_train.add_argument("--max-seq-len", type=int, default=1024)
    p_train.add_argument("--drive-folder", help="Optional Google Drive folder for adapter backup tarballs")
    p_train.add_argument("--eval", action="store_true", help="Run eval_adapters.py on the same VM before teardown")
    p_train.add_argument("--rounds", type=int, default=1, help="Provision retry rounds across --hw list (default: 1)")
    p_train.add_argument("--no-auto-tune", dest="auto_tune", action="store_false", help="Disable GPU VRAM auto-tuning")
    p_train.add_argument("--use-dora", action="store_true", help="Enable QDoRA (use_dora=True) for both runs")
    p_train.set_defaults(auto_tune=True)

    p_eval = sub.add_parser("eval", help="Upload trained Control & MSN-Lite adapters and run 3-bucket eval on Colab")
    p_eval.add_argument("--hw", default="l4,a100,g4,t4", help="Hardware alias or fallback list")
    p_eval.add_argument("--rounds", type=int, default=6)
    p_eval.add_argument("--model-id", default="google/gemma-4-E4B")
    p_eval.add_argument("--batch-size", type=int, default=0, help="Override eval batch size (0 = auto by VRAM)")
    p_eval.add_argument("--limit", type=int, default=0, help="Optional limit of eval examples (0 = all 200)")
    p_eval.add_argument("--include-base", action="store_true", help="Also evaluate raw base model")

    p_v3 = sub.add_parser("v3-ablation", help="Train Hybrid MSN-Lite v3 with QLoRA and QDoRA + eval both on one VM")
    p_v3.add_argument("--hw", default="g4,l4,a100,t4")
    p_v3.add_argument("--rounds", type=int, default=6)
    p_v3.add_argument("--model-id", default="google/gemma-4-E4B")
    p_v3.add_argument("--dataset", default="data/exp_msn_v3.jsonl")
    p_v3.add_argument("--epochs", type=int, default=3)
    p_v3.add_argument("--lr", type=float, default=2e-4)
    p_v3.add_argument("--max-seq-len", type=int, default=1024)

    p_st = sub.add_parser("stress-test", help="Eval raw Base on eval.jsonl + Base/Control/v3-Hybrid on Hi-ToM & ExploreToM")
    p_st.add_argument("--hw", default="l4,g4,a100,t4")
    p_st.add_argument("--rounds", type=int, default=6)
    p_st.add_argument("--model-id", default="google/gemma-4-E4B")
    p_st.add_argument("--batch-size", type=int, default=0)

    p_it = sub.add_parser("it-experiment", help="Zero-shot gemma-4-E4B-it + Hybrid MSN-Lite v3 SFT + full internal & external eval")
    p_it.add_argument("--hw", default="g4,l4,a100,t4")
    p_it.add_argument("--rounds", type=int, default=6)
    p_it.add_argument("--model-id", default="google/gemma-4-E4B-it")
    p_it.add_argument("--dataset", default="data/exp_msn_v3.jsonl")
    p_it.add_argument("--epochs", type=int, default=3)
    p_it.add_argument("--lr", type=float, default=2e-4)
    p_it.add_argument("--max-seq-len", type=int, default=1024)

    p_rs = sub.add_parser("resample-eval", help="Run Reject-and-Resample (N=4, T=0.6) on failed-syntax external rows")
    p_rs.add_argument("--hw", default="l4,g4,a100,t4")
    p_rs.add_argument("--rounds", type=int, default=6)
    p_rs.add_argument("--which", choices=("both", "base", "it"), default="both")
    p_rs.add_argument("--max-retries", type=int, default=4)
    p_rs.add_argument("--temperature", type=float, default=0.6)

    p_gs = sub.add_parser("grpo-smoke", help="5-step GRPO RLVR smoke test on Colab L4/G4/A100")
    p_gs.add_argument("--hw", default="l4,g4,a100")
    p_gs.add_argument("--rounds", type=int, default=6)
    p_gs.add_argument("--model-id", default="google/gemma-4-E4B-it")
    p_gs.add_argument("--init-adapter", default="outputs/gemma4-e4b-it-msn-v3-qlora")
    p_gs.add_argument("--dataset", default="data/grpo_prompts_v4.jsonl")
    p_gs.add_argument("--max-steps", type=int, default=5)
    p_gs.add_argument("--batch-size", type=int, default=4)
    p_gs.add_argument("--grad-accum", type=int, default=2)
    p_gs.add_argument("--num-generations", type=int, default=4)
    p_gs.add_argument("--max-completion-length", type=int, default=512)
    p_gs.add_argument("--lr", type=float, default=1e-5)
    p_gs.add_argument("--beta", type=float, default=0.04)

    p_v4 = sub.add_parser("v4-pipeline", help="Run gentle v4 SFT -> SFT evals -> GRPO RLVR -> GRPO evals -> Resample")
    p_v4.add_argument("--hw", default="l4,g4,a100")
    p_v4.add_argument("--rounds", type=int, default=6)
    p_v4.add_argument("--model-id", default="google/gemma-4-E4B-it")
    p_v4.add_argument("--sft-dataset", default="data/exp_msn_v4.jsonl")
    p_v4.add_argument("--grpo-dataset", default="data/grpo_prompts_v4.jsonl")
    p_v4.add_argument("--sft-epochs", type=int, default=1)
    p_v4.add_argument("--sft-lr", type=float, default=1e-4)
    p_v4.add_argument("--grpo-epochs", type=int, default=1)
    p_v4.add_argument("--grpo-max-steps", type=int, default=40)
    p_v4.add_argument("--grpo-lr", type=float, default=1e-5)
    p_v4.add_argument("--grpo-batch-size", type=int, default=8)
    p_v4.add_argument("--grpo-grad-accum", type=int, default=2)
    p_v4.add_argument("--grpo-num-generations", type=int, default=4)
    p_v4.add_argument("--grpo-max-completion-length", type=int, default=512)
    p_v4.add_argument("--grpo-temperature", type=float, default=0.9)
    p_v4.add_argument("--grpo-beta", type=float, default=0.04)

    p_fe = sub.add_parser("fresh-exploretom", help="Infill fresh official ExploreToM eval set + eval all checkpoints")
    p_fe.add_argument("--hw", default="l4,g4,a100")
    p_fe.add_argument("--rounds", type=int, default=6)
    p_fe.add_argument("--infiller-model", default="Qwen/Qwen2.5-7B-Instruct")

    p_q35 = sub.add_parser("qwen35-experiment", help="Cross-family paired A/B replication on Qwen/Qwen3.5-4B")
    p_q35.add_argument("--hw", default="l4,g4,a100")
    p_q35.add_argument("--rounds", type=int, default=6)
    p_q35.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p_q35.add_argument("--epochs", type=int, default=3)
    p_q35.add_argument("--lr", type=float, default=2e-4)

    p_v5 = sub.add_parser("v5-neurosymbolic", help="Zero-training v5/v5.1 Neural -> Symbolic Offload (Gemma4-it + Qwen3.5-4B)")
    p_v5.add_argument("--hw", default="l4,g4,a100")
    p_v5.add_argument("--rounds", type=int, default=6)
    p_v5.add_argument("--which", choices=("both", "gemma", "qwen"), default="both")
    p_v5.add_argument("--batch-size", type=int, default=0)
    p_v5.add_argument("--max-new-tokens", type=int, default=512)
    p_v5.add_argument("--max-retries", type=int, default=2)
    p_v5.add_argument("--temperature", type=float, default=0.6)
    p_v5.add_argument("--prompt-version", choices=("v5", "v5.1"), default="v5")
    p_v5.add_argument("--enable-thinking", action="store_true")
    p_v5.add_argument("--think-budget", type=int, default=0)
    p_v5.add_argument("--parse-budget", type=int, default=512)
    p_v5.add_argument("--out-prefix", default="")
    p_v5.add_argument("--limit", type=int, default=0)

    p_itc = sub.add_parser("it-control", help="Like-for-like Gemma 4 -it Control NL CoT (3 ep, lr=2e-4) + eval ep1 & ep3 on all 510 prompts")
    p_itc.add_argument("--hw", default="a100,g4,l4")
    p_itc.add_argument("--rounds", type=int, default=6)
    p_itc.add_argument("--model-id", default="google/gemma-4-E4B-it")
    p_itc.add_argument("--epochs", type=int, default=3)
    p_itc.add_argument("--lr", type=float, default=2e-4)
    p_itc.add_argument("--max-seq-len", type=int, default=1024)

    p_rev = sub.add_parser("review-experiments", help="Untouched Blind Holdout #2 (ZS/v5/v5.1) + Anti-forgetting Replay SFT ablation")
    p_rev.add_argument("--hw", default="a100,l4,g4")
    p_rev.add_argument("--rounds", type=int, default=6)
    p_rev.add_argument("--stage", choices=("all", "holdout2", "replay"), default="all")
    p_rev.add_argument("--replay-epochs", type=int, default=2)
    p_rev.add_argument("--replay-lr", type=float, default=5e-5)

    p_tomi = sub.add_parser("tomi-eval", help="ToMi Fixed+Disambiguated (600) + D1-D3 (1,400) for ZS, v5, v5.1")
    p_tomi.add_argument("--hw", default="a100,l4,g4")
    p_tomi.add_argument("--rounds", type=int, default=6)
    p_tomi.add_argument("--which", choices=("both", "gemma", "qwen"), default="both")
    p_tomi.add_argument("--modes", default="zs,v5,v51", help="Comma-separated subset of zs,v5,v51")
    p_tomi.add_argument("--batch-size", type=int, default=0)

    p_fac = sub.add_parser("v3-factorial", help="2x2 factorial ablation (v3_flat_only & v2_anchor) on Gemma Base")
    p_fac.add_argument("--hw", default="a100,l4,g4")
    p_fac.add_argument("--rounds", type=int, default=6)
    p_fac.add_argument("--model-id", default="google/gemma-4-E4B")
    p_fac.add_argument("--epochs", type=int, default=3)
    p_fac.add_argument("--lr", type=float, default=2e-4)
    p_fac.add_argument("--max-seq-len", type=int, default=1024)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "usage": cmd_usage,
        "stop-all": cmd_stop_all,
        "ping": cmd_ping,
        "smoke": cmd_smoke,
        "train": cmd_train,
        "eval": cmd_eval,
        "v3-ablation": cmd_v3_ablation,
        "stress-test": cmd_stress_test,
        "it-experiment": cmd_it_experiment,
        "resample-eval": cmd_resample_eval,
        "grpo-smoke": cmd_grpo_smoke,
        "v4-pipeline": cmd_v4_pipeline,
        "fresh-exploretom": cmd_fresh_exploretom,
        "qwen35-experiment": cmd_qwen35_experiment,
        "v5-neurosymbolic": cmd_v5_neurosymbolic,
        "it-control": cmd_it_control,
        "review-experiments": cmd_review_experiments,
        "tomi-eval": cmd_tomi_eval,
        "v3-factorial": cmd_v3_factorial,
    }
    asyncio.run(handlers[args.command](args))


if __name__ == "__main__":
    main()
