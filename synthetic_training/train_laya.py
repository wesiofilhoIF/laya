from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil

from .config import SETTINGS
from .validate_dataset import validate_file


def _gpu_sample() -> dict | None:
    try:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=5).strip().splitlines()[0]
        used, total, temp, util, watts = [part.strip() for part in raw.split(",")]
        return {"vram_used_mib": int(used), "vram_total_mib": int(total), "temperature_c": float(temp), "utilization_pct": int(util), "power_w": float(watts)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _hub_gpu_residents() -> dict:
    response = httpx.get(f"{SETTINGS.hub_url.rstrip('/')}/health", timeout=8)
    response.raise_for_status()
    active = response.json().get("vram_active", {})
    keys = ("polystrata_loaded", "llama_swap_loaded", "vllm_swap_loaded", "kobold_swap_loaded", "strata_loaded", "strata_loaded_by_service", "ninfer_loaded", "ninfer_loaded_by_service")
    return {key: active.get(key) for key in keys if active.get(key)}


def _saved_teacher_id() -> str | None:
    path = SETTINGS.rag_root / "training_state.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("teacher", {}).get("selected")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _save_state(**updates):
    path = SETTINGS.rag_root / "training_state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {"schema_version": 1}
    state.update(updates)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare_gpu(teacher_id: str | None = None, min_free_mib: int = 9500) -> dict:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to fall back to CPU")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("no CUDA device is visible")
    gpu = _gpu_sample()
    if not gpu:
        raise RuntimeError("nvidia-smi could not report GPU telemetry")
    try:
        comfy = httpx.get("http://127.0.0.1:8188/queue", timeout=5)
        comfy.raise_for_status()
        queue_state = comfy.json()
        if not isinstance(queue_state, dict) or not {'queue_running', 'queue_pending'} <= queue_state.keys():
            raise RuntimeError("ComfyUI queue response is incomplete")
        if queue_state['queue_running'] or queue_state['queue_pending']:
            raise RuntimeError("ComfyUI has active or queued work; refusing GPU training")
    except httpx.HTTPError as exc:
        raise RuntimeError("cannot verify ComfyUI queue before GPU training") from exc
    teacher_id = teacher_id or _saved_teacher_id()
    residents = _hub_gpu_residents()
    if residents:
        all_ids = set()
        def collect(value):
            if isinstance(value, str):
                all_ids.add(value)
            elif isinstance(value, dict):
                for nested in value.values():
                    collect(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    collect(nested)
        collect(residents)
        if teacher_id and teacher_id in all_ids and all_ids == {teacher_id}:
            response = httpx.post(f"{SETTINGS.hub_url.rstrip('/')}/v1/vram/unload", json={}, timeout=45)
            response.raise_for_status()
            time.sleep(3)
            residents = _hub_gpu_residents()
            gpu = _gpu_sample()
            if residents:
                raise RuntimeError(f"Hub unload returned but GPU engines remain resident: {json.dumps(residents)}")
        else:
            raise RuntimeError(f"Hub reports GPU model residents; will not unload unrelated engines: {json.dumps(residents)}")
    free = gpu["vram_total_mib"] - gpu["vram_used_mib"]
    if free < min_free_mib:
        raise RuntimeError(f"only {free} MiB VRAM free (need at least {min_free_mib} MiB); refusing training")
    return {"gpu": gpu, "hub_gpu_residents": residents}


def _command(data: Path, validation: Path, out: Path, args) -> list[str]:
    local_trainer = Path(sys.executable).parent / "laya-train"
    trainer = str(local_trainer) if local_trainer.is_file() else shutil.which("laya-train")
    if not trainer:
        raise RuntimeError("laya-train is not installed in this uv environment")
    help_text = subprocess.check_output([trainer, "--help"], text=True, stderr=subprocess.STDOUT, timeout=15)
    required = ("--data", "--base", "--out", "--device", "--epochs", "--micro-batch", "--grad-accum", "--max-len", "--loss", "--eval-data", "--seed")
    missing = [flag for flag in required if flag not in help_text]
    if missing:
        raise RuntimeError(f"installed laya-train does not document required options: {missing}")
    return [trainer, "--data", str(data), "--base", "multilingual", "--out", str(out), "--device", "cuda", "--epochs", str(args.epochs), "--micro-batch", str(args.micro_batch), "--grad-accum", str(args.grad_accum), "--max-len", str(args.max_len), "--loss", args.loss, "--eval-data", str(validation), "--seed", str(args.seed)]


def run_training(args) -> dict:
    data = Path(args.data).resolve()
    validation = Path(args.validation).resolve()
    out = Path(args.out).resolve()
    for path in (data, validation):
        report = validate_file(path)
        if not report["valid"]:
            raise RuntimeError(f"dataset invalid: {path} ({len(report['errors'])} schema errors)")
    command = _command(data, validation, out, args)
    if args.instrument_steps and args.dry_run:
        raise ValueError('step instrumentation is only meaningful for a real training run')
    if args.dry_run:
        if "--dry-run" not in subprocess.check_output([command[0], "--help"], text=True, stderr=subprocess.STDOUT, timeout=15):
            raise RuntimeError("installed laya-train does not document --dry-run")
        dry_command = [*command, "--dry-run"]
        completed = subprocess.run(dry_command, capture_output=True, text=True, timeout=300)
        result = {"dry_run": True, "command": dry_command, "return_code": completed.returncode, "stdout": completed.stdout[-8000:], "stderr": completed.stderr[-4000:], "train_examples": validate_file(data)["examples"], "validation_examples": validate_file(validation)["examples"]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if completed.returncode:
            raise RuntimeError(f"official laya-train --dry-run failed with exit code {completed.returncode}")
        return result

    if args.instrument_steps:
        counts_path = SETTINGS.benchmark_root / f'training-{args.run_name}-steps.json'
        if counts_path.exists():
            raise FileExistsError(f'refusing to overwrite optimizer-step counts: {counts_path}')
        command = [sys.executable, '-m', 'synthetic_training.instrumented_train', '--counts', str(counts_path), '--', *command[1:]]
    else:
        counts_path = None
    before = prepare_gpu(args.teacher_id)
    out.mkdir(parents=True, exist_ok=True)
    log_path = SETTINGS.benchmark_root / f"training-{args.run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict] = []
    started = time.monotonic()
    peak_rss = 0
    epoch_losses = []
    epoch_end_times = []
    train_items = None
    planned_updates = None
    last_checkpoint = None
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] COMMAND {json.dumps(command)}\n")
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")})
        proc = psutil.Process(process.pid)
        lines: queue.Queue = queue.Queue()
        def read_output():
            try:
                for output_line in process.stdout:
                    lines.put(output_line)
            finally:
                lines.put(None)
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        last_persist = 0.0
        output_closed = False
        try:
            while process.poll() is None or not output_closed:
                sample = _gpu_sample()
                if sample:
                    samples.append({"elapsed_s": round(time.monotonic() - started, 2), **sample})
                try:
                    rss = proc.memory_info().rss + sum(child.memory_info().rss for child in proc.children(recursive=True) if child.is_running())
                    peak_rss = max(peak_rss, rss)
                except psutil.Error:
                    pass
                if (out / "checkpoint_latest").exists():
                    last_checkpoint = str(out / "checkpoint_latest")
                try:
                    line = lines.get(timeout=0.8)
                except queue.Empty:
                    line = ""
                if line is None:
                    output_closed = True
                elif line:
                    log.write(line)
                    log.flush()
                    match = re.search(r"epoch\s+\d+/\d+\s+mean loss\s+([0-9]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
                    if match:
                        epoch_losses.append(float(match.group(1)))
                        epoch_end_times.append(round(time.monotonic() - started, 2))
                    item_match = re.search(r"train items (\d+), calibration items", line)
                    if item_match:
                        train_items = int(item_match.group(1))
                    budget_match = re.search(r"(\d+) optimizer updates over", line)
                    if budget_match:
                        planned_updates = int(budget_match.group(1))
                if time.monotonic() - last_persist > 5:
                    _save_state(phase="gpu_training", status="in_progress", training={"started": True, "run_name": args.run_name, "checkpoint": last_checkpoint, "epochs_completed": len(epoch_losses), "telemetry_samples": len(samples)})
                    last_persist = time.monotonic()
            return_code = process.wait()
        except KeyboardInterrupt:
            log.write("\nInterrupted; keeping trainer checkpoint and log.\n")
            process.terminate()
            process.wait(timeout=20)
            raise
    after = _gpu_sample()
    result = {
        "run_name": args.run_name,
        "base": "multilingual",
        "full_encoder_finetune": True,
        "device": "cuda",
        "loss": args.loss,
        "epochs": args.epochs,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "seed": args.seed,
        "return_code": return_code,
        "elapsed_s": round(time.monotonic() - started, 2),
        "peak_rss_mib": round(peak_rss / (1024 * 1024), 1),
        "gpu_before": before["gpu"],
        "gpu_after": after,
        "gpu_peak_vram_used_mib": max((s["vram_used_mib"] for s in samples), default=None),
        "gpu_peak_temperature_c": max((s["temperature_c"] for s in samples), default=None),
        "gpu_max_utilization_pct": max((s["utilization_pct"] for s in samples), default=None),
        "telemetry_samples": len(samples),
        "epoch_loss_lines": epoch_losses,
        "epoch_end_elapsed_s": epoch_end_times,
        "epoch_intervals_including_checkpoint_s": [round(b - a, 2) for a, b in zip(epoch_end_times, epoch_end_times[1:])],
        "training_items_per_epoch": train_items,
        "planned_optimizer_updates": planned_updates,
        "observed_step_counts": json.loads(counts_path.read_text()) if counts_path and counts_path.exists() else None,
        "overall_training_items_per_s": round(train_items * len(epoch_losses) / (time.monotonic() - started), 3) if train_items and epoch_losses else None,
        "checkpoint": last_checkpoint,
        "log": str(log_path),
        "command": command,
    }
    result_path = SETTINGS.benchmark_root / f"training-{args.run_name}.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if return_code:
        _save_state(phase="gpu_training_failed", status="needs_attention", training={"started": True, "run_name": args.run_name, "checkpoint": last_checkpoint, "epochs_completed": len(epoch_losses), "return_code": return_code})
        raise RuntimeError(f"laya-train exited {return_code}; checkpoint/log preserved at {out} and {log_path}")
    _save_state(phase="pilot_training_complete", status="in_progress", training={"started": True, "run_name": args.run_name, "checkpoint": last_checkpoint or str(out), "epochs_completed": args.epochs, "return_code": 0, "loss": args.loss, "seed": args.seed, "result": str(result_path)})
    return result


def run_with_oom_recovery(args):
    """Retry CUDA OOM in fresh directories; keep failed outputs and checkpoints."""
    current = argparse.Namespace(**vars(args))
    root_out, root_name = Path(args.out), args.run_name
    for attempt in range(args.oom_retries + 1):
        log_path = SETTINGS.benchmark_root / f"training-{current.run_name}.log"
        start = log_path.stat().st_size if log_path.exists() else 0
        try:
            return run_training(current)
        except RuntimeError:
            if current.dry_run or attempt == args.oom_retries or not log_path.exists():
                raise
            with log_path.open('rb') as log:
                log.seek(start)
                output = log.read().decode('utf-8', errors='replace')
            if not re.search(r'(CUDA out of memory|(?:torch\.)?(?:cuda\.)?OutOfMemoryError)', output, re.IGNORECASE):
                raise
            if current.micro_batch > 1:
                previous = current.micro_batch
                current.micro_batch = max(1, previous // 2)
                current.grad_accum = math.ceil(current.grad_accum * previous / current.micro_batch)
            elif current.max_len > 384:
                current.max_len = 384
            else:
                raise
            suffix = attempt + 1
            candidate = root_out.with_name(f'{root_out.name}-oom-retry-{suffix}')
            while candidate.exists():
                suffix += 1
                candidate = root_out.with_name(f'{root_out.name}-oom-retry-{suffix}')
            current.out = str(candidate)
            current.run_name = f'{root_name}-oom-retry-{suffix}'
            print(f'CUDA OOM: retrying from base in {candidate}; micro_batch={current.micro_batch}, '
                  f'grad_accum={current.grad_accum}, max_len={current.max_len}', flush=True)
    raise RuntimeError('CUDA OOM recovery exhausted')


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the official laya-train CLI with CUDA telemetry and safety gates.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--out", default=str(SETTINGS.rag_root / "models/laya/pilot"))
    parser.add_argument("--teacher-id", default=None)
    parser.add_argument("--run-name", default="pilot")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--loss", choices=("soft-ce", "rlcd"), default="soft-ce")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--instrument-steps", action="store_true")
    parser.add_argument("--oom-retries", type=int, choices=(0, 1, 2), default=2)
    args = parser.parse_args(argv)
    print(json.dumps(run_with_oom_recovery(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
