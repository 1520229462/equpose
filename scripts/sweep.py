#!/usr/bin/env python3
"""
EquiPoseV2 hyperparameter sweep scheduler.

Usage:
  cd /home/xjt/experiment/equpose
  python scripts/sweep.py --dry-run
  python scripts/sweep.py
  python scripts/sweep.py --setting S1-P1 --epochs 200
  python scripts/sweep.py --resume sweep_logs/sweep_xxx
  python scripts/sweep.py --resume sweep_logs/sweep_xxx --retry-no-early-stop
  python scripts/sweep.py --resume sweep_logs/sweep_xxx --retry-all
"""

import argparse
import itertools
import os
import subprocess
import sys
import time
import csv
import signal
from datetime import datetime
from pathlib import Path

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


SWEEP_CONFIG = {
    "pt_dim":         [192],
    "pt_layers":      [4],
    "pt_heads":       [8],
    "pt_neighbors":   [16],
    "v_global_dim":   [256],
    "setting":        ["S2-P1", "S2-P2", "S1-P1"],
}

FIXED_ARGS = {
    "epochs":               200,
    "batch_size":           32,
    "lr":                   1e-4,
    "weight_decay":         1e-5,
    "shrink_ratio":         1.0,
    "early_stop_patience":  20,
    "scheduler_patience":   5,
    "scheduler_factor":     0.5,
    "seed":                 3,
}

GPU_IDS = [0, 3, 4]
POLL_INTERVAL = 15

_script_dir = Path(__file__).resolve().parent  # scripts/
_base_dir = _script_dir.parent                  # equpose/
TRAIN_SCRIPT = str(_script_dir / "train.py")


# ============================================================================
# Utilities
# ============================================================================

def validate_combinations(combos):
    valid = []
    for c in combos:
        if c["pt_dim"] % c["pt_heads"] != 0:
            print(f"  [Skip] pt_dim={c['pt_dim']} not divisible by pt_heads={c['pt_heads']}")
            continue
        valid.append(c)
    return valid


def build_sweep_name(combo):
    setting = combo.get("setting", "S1-P1")
    name = (f"{setting}_D{combo['pt_dim']}_L{combo['pt_layers']}"
            f"_H{combo['pt_heads']}_K{combo['pt_neighbors']}"
            f"_Vg{combo['v_global_dim']}")
    return name


def is_experiment_done(sweep_root, sweep_name, check_early_stop=False):
    exp_dir = sweep_root / sweep_name
    if not exp_dir.exists():
        return False
    pths = list(exp_dir.glob("best_*.pth"))
    if not pths:
        return False
    if check_early_stop:
        log_file = exp_dir / "train.log"
        if log_file.exists():
            if "触发早停" not in log_file.read_text(encoding="utf-8"):
                print(f"  [Rerun] {sweep_name} (no early stop trigger)")
                return False
    return True


def build_command(combo, sweep_name, exp_dir):
    cmd = [
        sys.executable, "-u", TRAIN_SCRIPT,
        "--setting",             str(combo.get("setting", "S1-P1")),
        "--epochs",              str(FIXED_ARGS["epochs"]),
        "--batch_size",          str(FIXED_ARGS["batch_size"]),
        "--lr",                  str(FIXED_ARGS["lr"]),
        "--weight_decay",        str(FIXED_ARGS["weight_decay"]),
        "--shrink_ratio",        str(FIXED_ARGS["shrink_ratio"]),
        "--early_stop_patience", str(FIXED_ARGS["early_stop_patience"]),
        "--scheduler_patience",  str(FIXED_ARGS["scheduler_patience"]),
        "--scheduler_factor",    str(FIXED_ARGS["scheduler_factor"]),
        "--seed",                str(FIXED_ARGS["seed"]),
        "--pt_dim",              str(combo["pt_dim"]),
        "--pt_layers",           str(combo["pt_layers"]),
        "--pt_heads",            str(combo["pt_heads"]),
        "--pt_neighbors",        str(combo["pt_neighbors"]),
        "--v_global_dim",        str(combo["v_global_dim"]),
        "--save_dir",            str(exp_dir),
        "--resume",
        "--remark",              sweep_name,
    ]
    return cmd


# ============================================================================
# GPU Scheduler
# ============================================================================

class GPUScheduler:
    def __init__(self, gpu_ids, dry_run=False):
        self.gpu_ids = list(gpu_ids)
        self.dry_run = dry_run
        self.slots = {gpu: None for gpu in gpu_ids}
        self.slot_tasks = {gpu: None for gpu in gpu_ids}
        self.results = []
        self._running_procs = []
        signal.signal(signal.SIGINT, self._handle_sigint)
        signal.signal(signal.SIGTERM, self._handle_sigint)

    def _handle_sigint(self, signum, frame):
        print("\n[Interrupt] Stopping all subprocesses...")
        for proc in self._running_procs:
            if proc is not None and proc.poll() is None:
                proc.terminate()
        for proc in self._running_procs:
            if proc is not None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("[Interrupt] All stopped.")
        self._print_summary()
        sys.exit(1)

    def _free_slot_count(self):
        return sum(1 for v in self.slots.values() if v is None)

    def _get_free_gpu(self):
        for gpu, proc in self.slots.items():
            if proc is None:
                return gpu
        return None

    def launch(self, combo, sweep_name, exp_dir):
        gpu = self._get_free_gpu()
        if gpu is None:
            return None
        exp_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_command(combo, sweep_name, exp_dir)
        log_file = exp_dir / "train.log"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        if self.dry_run:
            print(f"  [DRY-RUN] GPU {gpu}: {sweep_name}")
            print(f"            {' '.join(cmd)}")
            self.slots[gpu] = "done"
            self.slot_tasks[gpu] = sweep_name
            return gpu

        print(f"  [Launch] GPU {gpu} <- {sweep_name}")
        with open(log_file, "w") as f:
            f.write(f"# Sweep: {sweep_name}\n")
            f.write(f"# CMD: {' '.join(cmd)}\n")
            f.write(f"# Time: {datetime.now()}\n")
            f.write(f"# GPU: {gpu}\n")
            f.write("=" * 70 + "\n")
            f.flush()
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                    env=env, cwd=str(_base_dir))
        proc._start_time = time.time()
        proc._sweep_name = sweep_name
        proc._gpu_id = gpu
        self.slots[gpu] = proc
        self.slot_tasks[gpu] = sweep_name
        self._running_procs.append(proc)
        return gpu

    def poll(self):
        finished = []
        for gpu, proc in list(self.slots.items()):
            if proc is None or proc == "done":
                continue
            ret = proc.poll()
            if ret is not None:
                duration = time.time() - proc._start_time
                status = "OK" if ret == 0 else f"FAIL({ret})"
                print(f"  [Done] GPU {gpu}: {proc._sweep_name}  {status}  "
                      f"{duration/60:.1f}min")
                self.results.append((proc._sweep_name, status, gpu, duration))
                self.slots[gpu] = None
                self.slot_tasks[gpu] = None
                self._running_procs.remove(proc)
                finished.append((proc._sweep_name, gpu, ret))
        return finished

    def all_done(self):
        return all(v is None for v in self.slots.values())

    def running_count(self):
        return sum(1 for v in self.slots.values() if v is not None and v != "done")

    def _print_summary(self):
        print("\n" + "=" * 70)
        print("Sweep Results")
        print("=" * 70)
        for name, status, gpu, dur in self.results:
            print(f"  {name:45s}  GPU {gpu}  {status:10s}  {dur/60:.1f}min")
        print("=" * 70)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="EquiPoseV2 Hyperparameter Sweep")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--retry-no-early-stop", action="store_true")
    parser.add_argument("--retry-all", action="store_true")
    parser.add_argument("--setting", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--shrink_ratio", type=float, default=None)
    args = parser.parse_args()

    for key in ["setting", "epochs", "batch_size", "lr", "shrink_ratio"]:
        val = getattr(args, key, None)
        if val is not None:
            FIXED_ARGS[key] = val

    if args.resume:
        sweep_root = Path(args.resume)
        if not sweep_root.is_absolute():
            sweep_root = _base_dir / sweep_root
        if not sweep_root.exists():
            print(f"[Error] resume dir not found: {sweep_root}")
            sys.exit(1)
        print(f"[Resume] {sweep_root}")
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        sweep_root = _base_dir / "sweep_logs" / f"sweep_ev2_{timestamp}"
        sweep_root.mkdir(parents=True, exist_ok=True)
        print(f"[New] sweep dir: {sweep_root}")

    keys = list(SWEEP_CONFIG.keys())
    values = [SWEEP_CONFIG[k] for k in keys]
    all_combos = [dict(zip(keys, v)) for v in itertools.product(*values)]
    all_combos = validate_combinations(all_combos)

    experiments = []
    skipped = 0
    skip_done = not args.retry_all
    for combo in all_combos:
        name = build_sweep_name(combo)
        if skip_done and is_experiment_done(sweep_root, name, args.retry_no_early_stop):
            print(f"[Skip] {name}")
            skipped += 1
            continue
        experiments.append((combo, name))

    print("=" * 70)
    print("EquiPoseV2 Hyperparameter Sweep")
    print("=" * 70)
    print(f"  Sweep dir:  {sweep_root}")
    print(f"  Config:     {SWEEP_CONFIG}")
    print(f"  Total: {len(all_combos)}  |  Skipped: {skipped}  |  To run: {len(experiments)}")
    print(f"  GPUs: {GPU_IDS}  |  Fixed: {FIXED_ARGS}")
    print("=" * 70)

    if not experiments:
        print("All experiments done.")
        return

    print("\nQueue:")
    for i, (combo, name) in enumerate(experiments):
        print(f"  {i+1:2d}. {name}")
    print()

    scheduler = GPUScheduler(GPU_IDS, dry_run=args.dry_run)
    queue = list(experiments)
    total = len(queue)
    launched = 0

    while queue and scheduler._free_slot_count() > 0:
        combo, name = queue.pop(0)
        exp_dir = sweep_root / name
        gpu = scheduler.launch(combo, name, exp_dir)
        if gpu is not None:
            launched += 1
        else:
            queue.insert(0, (combo, name))
            break

    print(f"Launched {launched}/{total}, queue left: {len(queue)}\n")

    while not scheduler.all_done():
        time.sleep(POLL_INTERVAL)
        finished = scheduler.poll()
        while queue and scheduler._free_slot_count() > 0:
            combo, name = queue.pop(0)
            exp_dir = sweep_root / name
            gpu = scheduler.launch(combo, name, exp_dir)
            if gpu is not None:
                launched += 1
            else:
                queue.insert(0, (combo, name))
                break
        if not scheduler.all_done():
            running_names = [
                scheduler.slot_tasks[g] for g in GPU_IDS
                if scheduler.slots[g] is not None and scheduler.slots[g] != "done"
            ]
            print(f"  [Status] Running: {scheduler.running_count()}/{len(GPU_IDS)}, "
                  f"Queue: {len(queue)}  |  {', '.join(running_names)}")

    scheduler.poll()
    scheduler._print_summary()

    csv_path = sweep_root / "sweep_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "status", "gpu", "duration_min"])
        for name, status, gpu, dur in scheduler.results:
            writer.writerow([name, status, gpu, f"{dur/60:.1f}"])
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
