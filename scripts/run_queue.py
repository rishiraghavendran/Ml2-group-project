import argparse
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from scripts.make_configs import make_grid_configs
from scripts.select_best_lr import select_learning_rates
from src.train.plan import config_path, load_plan, planned_runs, read_summary, update_overview
from src.train.settings import root_folder

LOCK = threading.Lock()


def available_slots(jobs):
    n_gpus = torch.cuda.device_count()
    if n_gpus:
        return [str(index) for index in range(min(n_gpus, jobs or n_gpus))]
    return [None] * (jobs or 1)


def run_one(plan, run_name, slots, drop_last):
    slot = slots.get()
    try:
        environment = dict(os.environ, PYTHONUNBUFFERED="1")
        if slot is not None:
            environment["CUDA_VISIBLE_DEVICES"] = slot
        command = [sys.executable, "-m", "src.train.train", "--config", str(config_path(plan, run_name))]
        output_root = root_folder("OUTPUT_ROOT")
        log_path = output_root / "logs" / f"{run_name}.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as log:
            process = subprocess.Popen(
                command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in process.stdout:
                log.write(line)
                if line.startswith(f"{run_name}:"):
                    with LOCK:
                        print(line, end="", flush=True)
            code = process.wait()
        succeeded = code == 0 and read_summary(run_name) is not None
        if succeeded and drop_last:
            (output_root / "checkpoints" / run_name / "last.pt").unlink(missing_ok=True)
        with LOCK:
            if not succeeded:
                tail = "\n".join(log_path.read_text().splitlines()[-5:])
                print(f"{run_name}: FAILED, exit code {code}\n{tail}", flush=True)
            update_overview(plan)
        return succeeded
    finally:
        slots.put(slot)


def run_stage(plan, stage, models, jobs=None, drop_last=False):
    names = [run["run_name"] for model in models for run in planned_runs(plan, stage, model)]
    update_overview(plan)
    slots = queue.Queue()
    devices = available_slots(jobs)
    for slot in devices:
        slots.put(slot)
    print(f"{stage}: {len(names)} runs, {len(devices)} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = list(pool.map(lambda name: run_one(plan, name, slots, drop_last), names))
    return [name for name, succeeded in zip(names, results) if not succeeded]


def run_plan(plan, stage="all", jobs=None, accept_edge=(), drop_last=False):
    failed = []
    if stage in ("all", "grid"):
        make_grid_configs(plan)
        failed += run_stage(plan, "grid", plan["learning_rates"], jobs, drop_last)
    ready = select_learning_rates(plan, accept_edge)
    if stage in ("all", "remaining") and ready:
        failed += run_stage(plan, "remaining", ready, jobs, drop_last)
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stage", choices=["all", "grid", "remaining"], default="all")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--accept-edge", nargs="*", default=[])
    parser.add_argument("--drop-last", action="store_true")
    arguments = parser.parse_args()
    failed = run_plan(
        load_plan(arguments.plan), arguments.stage, arguments.jobs,
        arguments.accept_edge, arguments.drop_last,
    )
    print(f"failed runs: {failed}" if failed else "no failed runs")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
