"""
Orchestrator script to spawn and manage parallel summarizer worker processes using profile configurations.
"""

import argparse
import collections
import json
import logging
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm


# configure orchestrator logging with sentence case formatting.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [Orchestrator] - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def sanitize_model_name(model_name_or_path: str) -> str:
    """Convert a model name, path, or profile name into a clean filesystem-friendly string."""
    name = Path(model_name_or_path).name if "/" in model_name_or_path or "\\" in model_name_or_path else model_name_or_path
    clean_name = re.sub(r"[^\w\-\.]", "_", name)
    return clean_name.lower()


def load_profile_configuration(config_file: Path, profile_name: str) -> Dict[str, any]:
    """Load profile configuration dictionary from the JSON configuration file."""
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as file:
        configs = json.load(file)

    if profile_name not in configs:
        available = ", ".join(sorted(configs.keys()))
        raise KeyError(
            f"Profile '{profile_name}' not found in {config_file}. Available profiles: {available}"
        )

    return configs[profile_name]


def find_pending_subfolders(
    data_dir: Path,
    output_dir: Path,
    profile_tag: str,
    overwrite: bool = False,
) -> List[str]:
    """Scan data_dir and identify subfolders that do not yet have a completed summary.txt."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {data_dir}")

    pending: List[str] = []
    completed: List[str] = []

    for item in sorted(data_dir.iterdir()):
        if not item.is_dir():
            continue

        folder_name = item.name
        summary_file = output_dir / profile_tag / folder_name / "summary.txt"

        if not overwrite and summary_file.exists() and summary_file.stat().st_size > 0:
            completed.append(folder_name)
        else:
            pending.append(folder_name)

    logger.info(
        f"Scan complete. Total subfolders: {len(pending) + len(completed)}, "
        f"already completed: {len(completed)}, pending processing: {len(pending)}."
    )
    return pending


def worker_stdout_reader(
    worker_id: int,
    proc: subprocess.Popen,
    response_queue: queue.Queue,
) -> None:
    """Read lines from worker stdout and forward them to the central response queue."""
    try:
        for line in iter(proc.stdout.readline, ""):
            line_str = line.strip()
            if line_str:
                response_queue.put((worker_id, line_str))
    except Exception as err:
        logger.warning(f"Worker {worker_id} stream read error: {err}")
    finally:
        if proc.stdout:
            proc.stdout.close()


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the launch orchestrator."""
    parser = argparse.ArgumentParser(
        description="Launch orchestrator that spawns summarizer worker processes using profile configurations."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="qwen2.5-7b-instruct",
        help="Profile name in summarizer_configurations.json defining model and run parameters.",
    )
    parser.add_argument(
        "--num_subtasks",
        type=int,
        default=2,
        help="Number of parallel summarizer worker processes to spawn.",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default="summarizer_configurations.json",
        help="Path to the JSON file containing profile configurations.",
    )
    return parser.parse_args()


def main() -> None:
    """Coordinate worker spawning, sequential task assignment, and progress tracking."""
    args = parse_arguments()
    config_path = Path(args.config_file)

    # 1. Load configuration from profile in summarizer_configurations.json.
    profile_cfg = load_profile_configuration(config_path, args.profile)
    logger.info(f"Loaded profile configuration for '{args.profile}': {profile_cfg}")

    data_dir_str = profile_cfg.get("data_dir", "textdata")
    output_dir_str = profile_cfg.get("output_dir", "summaries")
    overwrite_flag = profile_cfg.get("overwrite", False)

    data_path = Path(data_dir_str)
    output_path = Path(output_dir_str)

    # profile name is used as the directory tag under output_dir.
    profile_tag = sanitize_model_name(args.profile)

    # 2. Identify all subfolders needing summarization for this profile.
    pending_list = find_pending_subfolders(
        data_dir=data_path,
        output_dir=output_path,
        profile_tag=profile_tag,
        overwrite=overwrite_flag,
    )

    if not pending_list:
        logger.info(f"All subfolders are already summarized for profile '{args.profile}'. No work required.")
        return

    task_queue = collections.deque(pending_list)
    total_tasks = len(pending_list)

    # determine how many workers to spawn.
    num_workers = min(args.num_subtasks, total_tasks)
    logger.info(f"Initiating {num_workers} worker process(es) for profile '{args.profile}'.")

    # structures to manage worker processes and communication.
    worker_processes: Dict[int, subprocess.Popen] = {}
    response_queue: queue.Queue = queue.Queue()
    python_executable = sys.executable

    # base worker command (each worker negotiates its own GPU via utilities.gpu_manager).
    base_cmd = [
        python_executable,
        "-m",
        "utilities.summarize_textdata",
        "--daemon",
        "--profile", args.profile,
        "--config_file", str(config_path),
    ]

    # 3. Staggered worker spawning: wait for each worker to negotiate GPU and become ready.
    ready_workers: List[int] = []
    project_root = str(Path(__file__).resolve().parent)

    for worker_id in range(num_workers):
        logger.info(f"Spawning worker process {worker_id + 1}/{num_workers}...")
        proc = subprocess.Popen(
            base_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=project_root,
        )
        worker_processes[worker_id] = proc

        # start background reader thread for this worker's stdout.
        reader_thread = threading.Thread(
            target=worker_stdout_reader,
            args=(worker_id, proc, response_queue),
            daemon=True,
        )
        reader_thread.start()

        # wait for this worker to negotiate GPU and signal readiness before launching the next.
        worker_ready = False
        start_wait_time = time.time()
        timeout_seconds = 600.0
        worker_output_lines: List[str] = []

        while time.time() - start_wait_time < timeout_seconds:
            try:
                msg_worker_id, line = response_queue.get(timeout=1.0)
                worker_output_lines.append(f"[Worker {msg_worker_id + 1}] {line}")
                if msg_worker_id == worker_id and "[STATUS] READY" in line:
                    logger.info(f"Worker {worker_id + 1} is ready and model is loaded.")
                    ready_workers.append(worker_id)
                    worker_ready = True
                    break
                else:
                    logger.info(f"[Worker {msg_worker_id + 1}] {line}")
            except queue.Empty:
                if proc.poll() is not None:
                    # drain any remaining output lines.
                    while not response_queue.empty():
                        try:
                            wid, line = response_queue.get_nowait()
                            worker_output_lines.append(f"[Worker {wid + 1}] {line}")
                            logger.info(f"[Worker {wid + 1}] {line}")
                        except queue.Empty:
                            break
                    logger.error(f"Worker {worker_id + 1} exited prematurely with return code {proc.returncode}.")
                    break

        if not worker_ready:
            logger.warning(f"Worker {worker_id + 1} failed to signal ready state within timeout.")

    if not ready_workers:
        logger.error("No worker processes successfully initialized. Terminating orchestrator.")
        return

    logger.info(f"Active worker pool ready ({len(ready_workers)} workers). Starting dynamic task dispatch.")

    # 4. Dynamic work distribution loop.
    progress_bar = tqdm(
        total=total_tasks,
        desc=f"Summarizing [{args.profile}]",
        unit="folder",
        dynamic_ncols=True,
    )
    active_worker_count = len(ready_workers)
    completed_count = 0
    failed_count = 0

    # send initial task to each ready worker.
    for worker_id in ready_workers:
        if task_queue:
            task = task_queue.popleft()
            proc = worker_processes[worker_id]
            proc.stdin.write(f"{task}\n")
            proc.stdin.flush()
        else:
            # no more tasks: instruct worker to exit.
            proc = worker_processes[worker_id]
            proc.stdin.write("[COMMAND] EXIT\n")
            proc.stdin.flush()
            active_worker_count -= 1

    # process responses and feed subsequent tasks as workers finish.
    while active_worker_count > 0:
        try:
            msg_worker_id, line = response_queue.get(timeout=1.0)
        except queue.Empty:
            # check if any workers crashed.
            for wid, proc in list(worker_processes.items()):
                if proc.poll() is not None and wid in ready_workers:
                    logger.warning(f"Worker {wid + 1} terminated unexpectedly.")
                    ready_workers.remove(wid)
                    active_worker_count = max(0, active_worker_count - 1)
            continue

        if "[STATUS] COMPLETED" in line:
            parts = line.split()
            finished_folder = parts[2] if len(parts) > 2 else "unknown"
            completed_count += 1
            progress_bar.update(1)
            progress_bar.set_postfix({"last_done": finished_folder})

            # assign next task if available.
            proc = worker_processes[msg_worker_id]
            if task_queue:
                next_task = task_queue.popleft()
                proc.stdin.write(f"{next_task}\n")
                proc.stdin.flush()
            else:
                proc.stdin.write("[COMMAND] EXIT\n")
                proc.stdin.flush()
                active_worker_count -= 1

        elif "[STATUS] SKIPPED" in line:
            completed_count += 1
            progress_bar.update(1)

            proc = worker_processes[msg_worker_id]
            if task_queue:
                next_task = task_queue.popleft()
                proc.stdin.write(f"{next_task}\n")
                proc.stdin.flush()
            else:
                proc.stdin.write("[COMMAND] EXIT\n")
                proc.stdin.flush()
                active_worker_count -= 1

        elif "[STATUS] ERROR" in line:
            failed_count += 1
            progress_bar.update(1)
            logger.warning(f"Worker {msg_worker_id + 1} reported an error: {line}")

            proc = worker_processes[msg_worker_id]
            if task_queue:
                next_task = task_queue.popleft()
                proc.stdin.write(f"{next_task}\n")
                proc.stdin.flush()
            else:
                proc.stdin.write("[COMMAND] EXIT\n")
                proc.stdin.flush()
                active_worker_count -= 1

        else:
            logger.info(f"[Worker {msg_worker_id + 1}] {line}")

    progress_bar.close()

    # 5. Wait for all subprocesses to exit cleanly.
    for wid, proc in worker_processes.items():
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    logger.info(
        f"All tasks processed for profile '{args.profile}'. Completed: {completed_count}, "
        f"Failed: {failed_count}, Total queued: {total_tasks}."
    )


if __name__ == "__main__":
    main()
