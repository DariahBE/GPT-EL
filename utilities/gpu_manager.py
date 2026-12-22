"""Convenience utility that uses nvidia-smi to verify, restrict, and release GPU resources."""

import functools
import gc
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

# kernel-wide state tracking active GPU limits, locked devices, and original torch.cuda functions.
_ACTIVE_GPU_LIMIT: Optional[int] = None
_KERNEL_LOCKED_PHYSICAL_GPUS: Optional[List[int]] = None
_KERNEL_LOCK_APPLIED: bool = False
_TORCH_LOGICAL_GPUS: Optional[List[int]] = None
_CUDA_RESTRICTED_VIA_ENV: bool = False
_CUDA_DRIVER_INITIALIZED: bool = False
_TORCH_PATCHED: bool = False
_ORIG_DEVICE_COUNT = None
_ORIG_SET_DEVICE = None
_ORIG_CURRENT_DEVICE = None
_ORIG_MEM_GET_INFO = None
_ORIG_GET_DEVICE_PROPERTIES = None
_LAST_GPU_EVALUATION: Optional[Dict[str, Any]] = None


def _is_torch_cuda_initialized() -> bool:
    """Check whether torch.cuda has already initialized a context without triggering initialization."""
    global _CUDA_DRIVER_INITIALIZED
    if _CUDA_DRIVER_INITIALIZED:
        return True
    if "torch" not in sys.modules:
        return False
    try:
        import torch
        if hasattr(torch, "cuda") and torch.cuda.is_initialized():
            _CUDA_DRIVER_INITIALIZED = True
            return True
    except Exception:
        pass
    return False


def _clamp_cuda_device(device: Any) -> Any:
    """Clamp a CUDA device specifier so it never exceeds the active GPU limit or uses unauthorized devices."""
    global _TORCH_LOGICAL_GPUS, _ACTIVE_GPU_LIMIT

    if not _TORCH_LOGICAL_GPUS:
        if _ACTIVE_GPU_LIMIT is None or _ACTIVE_GPU_LIMIT <= 0:
            return device
        if isinstance(device, int):
            return 0 if (device < 0 or device >= _ACTIVE_GPU_LIMIT) else device
        if isinstance(device, str) and device.startswith("cuda:"):
            try:
                idx = int(device.split(":", 1)[1])
                if idx < 0 or idx >= _ACTIVE_GPU_LIMIT:
                    return "cuda:0"
            except Exception:
                pass
            return device
        if "torch" in sys.modules:
            try:
                import torch
                if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
                    if device.index < 0 or device.index >= _ACTIVE_GPU_LIMIT:
                        return torch.device("cuda:0")
            except Exception:
                pass
        return device

    primary_dev = _TORCH_LOGICAL_GPUS[0]
    allowed_set = set(_TORCH_LOGICAL_GPUS)

    if isinstance(device, int):
        return device if device in allowed_set else primary_dev
    if isinstance(device, str) and device.startswith("cuda:"):
        try:
            idx = int(device.split(":", 1)[1])
            if idx in allowed_set:
                return device
        except Exception:
            pass
        return f"cuda:{primary_dev}"
    if "torch" in sys.modules:
        try:
            import torch
            if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
                if device.index in allowed_set:
                    return device
                return torch.device(f"cuda:{primary_dev}")
        except Exception:
            pass
    return device


def _install_torch_cuda_limit_patch() -> None:
    """Monkeypatch torch.cuda device discovery and selection functions to enforce the kernel GPU limit."""
    global _TORCH_PATCHED, _ORIG_DEVICE_COUNT, _ORIG_SET_DEVICE, _ORIG_CURRENT_DEVICE, _ORIG_MEM_GET_INFO, _ORIG_GET_DEVICE_PROPERTIES
    if _TORCH_PATCHED:
        return
    try:
        import torch
        if not hasattr(torch, "cuda"):
            return

        _ORIG_DEVICE_COUNT = torch.cuda.device_count
        _ORIG_SET_DEVICE = torch.cuda.set_device
        _ORIG_CURRENT_DEVICE = getattr(torch.cuda, "current_device", None)
        _ORIG_MEM_GET_INFO = getattr(torch.cuda, "mem_get_info", None)
        _ORIG_GET_DEVICE_PROPERTIES = getattr(torch.cuda, "get_device_properties", None)

        @functools.wraps(_ORIG_DEVICE_COUNT)
        def _patched_device_count() -> int:
            global _CUDA_DRIVER_INITIALIZED
            _CUDA_DRIVER_INITIALIZED = True
            raw_count = _ORIG_DEVICE_COUNT()
            if _CUDA_RESTRICTED_VIA_ENV:
                if _TORCH_LOGICAL_GPUS:
                    return min(len(_TORCH_LOGICAL_GPUS), raw_count)
                if _ACTIVE_GPU_LIMIT is not None and _ACTIVE_GPU_LIMIT > 0:
                    return min(_ACTIVE_GPU_LIMIT, raw_count)
            return raw_count

        if hasattr(_ORIG_DEVICE_COUNT, "cache_clear"):
            _patched_device_count.cache_clear = _ORIG_DEVICE_COUNT.cache_clear

        @functools.wraps(_ORIG_SET_DEVICE)
        def _patched_set_device(device: Any) -> None:
            global _CUDA_DRIVER_INITIALIZED
            _CUDA_DRIVER_INITIALIZED = True
            clamped = _clamp_cuda_device(device)
            return _ORIG_SET_DEVICE(clamped)

        torch.cuda.device_count = _patched_device_count
        torch.cuda.set_device = _patched_set_device

        if _ORIG_CURRENT_DEVICE is not None:
            @functools.wraps(_ORIG_CURRENT_DEVICE)
            def _patched_current_device() -> int:
                global _CUDA_DRIVER_INITIALIZED
                _CUDA_DRIVER_INITIALIZED = True
                if _TORCH_LOGICAL_GPUS:
                    raw_dev = _ORIG_CURRENT_DEVICE()
                    if raw_dev not in set(_TORCH_LOGICAL_GPUS):
                        return _TORCH_LOGICAL_GPUS[0]
                    return raw_dev
                return _ORIG_CURRENT_DEVICE()

            torch.cuda.current_device = _patched_current_device

        if _ORIG_MEM_GET_INFO is not None:
            @functools.wraps(_ORIG_MEM_GET_INFO)
            def _patched_mem_get_info(device: Any = None) -> Tuple[int, int]:
                global _CUDA_DRIVER_INITIALIZED
                _CUDA_DRIVER_INITIALIZED = True
                if device is not None:
                    device = _clamp_cuda_device(device)
                elif _TORCH_LOGICAL_GPUS:
                    device = _TORCH_LOGICAL_GPUS[0]
                return _ORIG_MEM_GET_INFO(device)

            torch.cuda.mem_get_info = _patched_mem_get_info

        if _ORIG_GET_DEVICE_PROPERTIES is not None:
            @functools.wraps(_ORIG_GET_DEVICE_PROPERTIES)
            def _patched_get_device_properties(device: Any) -> Any:
                global _CUDA_DRIVER_INITIALIZED
                _CUDA_DRIVER_INITIALIZED = True
                clamped = _clamp_cuda_device(device)
                return _ORIG_GET_DEVICE_PROPERTIES(clamped)

            torch.cuda.get_device_properties = _patched_get_device_properties

        _TORCH_PATCHED = True
    except Exception:
        pass


def _detect_running_gpu_processes(uuid_to_idx: Dict[str, int]) -> Dict[int, List[Dict[str, Any]]]:
    """Discover running compute and graphics processes on each physical GPU via multiple detection strategies."""
    results: Dict[int, List[Dict[str, Any]]] = {}
    current_pid = os.getpid()

    def add_proc(gpu_idx: int, pid: int, used_mem: float, name: str, source: str) -> None:
        if gpu_idx not in results:
            results[gpu_idx] = []
        for existing in results[gpu_idx]:
            if existing["pid"] == pid:
                if used_mem > existing.get("used_mem", 0.0):
                    existing["used_mem"] = used_mem
                if name and not existing.get("name"):
                    existing["name"] = name
                return
        results[gpu_idx].append({
            "pid": pid,
            "used_mem": used_mem,
            "name": name,
            "is_self": (pid == current_pid),
            "source": source,
        })

    # Strategy 1: nvidia-smi pmon (Process Monitor).
    # pmon queries active compute and graphics processes directly per GPU index.
    try:
        pmon_cmd = ["nvidia-smi", "pmon", "-c", "1"]
        pmon_out = subprocess.check_output(pmon_cmd, encoding="utf-8", timeout=5, stderr=subprocess.DEVNULL)
        for line in pmon_out.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                g_idx = int(parts[0])
                pid = int(parts[1])
                cmd = parts[-1] if len(parts) > 2 else "app"
                if cmd != "-":
                    add_proc(g_idx, pid, 0.0, cmd, "pmon")
    except Exception:
        pass

    # Strategy 2: nvidia-smi XML process list (-q -x).
    try:
        xml_cmd = ["nvidia-smi", "-q", "-x"]
        xml_out = subprocess.check_output(xml_cmd, encoding="utf-8", timeout=5, stderr=subprocess.DEVNULL)
        root = ET.fromstring(xml_out)
        for i, gpu_node in enumerate(root.findall("gpu")):
            uuid_el = gpu_node.find("uuid")
            g_idx = None
            if uuid_el is not None and uuid_el.text:
                u_str = uuid_el.text.strip()
                if u_str in uuid_to_idx:
                    g_idx = uuid_to_idx[u_str]
            if g_idx is None:
                g_idx = i
            procs_node = gpu_node.find("processes")
            if procs_node is not None:
                for p_info in procs_node.findall("process_info"):
                    pid_el = p_info.find("pid")
                    name_el = p_info.find("process_name")
                    mem_el = p_info.find("used_memory")
                    if pid_el is not None and pid_el.text and pid_el.text.strip().isdigit():
                        pid = int(pid_el.text.strip())
                        name = name_el.text.strip() if (name_el is not None and name_el.text) else "process"
                        mem_val = 0.0
                        if mem_el is not None and mem_el.text:
                            m_match = re.search(r"(\d+)", mem_el.text)
                            if m_match:
                                mem_val = float(m_match.group(1))
                        add_proc(g_idx, pid, mem_val, name, "xml")
    except Exception:
        pass

    # Strategy 3: nvidia-smi --query-compute-apps and --query-graphics-apps.
    for query_flag in ("--query-compute-apps", "--query-graphics-apps"):
        try:
            apps_cmd = [
                "nvidia-smi",
                f"{query_flag}=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ]
            apps_out = subprocess.check_output(apps_cmd, encoding="utf-8", timeout=5, stderr=subprocess.DEVNULL)
            for line in apps_out.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    uuid = parts[0]
                    pid = int(parts[1]) if parts[1].isdigit() else -1
                    name = parts[2] if len(parts) >= 3 else "app"
                    mem_val = float(parts[3]) if len(parts) >= 4 and parts[3].replace(".", "", 1).isdigit() else 0.0
                    if pid > 0 and uuid in uuid_to_idx:
                        add_proc(uuid_to_idx[uuid], pid, mem_val, name, "query_apps")
        except Exception:
            pass

    # Strategy 4: Native NVML Python bindings (pynvml) if present.
    try:
        import pynvml
        pynvml.nvmlInit()
        dev_count = pynvml.nvmlDeviceGetCount()
        for i in range(dev_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            target_idx = i
            try:
                raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
                u_str = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
                if u_str in uuid_to_idx:
                    target_idx = uuid_to_idx[u_str]
            except Exception:
                pass
            raw_procs = []
            try:
                raw_procs.extend(pynvml.nvmlDeviceGetComputeProcesses(handle))
            except Exception:
                pass
            try:
                raw_procs.extend(pynvml.nvmlDeviceGetGraphicsProcesses(handle))
            except Exception:
                pass
            for rp in raw_procs:
                p_mem = getattr(rp, "usedGpuMemory", 0) / (1024**2) if hasattr(rp, "usedGpuMemory") and rp.usedGpuMemory else 0.0
                add_proc(target_idx, rp.pid, p_mem, "nvml_process", "pynvml")
    except Exception:
        pass

    return results


def _query_nvidia_smi_gpus() -> Tuple[List[int], List[int]]:
    """Query physical GPUs via nvidia-smi without initializing CUDA.

    Detects which GPUs are currently running tasks based on multi-strategy process discovery,
    memory usage, and compute utilization.

    Returns:
        Tuple of (idle_gpu_indices, ranked_all_gpu_indices).
    """
    all_gpus_cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    all_gpus_output = subprocess.check_output(all_gpus_cmd, encoding="utf-8", timeout=10).strip().splitlines()

    gpu_stats: Dict[int, Dict[str, Any]] = {}
    uuid_to_idx: Dict[str, int] = {}
    for line in all_gpus_output:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            uuid = parts[1]
            total_mem = float(parts[2])
            used_mem = float(parts[3])
            free_mem = float(parts[4])
            util_gpu = float(parts[5]) if parts[5].replace(".", "", 1).isdigit() else 0.0
        except (ValueError, IndexError):
            continue
        gpu_stats[idx] = {
            "uuid": uuid,
            "total_mem": total_mem,
            "used_mem": used_mem,
            "free_mem": free_mem,
            "util_gpu": util_gpu,
            "has_external_app": False,
            "has_heavy_self_app": False,
            "apps": [],
        }
        uuid_to_idx[uuid] = idx

    if not gpu_stats:
        return [], []

    # Run multi-strategy process discovery across all GPUs.
    current_pid = os.getpid()
    detected_procs = _detect_running_gpu_processes(uuid_to_idx)
    for idx, procs in detected_procs.items():
        if idx in gpu_stats:
            card_used = gpu_stats[idx]["used_mem"]
            valid_procs = []
            for p in procs:
                p_mem = p.get("used_mem", 0.0)
                # Sanity check: if card has minimal memory (< 50 MiB) but process reports significant memory (> 50 MiB), discard misattribution.
                if card_used < 50.0 and p_mem > 50.0:
                    continue
                valid_procs.append(p)
                if not p["is_self"]:
                    gpu_stats[idx]["has_external_app"] = True
                elif p_mem > 1000.0:
                    gpu_stats[idx]["has_heavy_self_app"] = True
            gpu_stats[idx]["apps"] = valid_procs

    # Idle classification thresholds.
    # Idle GPUs typically exhibit minimal driver context (e.g. 4 to 300 MiB).
    # Memory threshold is reduced to 150 MiB, combined with dynamic baseline comparison.
    all_used_mem = [stat["used_mem"] for stat in gpu_stats.values()]
    min_used_mem = min(all_used_mem) if all_used_mem else 0.0

    idle_memory_ceiling_mib = 150.0
    idle_util_ceiling_pct = 3.0

    idle_gpus: List[int] = []
    busy_gpus: List[int] = []

    for idx, stat in gpu_stats.items():
        used = stat["used_mem"]
        util = stat["util_gpu"]
        total = stat["total_mem"]
        has_ext = stat["has_external_app"]
        has_self = stat["has_heavy_self_app"]

        # If memory substantially exceeds the host minimum baseline (by > 50 MiB), mark as busy.
        memory_exceeds_baseline = (min_used_mem >= 0.0 and (used - min_used_mem) > 50.0 and used > 50.0)

        is_busy = (
            has_ext
            or has_self
            or (used > idle_memory_ceiling_mib)
            or memory_exceeds_baseline
            or (total > 0 and (used / total) > 0.02)
            or (util > idle_util_ceiling_pct)
        )

        reasons = []
        if has_ext:
            app_strs = [f"PID {a['pid']} ({a.get('name', 'app')})" for a in stat["apps"] if not a.get("is_self")]
            reasons.append(f"external process active: {', '.join(app_strs) if app_strs else 'detected'}")
        if has_self:
            reasons.append("heavy self process active")
        if used > idle_memory_ceiling_mib:
            reasons.append(f"{used:.0f} MiB used (> {idle_memory_ceiling_mib:.0f} MiB threshold)")
        elif memory_exceeds_baseline:
            reasons.append(f"{used:.0f} MiB used (exceeds idle baseline of {min_used_mem:.0f} MiB)")
        elif total > 0 and (used / total) > 0.02:
            reasons.append(f"{100.0 * used / total:.1f}% memory allocated")
        if util > idle_util_ceiling_pct:
            reasons.append(f"{util:.1f}% compute load (> {idle_util_ceiling_pct:.1f}% threshold)")

        if is_busy:
            stat["status"] = "BUSY"
            stat["status_reason"] = "; ".join(reasons) if reasons else "active load"
            busy_gpus.append(idx)
        else:
            stat["status"] = "FREE"
            stat["status_reason"] = f"minimal context memory ({used:.0f} MiB), compute load at {util:.1f}%"
            idle_gpus.append(idx)

    # Rank idle GPUs: lowest memory used, lowest utilization, most free memory.
    idle_gpus.sort(key=lambda i: (
        gpu_stats[i]["used_mem"],
        gpu_stats[i]["util_gpu"],
        -gpu_stats[i]["free_mem"],
        i,
    ))

    # Rank busy GPUs: least loaded first as fallback.
    busy_gpus.sort(key=lambda i: (
        gpu_stats[i]["used_mem"],
        gpu_stats[i]["util_gpu"],
        -gpu_stats[i]["free_mem"],
        i,
    ))

    ranked_gpus = idle_gpus + busy_gpus

    global _LAST_GPU_EVALUATION
    _LAST_GPU_EVALUATION = {
        "timestamp": time.time(),
        "total_gpus": len(gpu_stats),
        "gpu_stats": gpu_stats,
        "idle_gpus": list(idle_gpus),
        "busy_gpus": list(busy_gpus),
        "ranked_gpus": list(ranked_gpus),
    }

    return idle_gpus, ranked_gpus


def get_last_gpu_evaluation() -> Optional[Dict[str, Any]]:
    """Return the most recent GPU evaluation state from nvidia-smi."""
    global _LAST_GPU_EVALUATION
    return _LAST_GPU_EVALUATION


def get_gpu_decision_report(max_gpus: int = 1) -> List[str]:
    """Generate clear, detailed decision-making log lines explaining GPU hardware discovery and allocation."""
    global _LAST_GPU_EVALUATION, _KERNEL_LOCKED_PHYSICAL_GPUS, _ACTIVE_GPU_LIMIT

    if _LAST_GPU_EVALUATION is None:
        try:
            _query_nvidia_smi_gpus()
        except Exception:
            pass

    if _LAST_GPU_EVALUATION is None or not _LAST_GPU_EVALUATION.get("gpu_stats"):
        return ["NVIDIA SMI hardware scan: no CUDA hardware or nvidia-smi tool detected; utilizing CPU runtime."]

    eval_data = _LAST_GPU_EVALUATION
    stats = eval_data["gpu_stats"]
    idle_list = eval_data["idle_gpus"]
    busy_list = eval_data["busy_gpus"]
    locked = _KERNEL_LOCKED_PHYSICAL_GPUS

    lines = [f"NVIDIA SMI hardware scan: found {len(stats)} physical GPU(s) on host."]
    for idx in sorted(stats.keys()):
        st = stats[idx]
        total = st["total_mem"]
        used = st["used_mem"]
        pct = (used / total * 100.0) if total > 0 else 0.0
        util = st["util_gpu"]
        status = st.get("status", "UNKNOWN")
        reason = st.get("status_reason", "")
        apps_desc = ""
        if st.get("apps"):
            app_strs = [f"PID {a['pid']} ({a['used_mem']:.0f} MiB)" for a in st["apps"] if a.get("pid", -1) > 0]
            if app_strs:
                apps_desc = f" [active processes: {', '.join(app_strs)}]"

        lines.append(
            f"  * GPU {idx}: {used:.0f} MiB / {total:.0f} MiB used ({pct:.1f}%), "
            f"compute load: {util:.1f}% -> {status} ({reason}){apps_desc}"
        )

    lines.append(
        f"GPU availability assessment: {len(idle_list)} idle GPU(s) available ({idle_list}), "
        f"{len(busy_list)} busy GPU(s) under load ({busy_list})."
    )

    if locked:
        lines.append(
            f"GPU allocation decision: locked kernel session to idle physical GPU(s) {locked} "
            f"(target limit: {max_gpus} GPU(s); persistence enforced across all subtasks)."
        )
        pri_dev = _TORCH_LOGICAL_GPUS[0] if _TORCH_LOGICAL_GPUS else (0 if _CUDA_RESTRICTED_VIA_ENV else locked[0])
        if _CUDA_RESTRICTED_VIA_ENV:
            lines.append(
                f"PyTorch device mapping: physical GPU(s) {locked} masked via CUDA_VISIBLE_DEVICES "
                f"to logical device(s) {_TORCH_LOGICAL_GPUS} (primary device: cuda:{pri_dev})."
            )
        else:
            lines.append(
                f"PyTorch device mapping: CUDA driver already loaded; direct device targeting "
                f"to physical GPU(s) {locked} (primary device: cuda:{pri_dev})."
            )
    else:
        chosen = eval_data["ranked_gpus"][:max_gpus]
        lines.append(
            f"GPU allocation decision: targeting physical GPU(s) {chosen} (limit: {max_gpus} GPU(s))."
        )

    return lines


def select_best_gpus(max_gpus: int = 1, verbosity: int = 0) -> List[int]:
    """Select up to max_gpus physical GPU indices, preferring idle GPUs where no task is running yet."""
    max_gpus = max(1, int(max_gpus))
    try:
        idle_gpus, ranked_gpus = _query_nvidia_smi_gpus()
        if verbosity > 0:
            print(f"[INFO] Found {len(idle_gpus)} idle GPUs where no task is running: {idle_gpus}")
            if len(idle_gpus) < max_gpus:
                print(f"[WARN] Requested {max_gpus} GPUs, but only {len(idle_gpus)} are completely idle.")
        if ranked_gpus:
            return ranked_gpus[:max_gpus]
        return list(range(max_gpus))
    except Exception as err:
        if verbosity > 0:
            print(f"[WARN] Could not query nvidia-smi ({err}); defaulting to GPU indices 0..{max_gpus - 1}.")
        return list(range(max_gpus))


def restrict_gpus(max_gpus: int = 1, verbosity: int = 0) -> List[int]:
    """Strictly lock the current kernel session to at most max_gpus idle GPUs without roaming.

    Once an idle GPU set is locked for this kernel session, the selection persists across all runs
    and all subtasks.

    Returns:
        List of active logical PyTorch CUDA device indices.
    """
    global _ACTIVE_GPU_LIMIT, _KERNEL_LOCKED_PHYSICAL_GPUS, _KERNEL_LOCK_APPLIED, _TORCH_LOGICAL_GPUS, _CUDA_RESTRICTED_VIA_ENV

    max_gpus = max(1, int(max_gpus))
    _ACTIVE_GPU_LIMIT = max_gpus

    # if already locked for this kernel session, preserve the locked assignment.
    if _KERNEL_LOCK_APPLIED and _TORCH_LOGICAL_GPUS:
        if verbosity > 0:
            print(f"[INFO] Kernel session already locked to physical GPUs: {_KERNEL_LOCKED_PHYSICAL_GPUS}")
        return list(_TORCH_LOGICAL_GPUS)

    # ensure standard PCI bus ID order so nvidia-smi and CUDA indices strictly align.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    selected_physical = select_best_gpus(max_gpus=max_gpus, verbosity=verbosity)
    _KERNEL_LOCKED_PHYSICAL_GPUS = selected_physical
    _KERNEL_LOCK_APPLIED = True

    # verify whether setting CUDA_VISIBLE_DEVICES actually restricts PyTorch devices.
    pytorch_devices_masked = False
    if selected_physical:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_physical))
        if "torch" in sys.modules:
            try:
                import torch
                # check if CUDA driver was already initialized before CUDA_VISIBLE_DEVICES was exported.
                if hasattr(torch, "cuda") and torch.cuda.is_initialized():
                    pytorch_devices_masked = False
                elif hasattr(torch, "cuda") and torch.cuda.is_available():
                    raw_count_fn = _ORIG_DEVICE_COUNT or torch.cuda.device_count
                    if raw_count_fn() == len(selected_physical):
                        pytorch_devices_masked = True
            except Exception:
                pass
        else:
            # torch is not imported yet; the environment variable will take effect when imported.
            pytorch_devices_masked = True

    if pytorch_devices_masked:
        _CUDA_RESTRICTED_VIA_ENV = True
        _TORCH_LOGICAL_GPUS = list(range(len(selected_physical)))
        if verbosity > 0:
            print(f"[INFO] Locked CUDA_VISIBLE_DEVICES to idle physical GPUs: {selected_physical}")
    else:
        _CUDA_RESTRICTED_VIA_ENV = False
        _TORCH_LOGICAL_GPUS = list(selected_physical)
        if verbosity > 0:
            print(f"[INFO] CUDA driver already loaded; targeting physical GPUs directly in PyTorch: {selected_physical}")

        # pin current device to primary selected physical GPU.
        try:
            import torch
            if hasattr(torch, "cuda") and torch.cuda.is_available() and selected_physical:
                torch.cuda.set_device(selected_physical[0])
        except Exception:
            pass

    _install_torch_cuda_limit_patch()
    return list(_TORCH_LOGICAL_GPUS or range(max_gpus))


# alias for backwards compatibility.
enforce_gpu_limit = restrict_gpus


def get_selected_gpus() -> List[int]:
    """Return the active logical PyTorch GPU device indices allocated for this session."""
    global _TORCH_LOGICAL_GPUS
    if _TORCH_LOGICAL_GPUS:
        return list(_TORCH_LOGICAL_GPUS)
    return [0]


def get_primary_gpu() -> int:
    """Return the primary PyTorch GPU device index allocated for this session."""
    gpus = get_selected_gpus()
    return gpus[0] if gpus else 0


def get_primary_device_str() -> str:
    """Return the primary PyTorch device string format, e.g. 'cuda:0' or 'cuda:2'."""
    pri = get_primary_gpu()
    return f"cuda:{pri}"


def get_locked_physical_gpus() -> Optional[List[int]]:
    """Return the physical GPU indices selected for isolation, if known."""
    global _KERNEL_LOCKED_PHYSICAL_GPUS
    return list(_KERNEL_LOCKED_PHYSICAL_GPUS) if _KERNEL_LOCKED_PHYSICAL_GPUS is not None else None


def is_cuda_restricted_via_env() -> bool:
    """Return True if CUDA_VISIBLE_DEVICES was applied before PyTorch CUDA initialization."""
    return _CUDA_RESTRICTED_VIA_ENV


def is_kernel_locked() -> bool:
    """Return True if a GPU limit has already been locked for this kernel session."""
    return _KERNEL_LOCK_APPLIED


def release_gpu_memory() -> None:
    """Run garbage collection and release cached CUDA memory without initializing new GPU contexts."""
    gc.collect()
    if "torch" not in sys.modules:
        return
    try:
        import torch
        if hasattr(torch, "cuda") and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def pick_gpu(verbosity: int = 1, mode: str = "auto", max_gpus: int = 1) -> Optional[List[int]]:
    """Verify GPU availability and optionally restrict visible CUDA devices.

    Args:
        verbosity (int): Level of logging. 0 = silent, 1 = info, 2 = debug.
        mode (str): 'report' to return available GPU indices,
                    'auto' to enforce the GPU limit and set CUDA_VISIBLE_DEVICES.
        max_gpus: Limits the number of GPUs used by the process.

    Returns:
        List[int] if mode == "report", else None.
    """
    try:
        idle_gpus, ranked_gpus = _query_nvidia_smi_gpus()
        if verbosity > 0:
            print(f"[INFO] Found {len(idle_gpus)} idle GPUs: {idle_gpus}")

        if mode == "report":
            target = idle_gpus if idle_gpus else ranked_gpus
            if max_gpus > 0:
                return target[:max_gpus]
            return target

        elif mode == "auto":
            restrict_gpus(max_gpus=max_gpus, verbosity=verbosity)
            return None

        else:
            raise ValueError("mode must be either 'report' or 'auto'")

    except FileNotFoundError:
        if verbosity > 0:
            print("[ERROR] nvidia-smi not found. Ensure NVIDIA drivers are installed.")
        return [] if mode == "report" else None

    except subprocess.CalledProcessError as err:
        if verbosity > 0:
            print(f"[ERROR] Failed to run nvidia-smi: {err}")
        return [] if mode == "report" else None


def get_available_gpu_count() -> int:
    """Return the total number of physical GPUs via nvidia-smi without initializing torch.cuda."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"]
        out = subprocess.check_output(cmd, encoding="utf-8", timeout=5).strip().splitlines()
        count = len([line for line in out if line.strip()])
        if count > 0:
            return count
    except Exception:
        pass
    return 0


def get_idle_gpu_count() -> int:
    """Return the number of physical GPUs where no task is currently running."""
    try:
        idle_gpus, _ = _query_nvidia_smi_gpus()
        return len(idle_gpus)
    except Exception:
        return 0


if __name__ == "__main__":
    print("Testing GPU manager...")
    pick_gpu()
