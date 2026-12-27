#!/usr/bin/env python3
"""
Cross-Architecture Roofline & Core-Scaling Benchmark for Chromatin Core (v5.1.6+).
Pre-populates C-ABI descriptor ring buffers per thread using NUMA first-touch
allocation and invokes `chromatin_demux_process_batch` directly without GIL
contention across every core count (1T, 2T, 3T, ..., NT).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests"))

from test_abi import (  # type: ignore[import-not-found]
    ChromatinDemuxConfig,
    ChromatinDemuxResult,
    ChromatinKafkaMessage,
    resolve_demux_lib,
)

def get_cpu_model() -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def get_available_ram_bytes() -> int:
    sys_name = platform.system()
    if sys_name == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    elif sys_name == "Darwin":
        try:
            page_size = int(
                subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip()
            )
            free_pages = int(
                subprocess.check_output(["sysctl", "-n", "vm.page_free_count"], text=True).strip()
            )
            inactive_pages = int(
                subprocess.check_output(["sysctl", "-n", "vm.page_inactive_count"], text=True).strip()
            )
            reclaimable = (free_pages + inactive_pages) * page_size
            if reclaimable > 0:
                return reclaimable
            memsize = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            )
            return memsize // 2
        except Exception:
            pass
    return 4 * 1024**3



def build_non_periodic_buffer(total_bytes: int, msg_size: int = 16384) -> tuple[bytearray, ctypes.Array]:
    """
    Allocates a contiguous bytearray and wraps it zero-copy into a ctypes array
    filled with non-periodic mixed data (50% logs, 50% unique 4 MiB random blocks).
    """
    log_unit = (
        b'2026-12-22T23:00:00.123Z INFO [ingest-worker-07] '
        b'topic="telemetry.events.v2" partition=14 offset=9812734 '
        b'latency_us=142 status="OK" region="eu-central-1"\n'
    )
    text_block = (log_unit * ((msg_size // len(log_unit)) + 2))[:msg_size]

    rng = random.Random(42)
    raw_buf = bytearray(total_bytes)
    mv = memoryview(raw_buf)

    pool_size = 4 * 1024 * 1024
    rand_pool = rng.randbytes(pool_size)
    pool_cursor = 0

    num_msgs = total_bytes // msg_size
    for i in range(num_msgs):
        off = i * msg_size
        if i % 2 == 0:
            mv[off : off + msg_size] = text_block
        else:
            if pool_cursor + msg_size > pool_size:
                rand_pool = rng.randbytes(pool_size)
                pool_cursor = 0
            mv[off : off + msg_size] = rand_pool[pool_cursor : pool_cursor + msg_size]
            pool_cursor += msg_size

    mv.release()
    c_buf = (ctypes.c_uint8 * total_bytes).from_buffer(raw_buf)
    return raw_buf, c_buf


def _worker_cffi_task(
    lib: ctypes.CDLL,
    template_mv: memoryview,
    worker_id: int,
    num_msgs: int,
    msg_size: int,
    batch_size: int,
    iterations: int,
    barrier: threading.Barrier,
) -> tuple[int, float]:
    # NUMA first-touch via fast memcpy from pre-built template (binds pages to worker's socket in ms)
    local_bytes = num_msgs * msg_size
    raw_buf = bytearray(local_bytes)
    mv = memoryview(raw_buf)
    tmpl_len = len(template_mv)
    start_off = (worker_id * local_bytes) % tmpl_len

    written = 0
    while written < local_bytes:
        src_pos = (start_off + written) % tmpl_len
        chunk = min(local_bytes - written, tmpl_len - src_pos)
        mv[written : written + chunk] = template_mv[src_pos : src_pos + chunk]
        written += chunk
    mv.release()
    local_c_buf = (ctypes.c_uint8 * local_bytes).from_buffer(raw_buf)
    base_addr = ctypes.addressof(local_c_buf)
    cfg = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=batch_size)
    cfg_ptr = ctypes.byref(cfg)
    out_count = ctypes.c_size_t(0)
    out_count_ptr = ctypes.byref(out_count)
    
    # Pre-allocate static C-ABI descriptor ring buffers outside the timed loop (0 Python work inside loop)
    c_batches = []
    for offset in range(0, num_msgs, batch_size):
        cur_len = min(batch_size, num_msgs - offset)
        in_arr = (ChromatinKafkaMessage * cur_len)()
        out_arr = (ChromatinDemuxResult * cur_len)()
        for b in range(cur_len):
            local_idx = offset + b
            in_arr[b].msg_id = worker_id * num_msgs + local_idx
            in_arr[b].data_ptr = ctypes.c_void_p(base_addr + local_idx * msg_size)
            in_arr[b].data_len = msg_size
        c_batches.append((in_arr, out_arr, cur_len))

    # Warmup + verify full LHC scan (no periodic 255.0 early-exit)
    if c_batches:
        in_0, out_0, len_0 = c_batches[0]
        st = lib.chromatin_demux_process_batch(cfg_ptr, in_0, len_0, out_0, len_0, out_count_ptr)
        assert st == 0, f"FFI error status={st}"
        assert all(out_0[i].lhc_value < 255.0 for i in range(len_0)), "Unexpected periodic early-exit!"

    fn = lib.chromatin_demux_process_batch
    barrier.wait()

    t0 = time.perf_counter()
    total_msgs = 0
    for _ in range(iterations):
        for in_arr, out_arr, cur_len in c_batches:
            fn(cfg_ptr, in_arr, cur_len, out_arr, cur_len, out_count_ptr)
            total_msgs += cur_len
    elapsed = time.perf_counter() - t0
    return total_msgs, elapsed


def run_scaling_pass(
    lib: ctypes.CDLL,
    template_mv: memoryview,
    active_bytes: int,
    thread_schedule: list[int],
    msg_size: int = 16384,
    batch_size: int = 4096,
    target_pass_bytes: int = 6 * 1024**3,
    fixed_per_thread_bytes: int | None = None,
) -> list[dict]:

    total_msgs = active_bytes // msg_size
    results: list[dict] = []
    baseline_gbps = 0.0

    for n_threads in thread_schedule:
        if fixed_per_thread_bytes is not None:
            msgs_per_thread = max(1, fixed_per_thread_bytes // msg_size)
        else:
            msgs_per_thread = total_msgs // n_threads

        used_msgs = msgs_per_thread * n_threads
        used_bytes = used_msgs * msg_size
        iterations = max(2, target_pass_bytes // used_bytes)

        barrier = threading.Barrier(n_threads)
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [
                pool.submit(
                    _worker_cffi_task,
                    lib,
                    template_mv,
                    t,
                    msgs_per_thread,
                    msg_size,
                    batch_size,
                    iterations,
                    barrier,
                )
                for t in range(n_threads)
            ]
            worker_stats = [f.result() for f in futs]

        processed_bytes = sum(s[0] for s in worker_stats) * msg_size
        wall_sec = max(s[1] for s in worker_stats)

        gbps = (processed_bytes / 1e9) / wall_sec
        gibps = (processed_bytes / (1024**3)) / wall_sec

        if n_threads == 1:
            baseline_gbps = gbps

        speedup = gbps / baseline_gbps if baseline_gbps > 0 else 1.0
        efficiency = (speedup / n_threads) * 100.0

        results.append(
            {
                "threads": n_threads,
                "gbps": round(gbps, 2),
                "gibps": round(gibps, 2),
                "speedup": round(speedup, 2),
                "efficiency_pct": round(efficiency, 1),
                "elapsed_s": round(wall_sec, 4),
            }
        )

    return results


def format_table(title: str, rows: list[dict]) -> str:
    lines = [
        "",
        "┌─────────────────────────────────────────────────────────────────────────────────┐",
        f"│ {title:<79} │",
        "├─────────┬──────────────┬──────────────┬───────────┬─────────────────────────────┤",
        "│ Threads │  Throughput  │  Throughput  │  Speedup  │     Scaling Efficiency      │",
        "├─────────┼──────────────┼──────────────┼───────────┼─────────────────────────────┤",
    ]
    for r in rows:
        bar_len = max(0, min(20, int(round(r["efficiency_pct"] / 5.0))))
        bar = "█" * bar_len + "░" * (20 - bar_len)
        lines.append(
            f"│ {r['threads']:>5}T  │ {r['gbps']:>7.2f} GB/s │ {r['gibps']:>6.2f} GiB/s │ "
            f"{r['speedup']:>7.2f}x  │ {r['efficiency_pct']:>5.1f}% {bar} │"
        )
    lines.append("└─────────┴──────────────┴──────────────┴───────────┴─────────────────────────────┘")
    return "\n".join(lines)



def main() -> int:
    env_size = os.getenv("CHROMATIN_BENCH_SIZE_MIB")
    default_size_mib = int(env_size) if env_size and env_size.isdigit() else None

    parser = argparse.ArgumentParser(description="Cross-Architecture Roofline Scaling Benchmark for Chromatin Core")
    parser.add_argument("--lib", type=str, default=None, help="Optional path to libchromatin_kafka_demux shared library")
    parser.add_argument("--max-cores", type=int, default=os.cpu_count() or 4, help="Max worker threads")
    parser.add_argument("--msg-size", type=int, default=16384, help="Message size in bytes (16384 or 4194304)")
    parser.add_argument(
        "--size-mib",
        type=int,
        default=default_size_mib,
        help="Override Cold-DRAM buffer size in MiB (default: auto max(512, cores*64), capped at 25%% free RAM)",
    )
    parser.add_argument(
        "--pin-cores",
        type=str,
        default="",
        help="Optional CPU core list to pin process (e.g. '0-11' for single-socket test on Linux)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON & LOG reports")
    args = parser.parse_args()


    if args.pin_cores and hasattr(os, "sched_setaffinity"):
        core_ids: set[int] = set()
        for part in args.pin_cores.split(","):
            part = part.strip()
            if "-" in part:
                a, b = map(int, part.split("-", 1))
                core_ids.update(range(a, b + 1))
            elif part:
                core_ids.add(int(part))
        if core_ids:
            os.sched_setaffinity(0, core_ids)
            print(f"Pinned Affinity: {sorted(core_ids)}")

    lib_path = resolve_demux_lib(args.lib)
    if not lib_path.exists():
        raise FileNotFoundError(f"Spoke 2 library not found: {lib_path} (run `make build` first)")
    lib = ctypes.CDLL(str(lib_path))

    lib.chromatin_demux_process_batch.argtypes = [
        ctypes.POINTER(ChromatinDemuxConfig),
        ctypes.POINTER(ChromatinKafkaMessage),
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinDemuxResult),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.chromatin_demux_process_batch.restype = ctypes.c_int32

    cpu_model = get_cpu_model()
    avail_ram = get_available_ram_bytes()
    msg_size = args.msg_size
    batch_size = max(4, (16 * 1024 * 1024) // msg_size)
    min_per_thread = max(4 * 1024 * 1024, msg_size)

    # Peak RAM in Mode 2 holds template_raw + sum of worker shards (~2 * ooc_bytes).
    # Keep total footprint <= 25% of available RAM (i.e. ooc_bytes <= 12.5% avail_ram).
    safe_ooc_cap = max(min_per_thread, int(avail_ram * 0.125))
    max_affordable_cores = max(1, safe_ooc_cap // min_per_thread)
    requested_cores = max(1, args.max_cores)
    max_cores = min(requested_cores, max_affordable_cores)
    if max_cores < requested_cores:
        print(
            f"[INFO] Capping --max-cores from {requested_cores} to {max_cores} "
            f"to stay within safe RAM budget ({safe_ooc_cap / (1024**2):.0f} MiB per buffer)."
        )

    thread_schedule = list(range(1, max_cores + 1))
    align_unit = min_per_thread * max_cores

    desired_ooc = (
        args.size_mib * 1024**2 if args.size_mib is not None else max(512 * 1024**2, max_cores * 64 * 1024**2)
    )
    capped_ooc = min(desired_ooc, safe_ooc_cap)
    ooc_bytes = max(align_unit, (capped_ooc // align_unit) * align_unit)

    per_thread_l3 = min_per_thread
    l3_bytes = per_thread_l3 * max_cores


    print(f"CPU Model      : {cpu_model}")
    print(f"Library        : {lib_path}")
    print(f"Thread Schedule: {thread_schedule}")
    print(f"Available RAM  : {avail_ram / (1024**3):.2f} GiB")
    print(f"Hot-L3 Window  : {per_thread_l3 / (1024**2):.1f} MiB/thread (up to {l3_bytes / (1024**2):.1f} MiB @ {max_cores}T)")
    print(f"Cold-DRAM Buf  : {ooc_bytes / (1024**2):.1f} MiB total (Out-of-Cache full LHC scan)")
    print(f"Message Size   : {msg_size} B | Batch Size: {batch_size} msgs ({(msg_size * batch_size) // (1024**2)} MiB/FFI)")
    print("Building single master template buffer...")

    template_raw, _ = build_non_periodic_buffer(ooc_bytes, msg_size=msg_size)
    template_mv = memoryview(template_raw)

    l3_rows = run_scaling_pass(
        lib,
        template_mv,
        l3_bytes,
        thread_schedule,
        msg_size=msg_size,
        batch_size=batch_size,
        target_pass_bytes=3 * 1024**3,
        fixed_per_thread_bytes=per_thread_l3,
    )
    ooc_rows = run_scaling_pass(
        lib,
        template_mv,
        ooc_bytes,
        thread_schedule,
        msg_size=msg_size,
        batch_size=batch_size,
        target_pass_bytes=6 * 1024**3,
        fixed_per_thread_bytes=None,
    )
    template_mv.release()

    header_block = "\n".join(
        [
            f"CPU Model      : {cpu_model}",
            f"Library        : {lib_path}",
            f"Thread Schedule: {thread_schedule}",
            f"Available RAM  : {avail_ram / (1024**3):.2f} GiB",
            f"Hot-L3 Window  : {per_thread_l3 / (1024**2):.1f} MiB/thread (up to {l3_bytes / (1024**2):.1f} MiB @ {max_cores}T)",
            f"Cold-DRAM Buf  : {ooc_bytes / (1024**2):.1f} MiB total (Out-of-Cache full LHC scan)",
            f"Message Size   : {msg_size} B | Batch Size: {batch_size} msgs ({(msg_size * batch_size) // (1024**2)} MiB/FFI)",
        ]
    )
    t1 = format_table(
        f"MODE 1: HOT L3 CACHE ({per_thread_l3 // (1024**2)} MiB/thread, {l3_bytes // (1024**2)} MiB @ {max_cores}T)",
        l3_rows,
    )
    t2 = format_table(
        f"MODE 2: COLD DRAM / OUT-OF-CACHE ({ooc_bytes // (1024**2)} MiB total zero-GIL C-FFI)",
        ooc_rows,
    )
    print(t1)
    print(t2)

    if args.out_json is not None:
        report = {
            "cpu_model": cpu_model,
            "arch": platform.machine(),
            "max_cores_tested": max_cores,
            "msg_size_bytes": msg_size,
            "batch_size_msgs": batch_size,
            "l3_buffer_mib": round(l3_bytes / (1024**2), 2),
            "ooc_buffer_mib": round(ooc_bytes / (1024**2), 2),
            "hot_l3": l3_rows,
            "cold_dram_ooc": ooc_rows,
        }

        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        out_log = args.out_json.with_suffix(".log")
        out_log.write_text(f"{header_block}\n{t1}\n{t2}\n", encoding="utf-8")

        print(f"\nSaved JSON report to: {args.out_json.resolve()}")
        print(f"Saved LOG report to : {out_log.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

