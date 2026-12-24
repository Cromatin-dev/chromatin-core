#!/usr/bin/env python3
"""
Chromatin Core — End-to-End Zstd Pipeline Benchmark (1T & Multi-Core)
Compares:
  Pipeline A (Baseline) : Blind `Zstd` compression on every Kafka message.
  Pipeline B (Chromatin): `ChromatinDemux` pre-filter -> `RawPass` (skip Zstd)
                          for binary/periodic noise + `Zstd` on compressible payloads.

Works out of the box on a deterministic 1 GiB synthetic mixed workload, or on
real-world corpora when `./datasets` or `$CHROMATIN_DATASETS_DIR` is populated.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Allow running directly from repository root without `pip install`
REPO_ROOT = Path(__file__).resolve().parent.parent
SDK_DIR = REPO_ROOT / "sdk" / "chromatin-py"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from chromatin import ChromatinDemux  # noqa: E402


# ---------------------------------------------------------------------------
# Zstd Backend Resolver (`zstandard` package OR native `libzstd` via ctypes)
# ---------------------------------------------------------------------------
class ZstdEngine:
    """Thread-safe wrapper over `zstandard` or native `libzstd` C-ABI."""

    def __init__(self, level: int = 3, max_msg_size: int = 65536) -> None:
        self.level = int(level)
        self._backend_name = ""
        self._py_zstd = None
        self._libzstd = None
        self._max_msg_size = max_msg_size

        # Prefer zero-copy native `libzstd` via ctypes first to avoid per-message buffer copies
        lib_name = ctypes.util.find_library("zstd")
        candidates = [lib_name] if lib_name else []
        candidates.extend(
            [
                "libzstd.so.1",
                "libzstd.so",
                "libzstd.dylib",
                "/opt/homebrew/lib/libzstd.dylib",
                "/usr/local/lib/libzstd.dylib",
            ]
        )
        for cand in candidates:
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
                lib.ZSTD_compressBound.restype = ctypes.c_size_t
                lib.ZSTD_compress.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                ]
                lib.ZSTD_compress.restype = ctypes.c_size_t
                lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
                lib.ZSTD_isError.restype = ctypes.c_uint
                self._libzstd = lib
                self._backend_name = f"native-libzstd ctypes (level={self.level})"
                return
            except OSError:
                continue

        try:
            import zstandard as zstd  # type: ignore[import-not-found]

            self._py_zstd = zstd
            self._backend_name = f"python-zstandard (level={self.level})"
            return
        except ImportError:
            pass

        raise RuntimeError(
            "Neither system `libzstd` nor Python `zstandard` (`pip install zstandard`) "
            "was found on this host."
        )


    def compress_ptr(
        self, src_ptr: int, src_len: int, dst_buf: ctypes.Array[ctypes.c_char], dst_cap: int
    ) -> int:
        if self._libzstd is not None:
            written = self._libzstd.ZSTD_compress(
                dst_buf, dst_cap, ctypes.c_void_p(src_ptr), src_len, self.level
            )
            if self._libzstd.ZSTD_isError(written):
                raise RuntimeError(f"ZSTD_compress failed with error code {written}")
            return int(written)
        assert self._py_zstd is not None
        raw = ctypes.string_at(src_ptr, src_len)
        return len(self._py_zstd.ZstdCompressor(level=self.level).compress(raw))

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def compress_len(self, payload: bytes | memoryview) -> int:
        """Compresses `payload` and returns the compressed byte length."""
        if self._py_zstd is not None:
            cctx = self._py_zstd.ZstdCompressor(level=self.level)
            return len(cctx.compress(payload))

        assert self._libzstd is not None
        mv = memoryview(payload)
        src_len = len(mv)
        bound = self._libzstd.ZSTD_compressBound(src_len)
        dst_buf = ctypes.create_string_buffer(bound)
        src_buf = (ctypes.c_char * src_len).from_buffer_copy(mv)
        written = self._libzstd.ZSTD_compress(
            dst_buf, bound, src_buf, src_len, self.level
        )
        if self._libzstd.ZSTD_isError(written):
            raise RuntimeError(f"ZSTD_compress failed with error code {written}")
        return int(written)


# ---------------------------------------------------------------------------
# Workload Builder (Real Corpora from `$CHROMATIN_DATASETS_DIR` or 1 GiB Mix)
# ---------------------------------------------------------------------------
TEXT_FILE_HINTS = ("nova.log", "cinder.log", "openstack", "dickens", "webster", "xml", "osdb")
NOISE_FILE_HINTS = ("srr1810902", "mozilla", "sao", "x-ray", "mr", "nci", "silesia.zip")


def _discover_dataset_dir() -> Path | None:
    env_dir = os.getenv("CHROMATIN_DATASETS_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        if p.is_dir():
            return p
    default_dir = REPO_ROOT / "datasets"
    if default_dir.is_dir():
        return default_dir
    return None


def build_real_corpus_workload(
    dataset_dir: Path, target_bytes: int, msg_size: int
) -> tuple[list[bytes], int]:
    """Assembles a ~60% compressible / ~40% binary+periodic 1 GiB message stream."""
    text_blobs: list[bytes] = []
    noise_blobs: list[bytes] = []

    for fpath in sorted(dataset_dir.rglob("*")):
        if not fpath.is_file() or fpath.stat().st_size < 64 * 1024:
            continue
        lower = fpath.name.lower()
        if any(h in lower for h in TEXT_FILE_HINTS):
            text_blobs.append(fpath.read_bytes())
        elif any(h in lower for h in NOISE_FILE_HINTS):
            noise_blobs.append(fpath.read_bytes())

    if not text_blobs or not noise_blobs:
        return [], 0

    text_pool = b"".join(text_blobs)
    noise_pool = b"".join(noise_blobs)
    periodic_frame = (
        b"KAFKA_HDR_V2_TELEMETRY_FRAME____"
        + (b"\xCA\xFE\xBA\xBE\xDE\xAD\xBE\xEF\x01\x02\x03\x04\x05\x06\x07\x08" * 512)
    )[:msg_size]

    total_msgs = target_bytes // msg_size
    messages: list[bytes] = []
    t_cursor = 0
    n_cursor = 0

    for i in range(total_msgs):
        bucket = i % 10
        if bucket < 6:
            # 60% compressible structured logs / text / XML
            if t_cursor + msg_size > len(text_pool):
                t_cursor = 0
            messages.append(text_pool[t_cursor : t_cursor + msg_size])
            t_cursor += msg_size
        elif bucket < 9:
            # 30% high-entropy binary dumps (SRA / archives / executables)
            if n_cursor + msg_size > len(noise_pool):
                n_cursor = 0
            messages.append(noise_pool[n_cursor : n_cursor + msg_size])
            n_cursor += msg_size
        else:
            # 10% periodic binary frames (UUID / telemetry padding)
            messages.append(periodic_frame)

    actual_bytes = sum(len(m) for m in messages)
    return messages, actual_bytes


def build_synthetic_workload(target_bytes: int, msg_size: int) -> tuple[list[bytes], int]:
    """
    Deterministic 1 GiB synthetic stream (60% JSON/logs, 30% encrypted/random blobs,
    10% periodic binary frames) for zero-download reproducibility.
    """
    log_unit = (
        b'{"ts":"2026-12-11T12:00:00Z","svc":"edge-gateway","region":"eu-central-1",'
        b'"status":200,"latency_ms":1.42,"trace_id":"9f8e7d6c5b4a3f2e1d0c"}\n'
    )
    msg_text = (log_unit * ((msg_size // len(log_unit)) + 1))[:msg_size]

    periodic_frame = (
        b"KAFKA_HDR_V2_TELEMETRY_FRAME____"
        + (b"\xCA\xFE\xBA\xBE\xDE\xAD\xBE\xEF\x01\x02\x03\x04\x05\x06\x07\x08" * 512)
    )[:msg_size]

    # Fast LCG PRNG block (1 MiB) sliced with rotating offsets for high-entropy blobs
    rng_pool = bytearray(1024 * 1024 + msg_size)
    seed = 0x1234_5678
    for i in range(len(rng_pool)):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        rng_pool[i] = (seed >> 24) & 0xFF
    rng_bytes = bytes(rng_pool)

    total_msgs = target_bytes // msg_size
    messages: list[bytes] = []
    for i in range(total_msgs):
        bucket = i % 10
        if bucket < 6:
            messages.append(msg_text)
        elif bucket < 9:
            off = (i * 4099) % (1024 * 1024)
            messages.append(rng_bytes[off : off + msg_size])
        else:
            messages.append(periodic_frame)

    actual_bytes = sum(len(m) for m in messages)
    return messages, actual_bytes


# ---------------------------------------------------------------------------
# Execution Pipelines (Baseline Zstd vs Chromatin RawPass + Zstd)
# ---------------------------------------------------------------------------
def _bind_zero_copy_descriptors(
    msgs: list[bytes],
) -> tuple[list[ctypes.Array[ctypes.c_uint8]], list[tuple[int, int, int]]]:
    pinned: list[ctypes.Array[ctypes.c_uint8]] = []
    descs: list[tuple[int, int, int]] = []
    for idx, m in enumerate(msgs):
        n = len(m)
        c_buf = (ctypes.c_uint8 * n).from_buffer_copy(m)
        pinned.append(c_buf)
        descs.append((idx, ctypes.addressof(c_buf), n))
    return pinned, descs


def _worker_blind_zstd(
    descs: list[tuple[int, int, int]],
    zstd_engine: ZstdEngine,
    max_msg_size: int,
) -> int:
    dst_cap = max_msg_size * 2 + 1024
    dst_buf = ctypes.create_string_buffer(dst_cap)
    total_out = 0
    for _, ptr_addr, src_len in descs:
        total_out += zstd_engine.compress_ptr(ptr_addr, src_len, dst_buf, dst_cap)
    return total_out


def _worker_chromatin_zstd(
    descs: list[tuple[int, int, int]],
    zstd_engine: ZstdEngine,
    max_msg_size: int,
    threshold: float,
    batch_size: int,
) -> tuple[int, int, int, float]:
    demux = ChromatinDemux(
        lhc_bypass_threshold=threshold,
        max_batch_messages=batch_size,
    )
    dst_cap = max_msg_size * 2 + 1024
    dst_buf = ctypes.create_string_buffer(dst_cap)
    total_out = 0
    bypassed_msgs = 0
    bypassed_bytes = 0
    router_sec = 0.0

    for start in range(0, len(descs), batch_size):
        batch_descs = descs[start : start + batch_size]
        t0 = time.perf_counter()
        decisions = demux.route_raw_pointers(batch_descs)
        router_sec += time.perf_counter() - t0

        for (_, ptr_addr, src_len), dec in zip(batch_descs, decisions):
            if dec.is_binary_bypass:
                total_out += src_len
                bypassed_msgs += 1
                bypassed_bytes += src_len
            else:
                total_out += zstd_engine.compress_ptr(ptr_addr, src_len, dst_buf, dst_cap)

    return total_out, bypassed_msgs, bypassed_bytes, router_sec


def run_benchmark_pass(
    messages: list[bytes],
    total_bytes: int,
    zstd_engine: ZstdEngine,
    threads: int,
    threshold: float = 80.0,
    batch_size: int = 256,
) -> dict[str, float | int]:
    max_msg_size = max(len(m) for m in messages)
    shards_msgs: list[list[bytes]] = [[] for _ in range(threads)]
    for idx, msg in enumerate(messages):
        shards_msgs[idx % threads].append(msg)

    # Pre-bind Zero-Copy ring descriptors outside the timed loop
    pinned_shards = []
    shards_descs: list[list[tuple[int, int, int]]] = []
    for s in shards_msgs:
        pinned, descs = _bind_zero_copy_descriptors(s)
        pinned_shards.append(pinned)
        shards_descs.append(descs)

    # 1. Pipeline A: Blind Zstd
    t0 = time.perf_counter()
    if threads == 1:
        baseline_out = _worker_blind_zstd(shards_descs[0], zstd_engine, max_msg_size)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [
                pool.submit(_worker_blind_zstd, d, zstd_engine, max_msg_size)
                for d in shards_descs
            ]
            baseline_out = sum(f.result() for f in futs)
    baseline_sec = time.perf_counter() - t0

    # 2. Pipeline B: Chromatin RawPass + Zstd
    t0 = time.perf_counter()
    if threads == 1:
        chrom_out, byp_msgs, byp_bytes, router_sec = _worker_chromatin_zstd(
            shards_descs[0], zstd_engine, max_msg_size, threshold, batch_size
        )
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [
                pool.submit(
                    _worker_chromatin_zstd,
                    d,
                    zstd_engine,
                    max_msg_size,
                    threshold,
                    batch_size,
                )
                for d in shards_descs
            ]
            results = [f.result() for f in futs]
            chrom_out = sum(r[0] for r in results)
            byp_msgs = sum(r[1] for r in results)
            byp_bytes = sum(r[2] for r in results)
            router_sec = max(r[3] for r in results)
    chrom_sec = time.perf_counter() - t0
    del pinned_shards

    gb = total_bytes / 1e9
    cpu_saved_pct = (1.0 - (chrom_sec / baseline_sec)) * 100.0 if baseline_sec > 0 else 0.0
    speedup = baseline_sec / chrom_sec if chrom_sec > 0 else 0.0
    baseline_mib = baseline_out / (1024 * 1024)
    chrom_mib = chrom_out / (1024 * 1024)
    size_delta_pct = (
        ((chrom_out - baseline_out) / baseline_out) * 100.0 if baseline_out > 0 else 0.0
    )

    return {
        "threads": threads,
        "baseline_sec": baseline_sec,
        "baseline_gbs": gb / baseline_sec,
        "baseline_ratio": total_bytes / baseline_out,
        "baseline_mib": baseline_mib,
        "chrom_sec": chrom_sec,
        "chrom_gbs": gb / chrom_sec,
        "chrom_ratio": total_bytes / chrom_out,
        "chrom_mib": chrom_mib,
        "size_delta_pct": size_delta_pct,
        "router_ms": router_sec * 1000.0,
        "bypass_pct": (byp_bytes / total_bytes) * 100.0,
        "bypass_mib": byp_bytes / (1024 * 1024),
        "bypass_msgs": byp_msgs,
        "cpu_saved_pct": cpu_saved_pct,
        "speedup": speedup,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-End Zstd vs Chromatin RawPass + Zstd Pipeline Benchmark"
    )
    parser.add_argument(
        "--size-mib",
        type=int,
        default=1024,
        help="Total workload size in MiB (default: 1024 MiB = 1 GiB)",
    )
    parser.add_argument(
        "--msg-size",
        type=int,
        default=16384,
        help="Kafka message size in bytes (default: 16384 B = 16 KiB)",
    )
    parser.add_argument(
        "--zstd-level",
        type=int,
        default=3,
        help="Zstd compression level (default: 3, Kafka/Redpanda standard)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force deterministic synthetic stream even if datasets directory exists",
    )
    args = parser.parse_args()

    target_bytes = args.size_mib * 1024 * 1024
    zstd_engine = ZstdEngine(level=args.zstd_level)

    dataset_dir = None if args.synthetic else _discover_dataset_dir()
    mode_label = "SYNTHETIC_1GIB_MIX"
    messages: list[bytes] = []
    total_bytes = 0

    if dataset_dir is not None:
        messages, total_bytes = build_real_corpus_workload(
            dataset_dir, target_bytes, args.msg_size
        )
        if messages:
            mode_label = f"REAL_CORPORA ({dataset_dir})"

    if not messages:
        if dataset_dir is None and not args.synthetic:
            print(
                "[INFO] No external datasets found. Using deterministic synthetic 1 GiB mix.",
                file=sys.stderr,
            )
        messages, total_bytes = build_synthetic_workload(target_bytes, args.msg_size)

    max_cpus = os.cpu_count() or 1
    thread_configs = [1] if max_cpus == 1 else [1, max_cpus]

    print("=" * 88)
    print(
        f"CHROMATIN E2E ZSTD BENCHMARK | {mode_label} | "
        f"{total_bytes / (1024 * 1024):.2f} MiB ({len(messages):,} msgs x {args.msg_size} B)"
    )
    print(f"Codec Backend: {zstd_engine.backend_name} | Host CPUs: {max_cpus}")
    print("=" * 88)

    for threads in thread_configs:
        res = run_benchmark_pass(
            messages=messages,
            total_bytes=total_bytes,
            zstd_engine=zstd_engine,
            threads=threads,
        )
        print(f"\n--- Concurrency: {threads}T ---")
        print(
            f"  [Pipeline A] Blind Zstd Only        : {res['baseline_sec']:6.3f} s | "
            f"{res['baseline_gbs']:6.2f} GB/s | Out: {res['baseline_mib']:6.1f} MiB "
            f"(Ratio: {res['baseline_ratio']:.2f}x)"
        )
        print(
            f"  [Pipeline B] Chromatin + Zstd       : {res['chrom_sec']:6.3f} s | "
            f"{res['chrom_gbs']:6.2f} GB/s | Out: {res['chrom_mib']:6.1f} MiB "
            f"(Ratio: {res['chrom_ratio']:.2f}x)"
        )
        print(
            f"  [Output Footprint] Size Delta       : {res['size_delta_pct']:+5.1f}% "
            f"({res['baseline_mib']:.1f} -> {res['chrom_mib']:.1f} MiB) | "
            f"Uncompressed RawPass: {res['bypass_mib']:.1f} MiB ({res['bypass_pct']:.1f}%)"
        )
        print(
            f"  [Router Overhead] Chromatin Demux   : {res['router_ms']:6.2f} ms "
            f"({res['bypass_msgs']:,} msgs bypassed)"
        )
        print(
            f"  [FinOps Verdict] Wall/CPU Time Saved: {res['cpu_saved_pct']:5.1f}% "
            f"({res['speedup']:.2f}x faster end-to-end)"
        )

    print("\n" + "=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
