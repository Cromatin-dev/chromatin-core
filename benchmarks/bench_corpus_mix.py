#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests"))

from test_abi import (  # type: ignore[import-not-found]
    ChromatinChunkBoundary,
    ChromatinDemuxConfig,
    ChromatinDemuxResult,
    ChromatinFFIStateMachine,
    ChromatinKafkaMessage,
    resolve_demux_lib,
    resolve_ingest_lib,
)


def load_libs():
    ingest_path = resolve_ingest_lib()
    demux_path = resolve_demux_lib()
    if not ingest_path.exists():
        raise FileNotFoundError(f"Spoke 1 library not found: {ingest_path} (run `make build` first)")
    if not demux_path.exists():
        raise FileNotFoundError(f"Spoke 2 library not found: {demux_path} (run `make build` first)")

    ingest = ctypes.CDLL(str(ingest_path))
    ingest.chromatin_process_buffer_monolith.argtypes = [
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinFFIStateMachine),
        ctypes.POINTER(ChromatinChunkBoundary),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    ingest.chromatin_process_buffer_monolith.restype = ctypes.c_int

    demux = ctypes.CDLL(str(demux_path))
    demux.chromatin_demux_process_batch.argtypes = [
        ctypes.POINTER(ChromatinDemuxConfig),
        ctypes.POINTER(ChromatinKafkaMessage),
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinDemuxResult),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    demux.chromatin_demux_process_batch.restype = ctypes.c_int

    return ingest, demux


def discover_real_corpora(datasets_dir: Path) -> list[tuple[str, bytes, bool]]:
    """
    Returns a list of (name, data_bytes, is_useful_text_or_structured).
    Looks for Silesia, OpenStack logs, and SRA dumps inside datasets_dir.
    """
    if not datasets_dir.exists():
        return []

    targets = [
        ("nova.log", False, 64 * 1024 * 1024),
        ("cinder.log", False, 64 * 1024 * 1024),
        ("openstack_normal1.log", False, 64 * 1024 * 1024),
        ("openstack_normal2.log", False, 64 * 1024 * 1024),
        ("openstack_abnormal.log", False, 64 * 1024 * 1024),
        ("OpenStack_2k.log", False, 64 * 1024 * 1024),
        ("dickens", False, 32 * 1024 * 1024),
        ("webster", False, 32 * 1024 * 1024),
        ("xml", False, 32 * 1024 * 1024),
        ("osdb", False, 32 * 1024 * 1024),
        ("mozilla", True, 64 * 1024 * 1024),
        ("sao", True, 32 * 1024 * 1024),
        ("x-ray", True, 32 * 1024 * 1024),
        ("mr", True, 32 * 1024 * 1024),
        ("nci", True, 32 * 1024 * 1024),
        ("SRR1810902", True, 128 * 1024 * 1024),
    ]

    found = []
    for filename, expect_bypass, max_read in targets:
        matches = list(datasets_dir.rglob(filename))
        for p in matches:
            if p.is_file() and p.stat().st_size >= 64 * 1024:
                with open(p, "rb") as f:
                    blob = f.read(max_read)
                found.append((filename, blob, expect_bypass))
                break
    return found


def build_synthetic_mix(target_bytes: int = 256 * 1024 * 1024) -> list[tuple[str, bytes, bool]]:
    """
    Deterministic 256 MiB mixed workload when external datasets are not downloaded.
    """
    quarter = target_bytes // 4
    logs = (
        b'2026-12-01 12:00:01.412 INFO nova.compute.manager [req-8a91] Instance spawned in 1.42s\n'
        * (quarter // 86 + 1)
    )[:quarter]
    json_stream = (
        b'{"event":"vector_upsert","tenant":"enterprise-01","dim":1536,"tokens":512,"ok":true}\n'
        * (quarter // 84 + 1)
    )[:quarter]
    periodic_uuid = (
        b"KAFKA_HDR_V2_TOPIC_PARTITION_001" + b"\xCA\xFE\xBA\xBE\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xAA\xBB" * 512
    )
    periodic_stream = (periodic_uuid * (quarter // len(periodic_uuid) + 1))[:quarter]

    # Fast LCG-like byte block repeated with mutation for high-entropy stream
    base_chaos = bytearray(65536)
    seed = 0x12345678
    for i in range(len(base_chaos)):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        base_chaos[i] = (seed >> 24) & 0xFF
    chaos_stream = (bytes(base_chaos) * (quarter // len(base_chaos) + 1))[:quarter]

    return [
        ("synthetic_openstack_logs", logs, False),
        ("synthetic_rag_json", json_stream, False),
        ("synthetic_periodic_frames", periodic_stream, True),
        ("synthetic_high_entropy", chaos_stream, True),
    ]


def slice_segments(corpora: list[tuple[str, bytes, bool]], seg_size: int = 8192):
    rng = random.Random(2026)
    segments = []  # (raw_bytes, expect_bypass)
    for _name, blob, expect_bypass in corpora:
        for off in range(0, len(blob) - seg_size + 1, seg_size):
            segments.append((blob[off : off + seg_size], expect_bypass))
    rng.shuffle(segments)
    return segments


def bench_rag_ingest(ingest_lib, stream_bytes: bytes, workers: int) -> tuple[float, float, int]:
    total_len = len(stream_bytes)
    effective_workers = max(1, min(workers, total_len // 1024))
    slice_len = (total_len // effective_workers) & ~1023
    slices = []
    for w in range(effective_workers):
        start = w * slice_len
        end = total_len if w == effective_workers - 1 else (w + 1) * slice_len
        chunk = stream_bytes[start:end]
        if len(chunk) < 1024:
            continue
        raw_buf = ctypes.create_string_buffer(chunk, len(chunk) + 64)
        aligned_addr = (ctypes.addressof(raw_buf) + 31) & ~31
        ctypes.memmove(aligned_addr, chunk, len(chunk))
        slices.append((raw_buf, aligned_addr, len(chunk)))

    def worker_fn(item):
        _keep, addr, length = item
        state = ChromatinFFIStateMachine()
        ctypes.memset(ctypes.byref(state), 0, ctypes.sizeof(state))
        out_cap = 256
        out_buf = (ChromatinChunkBoundary * out_cap)()
        out_cnt = ctypes.c_size_t(0)
        out_cons = ctypes.c_size_t(0)
        cuts = 0
        while True:
            st = ingest_lib.chromatin_process_buffer_monolith(
                25.0,
                128,
                16384,
                0xABCD01,
                ctypes.c_void_p(addr),
                length,
                0,
                ctypes.byref(state),
                out_buf,
                out_cap,
                ctypes.byref(out_cnt),
                ctypes.byref(out_cons),
            )
            cuts += out_cnt.value
            if st == 0:
                break
            if st != 2:
                raise RuntimeError(f"Unexpected ingest status: {st}")
        return length, cuts

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(worker_fn, slices))
    dt = time.perf_counter() - t0

    processed = sum(r[0] for r in results)
    total_cuts = sum(r[1] for r in results)
    gb_s = (processed / 1e9) / dt if dt > 0 else 0.0
    gib_s = (processed / (1024**3)) / dt if dt > 0 else 0.0
    return gb_s, gib_s, total_cuts


def bench_kafka_demux(demux_lib, segments: list[tuple[bytes, bool]], workers: int):
    # Pin all segment buffers and pre-populate C-ABI descriptor arrays before timing
    # (avoids Python GIL overhead on per-message ctypes attribute writes during measurement)
    pinned_refs = []
    batch_size = 256
    prepared_batches = []

    for i in range(0, len(segments), batch_size):
        chunk = segments[i : i + batch_size]
        n = len(chunk)
        msgs_arr = (ChromatinKafkaMessage * n)()
        res_arr = (ChromatinDemuxResult * n)()
        batch_bytes = 0
        expected_flags = bytearray(n)
        seg_lengths = [0] * n

        for idx, (raw, exp) in enumerate(chunk):
            buf = ctypes.create_string_buffer(raw)
            pinned_refs.append(buf)
            seg_len = len(raw)
            msgs_arr[idx].msg_id = idx
            msgs_arr[idx].data_ptr = ctypes.cast(buf, ctypes.c_void_p)
            msgs_arr[idx].data_len = seg_len
            batch_bytes += seg_len
            seg_lengths[idx] = seg_len
            expected_flags[idx] = 1 if exp else 0

        prepared_batches.append((msgs_arr, res_arr, n, batch_bytes, bytes(expected_flags), seg_lengths))
 
    shard_size = max(1, (len(prepared_batches) + workers - 1) // workers)
    shards = [prepared_batches[i : i + shard_size] for i in range(0, len(prepared_batches), shard_size)]


    def worker_fn(worker_batches):
        cfg = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=batch_size)
        cnt = ctypes.c_size_t(0)
        bytes_done = 0
        bypass_bytes = 0
        tp = fp = tn = fn = 0

        for msgs_arr, res_arr, n, batch_bytes, exp_flags, seg_lengths in worker_batches:
            st = demux_lib.chromatin_demux_process_batch(
                ctypes.byref(cfg),
                msgs_arr,
                n,
                res_arr,
                n,
                ctypes.byref(cnt),
            )
            if st != 0:
                raise RuntimeError(f"Unexpected demux status: {st}")
            
            bytes_done += batch_bytes
            # Bulk-read 16-byte ChromatinDemuxResult structs (msg_id:8B + lhc_score:4B -> is_binary_bypass at offset 12)
            raw_res = memoryview(res_arr).cast("B")
            for idx in range(n):
                got_bypass = raw_res[idx * 16 + 12] == 1
                exp_bypass = exp_flags[idx] == 1
                if got_bypass:
                    bypass_bytes += seg_lengths[idx]
                if got_bypass and exp_bypass:
                    tp += 1
                elif got_bypass and not exp_bypass:
                    fp += 1
                elif not got_bypass and not exp_bypass:
                    tn += 1
                else:
                    fn += 1

        return bytes_done, bypass_bytes, tp, fp, tn, fn

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        stats = list(pool.map(worker_fn, shards))
    dt = time.perf_counter() - t0

    total_bytes = sum(s[0] for s in stats)
    total_bypass = sum(s[1] for s in stats)
    tp = sum(s[2] for s in stats)
    fp = sum(s[3] for s in stats)
    tn = sum(s[4] for s in stats)
    fn = sum(s[5] for s in stats)

    gb_s = (total_bytes / 1e9) / dt if dt > 0 else 0.0
    gib_s = (total_bytes / (1024**3)) / dt if dt > 0 else 0.0
    bypass_pct = (total_bypass / total_bytes * 100.0) if total_bytes > 0 else 0.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 100.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 100.0

    return {
        "gb_s": gb_s,
        "gib_s": gib_s,
        "bypass_pct": bypass_pct,
        "precision": precision,
        "recall": recall,
        "fp": fp,
        "segments": len(segments),
    }


def main() -> int:
    ingest_lib, demux_lib = load_libs()
    datasets_dir = Path(os.getenv("CHROMATIN_DATASETS_DIR", str(REPO_ROOT / "datasets")))
    corpora = discover_real_corpora(datasets_dir)

    if corpora:
        mode = "REAL_CORPORA"
        print(f"[INFO] Loaded {len(corpora)} real corpus files from: {datasets_dir}")
    else:
        mode = "SYNTHETIC_FALLBACK"
        print(
            f"[INFO] No external datasets found in '{datasets_dir}'. "
            "Running on deterministic 256 MiB synthetic mixed workload "
            "(run `./scripts/fetch_datasets.sh` for real corpora).",
            file=sys.stderr,
        )
        corpora = build_synthetic_mix(256 * 1024 * 1024)

    segments = slice_segments(corpora, seg_size=8192)
    flat_stream = b"".join(seg[0] for seg in segments)
    cpu_count = os.cpu_count() or 4

    print("=" * 78)
    print(f"CHROMATIN CORE C-FFI CORPUS BENCHMARK ({mode} | {len(flat_stream) / (1024**2):.2f} MiB | {cpu_count} CPUs)")
    print("=" * 78)

    rag_1t_gb, rag_1t_gib, cuts_1t = bench_rag_ingest(ingest_lib, flat_stream, workers=1)
    rag_nt_gb, rag_nt_gib, cuts_nt = bench_rag_ingest(ingest_lib, flat_stream, workers=cpu_count)
    print(f"[Spoke 1: RAG Chunker 1T ] {rag_1t_gb:6.2f} GB/s ({rag_1t_gib:6.2f} GiB/s) | cuts={cuts_1t}")
    print(f"[Spoke 1: RAG Chunker {cpu_count:2d}T] {rag_nt_gb:6.2f} GB/s ({rag_nt_gib:6.2f} GiB/s) | cuts={cuts_nt}")

    demux_1t = bench_kafka_demux(demux_lib, segments, workers=1)
    demux_nt = bench_kafka_demux(demux_lib, segments, workers=cpu_count)
    print(
        f"[Spoke 2: Kafka Demux 1T ] {demux_1t['gb_s']:6.2f} GB/s ({demux_1t['gib_s']:6.2f} GiB/s) | "
        f"RawPass={demux_1t['bypass_pct']:.1f}% | Precision={demux_1t['precision']:.2f}% | FP={demux_1t['fp']}"
    )
    print(
        f"[Spoke 2: Kafka Demux {cpu_count:2d}T] {demux_nt['gb_s']:6.2f} GB/s ({demux_nt['gib_s']:6.2f} GiB/s) | "
        f"RawPass={demux_nt['bypass_pct']:.1f}% | Precision={demux_nt['precision']:.2f}% | FP={demux_nt['fp']}"
    )
    print("=" * 78)

    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mode": mode,
                    "bytes": len(flat_stream),
                    "cpus": cpu_count,
                    "rag_1t_gb_s": round(rag_1t_gb, 2),
                    "rag_nt_gb_s": round(rag_nt_gb, 2),
                    "demux_1t_gb_s": round(demux_1t["gb_s"], 2),
                    "demux_nt_gb_s": round(demux_nt["gb_s"], 2),
                    "rawpass_pct": round(demux_nt["bypass_pct"], 2),
                    "precision_pct": round(demux_nt["precision"], 2),
                    "false_positives": demux_nt["fp"],
                },
                f,
                indent=2,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
