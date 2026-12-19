#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import json
import struct
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_abi import (
    ChromatinDemuxConfig,
    ChromatinDemuxResult,
    ChromatinKafkaMessage,
    resolve_demux_lib,
)


class ChromatinDemuxStatus:
    SUCCESS = 0
    INVALID_PARAMETERS = 1
    BUFFER_OVERFLOW = 2
    EXECUTION_PANIC = 99


def load_demux_lib(lib_path: str | None = None):
    resolved = resolve_demux_lib(lib_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Spoke 2 shared library not found: {resolved}")

    lib = ctypes.CDLL(str(resolved))
    lib.chromatin_demux_process_batch.argtypes = [
        ctypes.POINTER(ChromatinDemuxConfig),
        ctypes.POINTER(ChromatinKafkaMessage),
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinDemuxResult),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.chromatin_demux_process_batch.restype = ctypes.c_int
    return lib


def _build_realistic_periodic_payloads() -> dict[str, bytes]:
    # 1. Empty Protobuf / C-struct zero-padded payload behind a 32-byte Kafka broker header
    kafka_hdr = b"KAFKA_HDR_V2_TOPIC_PARTITION_001"
    proto_zero_padded = kafka_hdr + (b"\x00" * 4096)

    # 2. Looped 3-byte RGB24 industrial sensor frame with LSB jitter (+1 every 12th pixel)
    sensor_frames = bytearray()
    for i in range(1366):
        b_val = 0x30 + (1 if i % 12 == 0 else 0)
        sensor_frames.extend((0x10, 0x20, b_val))
    sensor_rgb24_jitter = bytes(sensor_frames)

    # 3. Dense 64-bit nanosecond timestamp array (u64 little-endian, low LHC gradient, strict 8B stride)
    base_ts_ns = 1796572800_000_000_000
    u64_timestamps = b"".join(
        struct.pack("<Q", base_ts_ns + (i % 16)) for i in range(512)
    )

    # 4. Duplicated binary UUIDv4 array (16 bytes * 256 = 4096 bytes)
    sample_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678").bytes
    uuid_v4_duplicates = sample_uuid * 256

    # 5. Looped 4-byte RGBA / float32 sensor stream with LSB jitter (every 4th sample shifts 1 byte)
    rgba_frames = bytearray()
    for i in range(1024):
        alpha_val = 0xFF if (i % 4 != 3) else 0xFE
        rgba_frames.extend((0x42, 0x80, 0x10, alpha_val))
    sensor_rgba_jitter = bytes(rgba_frames)

    # 6. Unaligned 33-byte header + 3-byte RGB24 telemetry (tests phase invariance past +32B skip)
    unaligned_hdr_33b = b"KAFKA_HDR_V2_TOPIC_PARTITION_001!"
    rgb24_unaligned_telemetry = unaligned_hdr_33b + (b"\x10\x20\x30" * 1366)

    # 7. Negative control: structured TSV access logs (must NOT trigger bypass -> expected_bypass = 0)
    tsv_access_logs = (
        b"2026-12-06T10:00:01Z\tGET\t/api/v1/items\t200\t14ms\n" * 100
    )

    return {
        "proto_zero_padded": proto_zero_padded,
        "sensor_rgb24_jitter": sensor_rgb24_jitter,
        "u64_timestamps": u64_timestamps,
        "uuid_v4_duplicates": uuid_v4_duplicates,
        "sensor_rgba_jitter": sensor_rgba_jitter,
        "rgb24_unaligned_telemetry": rgb24_unaligned_telemetry,
        "tsv_access_logs": tsv_access_logs,
    }


def collect_demux_cases(lib_path: str | None = None) -> tuple[bool, list[dict], ctypes.CDLL]:
    lib = load_demux_lib(lib_path)
    realistic = _build_realistic_periodic_payloads()

    payloads = {
        "micro_packet_512B":         (b"short kafka event " * 30)[:512],                    # bypass = 0, lhc = 0.0
        "clean_json_text":           (b'{"service":"nova-compute","level":"INFO","msg":"ok"}\n' * 100),  # bypass = 0
        "noise_stride_2B":           b"\xAA\x55" * 2048,                                   # bypass = 1 (stride 2B)
        "noise_stride_3B":           b"\x12\x34\x56" * 1400,                               # bypass = 1 (stride 3B)
        "noise_stride_4B":           b"\xDE\xAD\xBE\xEF" * 1024,                           # bypass = 1 (stride 4B)
        "noise_stride_8B":           b"\x01\x02\x03\x04\x05\x06\x07\x08" * 512,            # bypass = 1 (stride 8B)
        "noise_stride_16B":          b"0123456789ABCDEF" * 256,                            # bypass = 1 (stride 16B)
        "proto_zero_padded":         realistic["proto_zero_padded"],                       # bypass = 1 (+32B hdr + zeros)
        "sensor_rgb24_jitter":       realistic["sensor_rgb24_jitter"],                     # bypass = 1 (3B RGB + jitter)
        "u64_timestamps":            realistic["u64_timestamps"],                          # bypass = 1 (8B u64 array)
        "uuid_v4_duplicates":        realistic["uuid_v4_duplicates"],                      # bypass = 1 (16B binary UUID)
        "sensor_rgba_jitter":        realistic["sensor_rgba_jitter"],                      # bypass = 1 (4B RGBA + jitter)
        "rgb24_unaligned_telemetry": realistic["rgb24_unaligned_telemetry"],               # bypass = 1 (33B hdr + 3B RGB)
        "tsv_access_logs":           realistic["tsv_access_logs"],                         # bypass = 0 (structured TSV)
        "high_entropy_random":       bytes(((i * 131 + 17) ^ (i >> 3)) & 0xFF for i in range(4096)),  # bypass = 1 (LHC >= 80.0)
        "periodic_256b_high_lhc":    bytes(((i * 131 + 17) & 0xFF) for i in range(4096)),  # bypass = 1 via LHC (~127.93), >16B period
    }

    expected_bypass = {
        "micro_packet_512B": 0,
        "clean_json_text": 0,
        "noise_stride_2B": 1,
        "noise_stride_3B": 1,
        "noise_stride_4B": 1,
        "noise_stride_8B": 1,
        "noise_stride_16B": 1,
        "proto_zero_padded": 1,
        "sensor_rgb24_jitter": 1,
        "u64_timestamps": 1,
        "uuid_v4_duplicates": 1,
        "sensor_rgba_jitter": 1,
        "rgb24_unaligned_telemetry": 1,
        "tsv_access_logs": 0,
        "high_entropy_random": 1,
        "periodic_256b_high_lhc": 1,
    }

    n = len(payloads)
    c_buffers = []
    messages = (ChromatinKafkaMessage * n)()
    names = list(payloads.keys())

    for idx, name in enumerate(names):
        raw = payloads[name]
        buf = ctypes.create_string_buffer(raw)
        c_buffers.append(buf)
        messages[idx].msg_id = 1000 + idx
        messages[idx].data_ptr = ctypes.cast(buf, ctypes.c_void_p)
        messages[idx].data_len = len(raw)

    cfg = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=1024)
    results = (ChromatinDemuxResult * n)()
    out_count = ctypes.c_size_t(0)

    # Check BufferOverflow when capacity < message count
    ovf_count = ctypes.c_size_t(0)
    ovf_status = lib.chromatin_demux_process_batch(
        ctypes.byref(cfg),
        messages,
        n,
        results,
        2,
        ctypes.byref(ovf_count),
    )

    status = lib.chromatin_demux_process_batch(
        ctypes.byref(cfg),
        messages,
        n,
        results,
        n,
        ctypes.byref(out_count),
    )

    batch_ok = (
        status == ChromatinDemuxStatus.SUCCESS
        and out_count.value == n
        and ovf_status == ChromatinDemuxStatus.BUFFER_OVERFLOW
    )

    checks = []
    for idx, name in enumerate(names):
        r = results[idx]
        ok = (r.msg_id == 1000 + idx) and (r.is_binary_bypass == expected_bypass[name])
        if name == "micro_packet_512B":
            ok = ok and (r.lhc_value == 0.0)
        elif name in ("high_entropy_random", "periodic_256b_high_lhc"):
            ok = ok and (80.0 <= r.lhc_value < 255.0)
        checks.append({
            "case": name,
            "passed": bool(ok),
            "expected_bypass": expected_bypass[name],
            "lhc_value": r.lhc_value,
            "is_binary_bypass": r.is_binary_bypass,
        })

    return batch_ok, checks, lib


# ==============================================================================
# PYTEST ENTRYPOINTS
# ==============================================================================
def test_demux_batch_status_and_overflow():
    batch_ok, _checks, _lib = collect_demux_cases()
    assert batch_ok, "Batch processing or BufferOverflow status guard failed"


def _assert_demux_case(case_name: str):
    _batch_ok, checks, _lib = collect_demux_cases()
    target = next(c for c in checks if c["case"] == case_name)
    assert target["passed"], (
        f"{case_name} failed: bypass={target['is_binary_bypass']} "
        f"(expected={target['expected_bypass']}), lhc={target['lhc_value']:.2f}"
    )


def test_demux_micro_packet_bypass():
    _assert_demux_case("micro_packet_512B")


def test_demux_clean_json_passthrough():
    _assert_demux_case("clean_json_text")


def test_demux_periodic_stride_2b():
    _assert_demux_case("noise_stride_2B")


def test_demux_periodic_stride_3b():
    _assert_demux_case("noise_stride_3B")


def test_demux_periodic_stride_4b():
    _assert_demux_case("noise_stride_4B")


def test_demux_periodic_stride_8b():
    _assert_demux_case("noise_stride_8B")


def test_demux_periodic_stride_16b():
    _assert_demux_case("noise_stride_16B")


def test_demux_proto_zero_padded():
    _assert_demux_case("proto_zero_padded")


def test_demux_sensor_rgb24_jitter():
    _assert_demux_case("sensor_rgb24_jitter")


def test_demux_u64_timestamps():
    _assert_demux_case("u64_timestamps")


def test_demux_uuid_v4_duplicates():
    _assert_demux_case("uuid_v4_duplicates")


def test_demux_sensor_rgba_jitter():
    _assert_demux_case("sensor_rgba_jitter")


def test_demux_rgb24_unaligned_telemetry():
    _assert_demux_case("rgb24_unaligned_telemetry")


def test_demux_tsv_access_logs_passthrough():
    _assert_demux_case("tsv_access_logs")


def test_demux_high_entropy_lhc_threshold():
    _assert_demux_case("high_entropy_random")
    

def test_demux_periodic_256b_high_lhc_counterexample():
    _assert_demux_case("periodic_256b_high_lhc")

# ==============================================================================
# STANDALONE CLI RUNNER (INCLUDES 800 MiB THROUGHPUT PROBE)
# ==============================================================================
def run_kafka_demux_tests(lib_path: str | None = None, json_out: str | None = None) -> int:
    batch_ok, checks, lib = collect_demux_cases(lib_path)
    all_passed = batch_ok and all(c["passed"] for c in checks)

    print(f"[{'PASS' if batch_ok else 'FAIL'}] Batch status & BufferOverflow guard")
    for c in checks:
        print(
            f"[{'PASS' if c['passed'] else 'FAIL'}] {c['case']:25s} -> "
            f"bypass={c['is_binary_bypass']} (exp={c['expected_bypass']}), lhc={c['lhc_value']:.2f}"
        )

    # 800 MiB throughput burst (256 messages x 64 KiB x 50 iterations)
    cfg = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=1024)
    big_noise = ctypes.create_string_buffer(b"0123456789ABCDEF" * 4096)
    big_ptr = ctypes.cast(big_noise, ctypes.c_void_p)
    BATCH_N = 256
    bench_msgs = (ChromatinKafkaMessage * BATCH_N)()
    for i in range(BATCH_N):
        bench_msgs[i].msg_id = i
        bench_msgs[i].data_ptr = big_ptr
        bench_msgs[i].data_len = 65536
    bench_res = (ChromatinDemuxResult * BATCH_N)()
    bench_cnt = ctypes.c_size_t(0)

    ITERS = 50
    t0 = time.perf_counter()
    for _ in range(ITERS):
        lib.chromatin_demux_process_batch(
            ctypes.byref(cfg),
            bench_msgs,
            BATCH_N,
            bench_res,
            BATCH_N,
            ctypes.byref(bench_cnt),
        )
    dt = time.perf_counter() - t0
    total_bytes = BATCH_N * 65536 * ITERS
    gib_s = (total_bytes / (1024 ** 3)) / dt if dt > 0 else 0.0
    print("-" * 70)
    print(
        f"[PERF] Kafka Demux Throughput (1T SIMD 3-point + RawPass): "
        f"{gib_s:.2f} GiB/s ({total_bytes / (1024**2):.0f} MiB in {dt:.4f} s)"
    )

    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": "v5.1.6-VECTOR_FSM",
                    "passed": all_passed,
                    "throughput_gib_s": round(gib_s, 3),
                    "cases": checks,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    return 0 if all_passed else 1


if __name__ == "__main__":
    arg_lib = sys.argv[1] if len(sys.argv) > 1 else None
    out_json = sys.argv[2] if len(sys.argv) > 2 else None
    sys.exit(run_kafka_demux_tests(arg_lib, out_json))
