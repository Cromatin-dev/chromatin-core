#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_abi import (
    ChromatinChunkBoundary,
    ChromatinDemuxConfig,
    ChromatinDemuxResult,
    ChromatinFFIStateMachine,
    ChromatinKafkaMessage,
    resolve_demux_lib,
    resolve_ingest_lib,
)


def evaluate_seam_accuracy(ingest_so: str | None = None, verbose: bool = False) -> bool:
    resolved = resolve_ingest_lib(ingest_so)
    if not resolved.exists():
        raise FileNotFoundError(f"Spoke 1 shared library not found: {resolved}")

    if verbose:
        print("=" * 78)
        print("[AUDIT 1] CHUNKER STRUCTURAL SEAM COORDINATE ACCURACY (GROUND TRUTH)")
        print("=" * 78)

    lib = ctypes.CDLL(str(resolved))
    lib.chromatin_process_buffer_monolith.argtypes = [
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
    lib.chromatin_process_buffer_monolith.restype = ctypes.c_int

    rng = random.Random(42)
    # Build 5 segments with known ground-truth boundaries:
    seg1_text   = (b"2026-12-01 INFO nova.compute.manager: instance started cleanly.\n" * 64)[:4096]
    seg2_chaos  = bytes(rng.randint(0, 255) for _ in range(4096))
    seg3_zeros  = b"\x00" * 4096
    seg4_json   = (b'{"event":"audit","status":"ok","latency_ms":12,"user":"admin"}\n' * 66)[:4128]  # +32B offset!
    seg5_mirror = (b"\xAA\x55\xFF\x00" * 1024)[:4064]

    stream = seg1_text + seg2_chaos + seg3_zeros + seg4_json + seg5_mirror
    ground_truth_seams = [
        (4096,  "Text -> Random chaos (aligned to macro-stride boundary)"),
        (8192,  "Random chaos -> Zero fill (aligned to macro-stride boundary)"),
        (12288, "Zero fill -> JSON (aligned to macro-stride boundary)"),
        (16416, "JSON -> Mirror noise (+32B intra-cell offset inside 64B cell)"),
    ]

    raw_buf = ctypes.create_string_buffer(stream, len(stream) + 64)
    aligned_addr = (ctypes.addressof(raw_buf) + 31) & ~31
    ctypes.memmove(aligned_addr, stream, len(stream))

    state = ChromatinFFIStateMachine()
    ctypes.memset(ctypes.byref(state), 0, ctypes.sizeof(state))
    out_buf = (ChromatinChunkBoundary * 64)()
    out_cnt = ctypes.c_size_t(0)
    out_cons = ctypes.c_size_t(0)

    status = lib.chromatin_process_buffer_monolith(
        25.0,
        128,
        16384,
        0x516001,
        ctypes.c_void_p(aligned_addr),
        len(stream),
        0,
        ctypes.byref(state),
        out_buf,
        64,
        ctypes.byref(out_cnt),
        ctypes.byref(out_cons),
    )

    if verbose:
        print(f"[+] FFI Status: {status} | Consumed: {out_cons.value}/{len(stream)} B | Chunks: {out_cnt.value}")

    detected_cuts = []
    for i in range(out_cnt.value):
        b = out_buf[i]
        if verbose:
            print(
                f"    [Chunk {i:02d}] offset={b.offset:6d} .. {b.offset + b.length:6d} | "
                f"len={b.length:5d} | LHC={b.lhc_value:6.2f} | switch={b.is_context_switch}"
            )
        if b.offset > 0:
            detected_cuts.append(b.offset)

    if not detected_cuts:
        return False

    if verbose:
        print("-" * 78)

    all_accurate = True
    for true_pos, desc in ground_truth_seams:
        nearest = min(detected_cuts, key=lambda c: abs(c - true_pos))
        err = nearest - true_pos
        # Hardware grid quantization tolerance in SigmaFactor: +-128B (2 x 64B cells)
        ok = abs(err) <= 128
        if not ok:
            all_accurate = False
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] Seam {true_pos:5d} ({desc})")
            print(f"       -> Actual cut: {nearest:5d} (delta: {err:+d} B)")

    return all_accurate and status == 0 and out_cons.value == len(stream)


def evaluate_kafka_mirror_noise(demux_so: str | None = None, verbose: bool = False) -> bool:
    resolved = resolve_demux_lib(demux_so)
    if not resolved.exists():
        raise FileNotFoundError(f"Spoke 2 shared library not found: {resolved}")

    if verbose:
        print("\n" + "=" * 78)
        print("[AUDIT 2] KAFKA MIRROR, CORRUPTED & INDENTED JSON DETECTION")
        print("=" * 78)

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

    rng = random.Random(123)
    header_32b = b"KAFKA_HDR_V2_TOPIC_PARTITION_001"  # exact 32-byte broker header

    # 1. Full palindrome block (A..Z | Z..A) - informational baseline
    half_block = bytes((i * 7 + 3) & 0xFF for i in range(2048))
    palindrome_stream = half_block + half_block[::-1]

    # 2. Periodic 16-byte frames: [8B] + [reverse(8B)] repeating (period 16B)
    frame8 = b"\x10\x20\x30\x40\x50\x60\x70\x80"
    mirror_16b_frames = (frame8 + frame8[::-1]) * 256

    # 3. Periodic 8-byte frames: [4B] + [reverse(4B)] repeating (period 8B)
    frame4 = b"\xCA\xFE\xBA\xBE"
    mirror_8b_frames = (frame4 + frame4[::-1]) * 512

    # 4. Periodic noise preceded by a 32-byte Kafka header (+32B offset verification)
    header_plus_mirror = header_32b + (b"\xAA\x55\xFF\x00" * 1024)

    # 5. Corrupted periodic stream (~14.3% random byte mutations)
    corrupted_mirror = bytearray(b"\xAA\x55" * 2048)
    for idx in range(0, len(corrupted_mirror), 7):
        corrupted_mirror[idx] = rng.randint(0, 255)

    # 6. Solid zero-fill frame (0x00) -> periodic bypass = 1
    solid_zeros = b"\x00" * 4096

    # 7. Pretty-printed JSON with 32-space indentation -> must NOT false-positive (bypass = 0)
    pretty_json = (
        b'{\n                                "field": "value",\n'
        b'                                "status": "active"\n}\n'
    ) * 45

    # 8. Compact structured JSON logs -> must pass through (bypass = 0)
    normal_logs = b'{"ts":"2026-12-01T19:00:00Z","service":"billing","amount":149.50}\n' * 80

    cases = [
        ("1_mirror_16B_frames",    mirror_16b_frames,       1),
        ("2_mirror_8B_frames",     mirror_8b_frames,        1),
        ("3_kafka_hdr32_mirror",   header_plus_mirror,      1),
        ("4_corrupted_mirror_14%", bytes(corrupted_mirror), 1),
        ("5_solid_zeros_4KB",      solid_zeros,             1),
        ("6_pretty_json_32sp",     pretty_json,             0),
        ("7_clean_json_logs",      normal_logs,             0),
        ("8_palindrome_4KB",       palindrome_stream,       0),     # smooth gradient palindrome (LHC ~ 7.1 < 80.0)

    ]

    n = len(cases)
    msgs = (ChromatinKafkaMessage * n)()
    keep_bufs = []
    for i, (_, payload, _) in enumerate(cases):
        b = ctypes.create_string_buffer(payload)
        keep_bufs.append(b)
        msgs[i].msg_id = 500 + i
        msgs[i].data_ptr = ctypes.cast(b, ctypes.c_void_p)
        msgs[i].data_len = len(payload)

    cfg = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=64)
    res = (ChromatinDemuxResult * n)()
    cnt = ctypes.c_size_t(0)

    status = lib.chromatin_demux_process_batch(
        ctypes.byref(cfg),
        msgs,
        n,
        res,
        n,
        ctypes.byref(cnt),
    )
    all_ok = status == 0 and cnt.value == n

    for i, (name, _, exp) in enumerate(cases):
        r = res[i]
        ok = r.is_binary_bypass == exp
        if not ok:
            all_ok = False
        tag = "PASS" if ok else "FAIL"
        if verbose:
            print(
                f"[{tag:4s}] {name:24s} -> bypass={r.is_binary_bypass} "
                f"(exp={exp}), lhc={r.lhc_value:6.2f}"
            )

    return all_ok


# ==============================================================================
# PYTEST ENTRYPOINTS
# ==============================================================================
def test_chunker_seam_coordinate_accuracy():
    assert evaluate_seam_accuracy(verbose=False), "Chunker seam cut exceeded +-128B tolerance"


def test_kafka_mirror_and_edge_patterns():
    assert evaluate_kafka_mirror_noise(verbose=False), "Kafka mirror/edge pattern classification failed"


# ==============================================================================
# STANDALONE CLI RUNNER
# ==============================================================================
if __name__ == "__main__":
    arg_ingest = sys.argv[1] if len(sys.argv) > 1 else None
    arg_demux = sys.argv[2] if len(sys.argv) > 2 else None
    ok1 = evaluate_seam_accuracy(arg_ingest, verbose=True)
    ok2 = evaluate_kafka_mirror_noise(arg_demux, verbose=True)
    print("=" * 78)
    print(f"AUDIT SUMMARY (v5.1.6): {'ALL PASSED' if (ok1 and ok2) else 'ATTENTION NEEDED'}")
    sys.exit(0 if (ok1 and ok2) else 1)
