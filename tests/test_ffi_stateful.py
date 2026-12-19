#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_abi import (
    ChromatinChunkBoundary,
    ChromatinFFIStateMachine,
    resolve_ingest_lib,
)

class ChromatinStatus:
    SUCCESS = 0
    INVALID_PARAMETERS = 1
    BUFFER_OVERFLOW = 2
    EXECUTION_PANIC = 99
    INVALID_STATE_MISMATCH = 100


FLAG_STATE_VALID = 0b0000_0001
FLAG_ANCHOR_DEFINED = 0b0000_0010
FLAG_EOF_FINALIZED = 0b0000_0100
FLAG_FSM_SIGMA = 0b0000_1000

def load_ingest_lib(lib_path: str | None = None):
    resolved = resolve_ingest_lib(lib_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Spoke 1 shared library not found: {resolved}")

    lib = ctypes.CDLL(str(resolved))
    lib.chromatin_process_buffer_monolith.argtypes = [
        ctypes.c_float,   # config_delta_threshold
        ctypes.c_size_t,  # config_min_chunk_size
        ctypes.c_size_t,  # config_max_chunk_size
        ctypes.c_uint64,  # incoming_session_id
        ctypes.c_void_p,  # base_data_ptr
        ctypes.c_size_t,  # total_data_len
        ctypes.c_size_t,  # start_analysis_offset
        ctypes.POINTER(ChromatinFFIStateMachine),
        ctypes.POINTER(ChromatinChunkBoundary),
        ctypes.c_size_t,  # out_splits_capacity
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.chromatin_process_buffer_monolith.restype = ctypes.c_int
    return lib


def alloc_aligned_buffer(data: bytes):
    raw = ctypes.create_string_buffer(data, len(data) + 64)
    addr = ctypes.addressof(raw)
    aligned_addr = (addr + 31) & ~31
    ctypes.memmove(aligned_addr, data, len(data))
    return raw, ctypes.c_void_p(aligned_addr)


def collect_stateful_results(lib_path: str | None = None) -> list[dict]:
    lib = load_ingest_lib(lib_path)
    results = []

    def record(name: str, ok: bool, info: str):
        results.append({"test": name, "passed": bool(ok), "info": info})

    # --------------------------------------------------------------------------
    # TEST 1 & 2: Re-entrant BufferOverflow (OUT_CAPACITY = 2) & stream continuity
    # --------------------------------------------------------------------------
    low_entropy = b"User prompt data structured log line entry 001.\n" * 128   # 6144 B
    high_entropy = bytes((i * 131 + 17) & 0xFF for i in range(6144))          # 6144 B
    stream = low_entropy + high_entropy + low_entropy + b"X" * 333            # 18765 B (non-1024 multiple)
    total_len = len(stream)
    _keep, data_ptr = alloc_aligned_buffer(stream)

    state = ChromatinFFIStateMachine()
    ctypes.memset(ctypes.byref(state), 0, ctypes.sizeof(state))
    session_id = 0xCAFEBABE_00000001

    OUT_CAP = 2
    out_buf = (ChromatinChunkBoundary * OUT_CAP)()
    out_count = ctypes.c_size_t(0)
    out_consumed = ctypes.c_size_t(0)

    collected_chunks = []
    overflow_hits = 0
    overflow_invariants_ok = True
    iters = 0
    final_status = -1

    while iters < 200:
        iters += 1
        ctypes.memset(out_buf, 0, ctypes.sizeof(out_buf))
        final_status = lib.chromatin_process_buffer_monolith(
            25.0,
            128,
            4096,
            session_id,
            data_ptr,
            total_len,
            0,
            ctypes.byref(state),
            out_buf,
            OUT_CAP,
            ctypes.byref(out_count),
            ctypes.byref(out_consumed),
        )
        for i in range(out_count.value):
            b = out_buf[i]
            collected_chunks.append((b.offset, b.length, b.lhc_value, b.is_context_switch))

        if final_status == ChromatinStatus.BUFFER_OVERFLOW:
            overflow_hits += 1
            if out_count.value != OUT_CAP:
                overflow_invariants_ok = False
            if not (state.hardware_carriage < 1024 and state.hardware_carriage % 64 == 0):
                overflow_invariants_ok = False
        else:
            break

    contiguous = True
    cursor = 0
    max_exceeded = False
    has_context_switch = False
    for off, length, _lhc, sw in collected_chunks:
        if off != cursor or length == 0:
            contiguous = False
        if length > 4096:
            max_exceeded = True
        if sw == 1:
            has_context_switch = True
        cursor += length

    record(
        "Re-entrant BufferOverflow & Stream Continuity",
        final_status == ChromatinStatus.SUCCESS
        and overflow_hits > 0
        and overflow_invariants_ok
        and contiguous
        and cursor == total_len
        and out_consumed.value == total_len
        and (state.flags & FLAG_EOF_FINALIZED) != 0
        and not max_exceeded,
        f"status={final_status}, overflows={overflow_hits}, chunks={len(collected_chunks)}, "
        f"covered={cursor}/{total_len}, context_switches={sum(c[3] for c in collected_chunks)}",
    )
    record(
        "Structural Context Switch Detection (SigmaFactor)",
        has_context_switch,
        f"detected_switches={sum(c[3] for c in collected_chunks)}",
    )

    # --------------------------------------------------------------------------
    # TEST 3: Exact multiple EOF termination (EOF == 1024 * K)
    # --------------------------------------------------------------------------
    exact_stream = b"A" * 4096
    _k2, exact_ptr = alloc_aligned_buffer(exact_stream)
    st2 = ChromatinFFIStateMachine()
    ctypes.memset(ctypes.byref(st2), 0, ctypes.sizeof(st2))
    out2 = (ChromatinChunkBoundary * 16)()
    cnt2, cons2 = ctypes.c_size_t(0), ctypes.c_size_t(0)
    status2 = lib.chromatin_process_buffer_monolith(
        25.0,
        128,
        16384,
        0x1111,
        exact_ptr,
        len(exact_stream),
        0,
        ctypes.byref(st2),
        out2,
        16,
        ctypes.byref(cnt2),
        ctypes.byref(cons2),
    )
    record(
        "Exact Multiple EOF (4096B == 1024 * 4)",
        status2 == ChromatinStatus.SUCCESS
        and cons2.value == 4096
        and (st2.flags & FLAG_EOF_FINALIZED) != 0,
        f"status={status2}, consumed={cons2.value}, chunks={cnt2.value}",
    )

    # --------------------------------------------------------------------------
    # TEST 4: Session ID mismatch guard (InvalidStateMismatch = 100)
    # --------------------------------------------------------------------------
    st_bad_sess = ChromatinFFIStateMachine()
    ctypes.memset(ctypes.byref(st_bad_sess), 0, ctypes.sizeof(st_bad_sess))
    st_bad_sess.flags = FLAG_STATE_VALID
    st_bad_sess.session_id = 0xAAAA_BBBB
    status3 = lib.chromatin_process_buffer_monolith(
        25.0,
        128,
        4096,
        0xCCCC_DDDD,  # foreign session_id
        exact_ptr,
        len(exact_stream),
        0,
        ctypes.byref(st_bad_sess),
        out2,
        16,
        ctypes.byref(cnt2),
        ctypes.byref(cons2),
    )
    record(
        "Session ID Mismatch Guard",
        status3 == ChromatinStatus.INVALID_STATE_MISMATCH,
        f"expected=100, actual={status3}",
    )

    # --------------------------------------------------------------------------
    # TEST 5: Phase 0 gatekeeping (InvalidParameters = 1)
    # --------------------------------------------------------------------------
    st_zero = ChromatinFFIStateMachine()
    ctypes.memset(ctypes.byref(st_zero), 0, ctypes.sizeof(st_zero))
    s_short = lib.chromatin_process_buffer_monolith(
        25.0,
        128,
        4096,
        0x2222,
        exact_ptr,
        512,
        0,  # < 1024B
        ctypes.byref(st_zero),
        out2,
        16,
        ctypes.byref(cnt2),
        ctypes.byref(cons2),
    )
    s_bad_cfg = lib.chromatin_process_buffer_monolith(
        25.0,
        2048,
        1024,
        0x2222,  # min > max
        exact_ptr,
        4096,
        0,
        ctypes.byref(st_zero),
        out2,
        16,
        ctypes.byref(cnt2),
        ctypes.byref(cons2),
    )
    s_nan = lib.chromatin_process_buffer_monolith(
        float("nan"),
        128,
        4096,
        0x2222,
        exact_ptr,
        4096,
        0,
        ctypes.byref(st_zero),
        out2,
        16,
        ctypes.byref(cnt2),
        ctypes.byref(cons2),
    )
    record(
        "Phase 0 Parameter Sanitization (<1024B, min>max, NaN)",
        s_short == 1 and s_bad_cfg == 1 and s_nan == 1,
        f"short={s_short}, min>max={s_bad_cfg}, nan={s_nan}",
    )

    return results

# ==============================================================================
# PYTEST ENTRYPOINTS
# ==============================================================================

def _assert_case(index: int):
    item = collect_stateful_results()[index]
    assert item["passed"], f"{item['test']} failed ({item['info']})"


def test_reentrant_buffer_overflow_and_continuity():
    _assert_case(0)


def test_semantic_context_switch_detection():
    _assert_case(1)


def test_exact_multiple_eof():
    _assert_case(2)


def test_session_id_mismatch_guard():
    _assert_case(3)


def test_phase0_parameter_sanitization():
    _assert_case(4)


# ==============================================================================
# STANDALONE CLI RUNNER
# ==============================================================================
def run_stateful_tests(lib_path: str | None = None, json_out: str | None = None) -> int:
    results = collect_stateful_results(lib_path)
    for item in results:
        print(f"[{'PASS' if item['passed'] else 'FAIL'}] {item['test']}: {item['info']}")

    all_passed = all(r["passed"] for r in results)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"passed": all_passed, "results": results}, f, indent=2, ensure_ascii=False)

    print("-" * 70)
    print(f"STATEFUL FFI SUITE: {'ALL PASSED' if all_passed else 'FAILED'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    arg_lib = sys.argv[1] if len(sys.argv) > 1 else None
    out_json = sys.argv[2] if len(sys.argv) > 2 else None
    sys.exit(run_stateful_tests(arg_lib, out_json))
