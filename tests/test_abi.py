#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path



def _shared_lib_name(base: str) -> str:
    if sys.platform == "darwin":
        return f"lib{base}.dylib"
    if sys.platform == "win32":
        return f"{base}.dll"
    return f"lib{base}.so"


def _resolve_crate_lib(
    crate_dir: str,
    lib_base: str,
    env_var: str,
    explicit_path: str | None = None,
) -> Path:
    if explicit_path:
        return Path(explicit_path).resolve()
    env_val = os.getenv(env_var)
    if env_val:
        return Path(env_val).resolve()

    repo_root = Path(__file__).resolve().parent.parent
    lib_filename = _shared_lib_name(lib_base)
    candidates = [
        repo_root / "crates" / crate_dir / "target" / "release" / lib_filename,
        repo_root / crate_dir / "target" / "release" / lib_filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_ingest_lib(explicit_path: str | None = None) -> Path:
    return _resolve_crate_lib(
        "chromatin-smart-ingest",
        "chromatin_smart_ingest",
        "CHROMATIN_INGEST_LIB",
        explicit_path,
    )


def resolve_demux_lib(explicit_path: str | None = None) -> Path:
    return _resolve_crate_lib(
        "chromatin-kafka-demux",
        "chromatin_kafka_demux",
        "CHROMATIN_DEMUX_LIB",
        explicit_path,
    )


# ==============================================================================
# C-ABI STRUCTURES SPOKE 1: chromatin-smart-ingest (v5.1.6)
# ==============================================================================
class ChromatinChunkBoundary(ctypes.Structure):
    # Do NOT set _pack_ = 1! Rust #[repr(C)] enforces 8-byte alignment:
    # offset(8) + length(8) + lhc_value(4) + is_context_switch(1) + pad(3) = 24B
    _fields_ = [
        ("offset", ctypes.c_size_t),
        ("length", ctypes.c_size_t),
        ("lhc_value", ctypes.c_float),
        ("is_context_switch", ctypes.c_uint8),
    ]


class ChromatinFFIStateMachine(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("session_id", ctypes.c_uint64),            # offset 0  (8B)
        ("hardware_carriage", ctypes.c_size_t),     # offset 8  (8B)
        ("logical_boundary", ctypes.c_size_t),      # offset 16 (8B)
        ("current_stride_start", ctypes.c_size_t),  # offset 24 (8B)
        ("anchor_lhc", ctypes.c_float),             # offset 32 (4B)
        ("flags", ctypes.c_uint8),                  # offset 36 (1B)
        ("_pad", ctypes.c_uint8 * 3),               # offset 37 (3B) -> total 40B
    ]


# ==============================================================================
# C-ABI STRUCTURES SPOKE 2: chromatin-kafka-demux (v5.1.6)
# ==============================================================================
class ChromatinDemuxConfig(ctypes.Structure):
    _fields_ = [
        ("lhc_bypass_threshold", ctypes.c_float),
        ("max_batch_messages", ctypes.c_size_t),
    ]


class ChromatinKafkaMessage(ctypes.Structure):
    _fields_ = [
        ("msg_id", ctypes.c_uint64),
        ("data_ptr", ctypes.c_void_p),
        ("data_len", ctypes.c_size_t),
    ]


class ChromatinDemuxResult(ctypes.Structure):
    _fields_ = [
        ("msg_id", ctypes.c_uint64),
        ("lhc_value", ctypes.c_float),
        ("is_binary_bypass", ctypes.c_uint8),
    ]


# ==============================================================================
# SINGLE SOURCE OF TRUTH: ABI CHECKS
# ==============================================================================
def collect_layout_checks() -> list[dict]:
    expected_offsets = {
        "session_id": 0,
        "hardware_carriage": 8,
        "logical_boundary": 16,
        "current_stride_start": 24,
        "anchor_lhc": 32,
        "flags": 36,
        "_pad": 37,
    }
    actual_offsets = {
        field: getattr(ChromatinFFIStateMachine, field).offset
        for field in expected_offsets
    }

    checks = [
        (
            "sizeof(ChromatinFFIStateMachine) == 40",
            ctypes.sizeof(ChromatinFFIStateMachine) == 40,
            f"actual={ctypes.sizeof(ChromatinFFIStateMachine)}",
        ),
        (
            "alignof(ChromatinFFIStateMachine) == 8",
            ctypes.alignment(ChromatinFFIStateMachine) == 8,
            f"actual={ctypes.alignment(ChromatinFFIStateMachine)}",
        ),
        (
            "ChromatinFFIStateMachine field offsets",
            actual_offsets == expected_offsets,
            f"actual={actual_offsets}",
        ),
        (
            "sizeof(ChromatinChunkBoundary) == 24",
            ctypes.sizeof(ChromatinChunkBoundary) == 24,
            f"actual={ctypes.sizeof(ChromatinChunkBoundary)}",
        ),
        (
            "alignof(ChromatinChunkBoundary) == 8",
            ctypes.alignment(ChromatinChunkBoundary) == 8,
            f"actual={ctypes.alignment(ChromatinChunkBoundary)}",
        ),
        (
            "sizeof(ChromatinDemuxConfig) == 16",
            ctypes.sizeof(ChromatinDemuxConfig) == 16,
            f"actual={ctypes.sizeof(ChromatinDemuxConfig)}",
        ),
        (
            "alignof(ChromatinDemuxConfig) == 8",
            ctypes.alignment(ChromatinDemuxConfig) == 8,
            f"actual={ctypes.alignment(ChromatinDemuxConfig)}",
        ),
        (
            "sizeof(ChromatinKafkaMessage) == 24",
            ctypes.sizeof(ChromatinKafkaMessage) == 24,
            f"actual={ctypes.sizeof(ChromatinKafkaMessage)}",
        ),
        (
            "alignof(ChromatinKafkaMessage) == 8",
            ctypes.alignment(ChromatinKafkaMessage) == 8,
            f"actual={ctypes.alignment(ChromatinKafkaMessage)}",
        ),
        (
            "sizeof(ChromatinDemuxResult) == 16",
            ctypes.sizeof(ChromatinDemuxResult) == 16,
            f"actual={ctypes.sizeof(ChromatinDemuxResult)}",
        ),
        (
            "alignof(ChromatinDemuxResult) == 8",
            ctypes.alignment(ChromatinDemuxResult) == 8,
            f"actual={ctypes.alignment(ChromatinDemuxResult)}",
        ),
    ]
    return [
        {"name": name, "passed": bool(cond), "detail": detail}
        for name, cond, detail in checks
    ]


def collect_symbol_checks(
    ingest_so_path: str | None = None,
    demux_so_path: str | None = None,
) -> list[dict]:
    results = []
    for label, path, symbol in [
        ("Spoke 1 symbol", resolve_ingest_lib(ingest_so_path), "chromatin_process_buffer_monolith"),
        ("Spoke 2 symbol", resolve_demux_lib(demux_so_path), "chromatin_demux_process_batch"),
    ]:
        if not path.exists():
            results.append({"name": label, "passed": False, "detail": f"file not found: {path}"})
            continue
        try:
            lib = ctypes.CDLL(str(path))
            has_sym = hasattr(lib, symbol)
            results.append({"name": label, "passed": has_sym, "detail": f"{symbol} in {path.name}"})
        except Exception as e:
            results.append({"name": label, "passed": False, "detail": f"dlopen error: {e}"})
    return results

def collect_c_header_checks() -> list[dict]:
    repo_root = Path(__file__).resolve().parent.parent
    header_path = repo_root / "include" / "chromatin.h"
    if not header_path.exists():
        return [{"name": "C header exists", "passed": False, "detail": f"missing: {header_path}"}]

    results = []
    compilers = [
        ("C11 header syntax & _Static_assert", ["cc", "gcc", "clang"], ["-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"]),
        ("C++11 header syntax & static_assert", ["c++", "g++", "clang++"], ["-std=c++11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"]),
    ]
    for label, bins, flags in compilers:
        compiler = next((b for b in bins if shutil.which(b)), None)
        if compiler is None:
            results.append({"name": label, "passed": True, "detail": "skipped (compiler not found)"})
            continue
        proc = subprocess.run(
            [compiler, *flags, str(header_path)],
            capture_output=True,
            text=True,
        )
        ok = proc.returncode == 0
        detail = f"{compiler} ok" if ok else (proc.stderr.strip() or f"exit={proc.returncode}")
        results.append({"name": label, "passed": ok, "detail": detail})

    return results


# ==============================================================================
# PYTEST ENTRYPOINTS
# ==============================================================================
def test_abi_layouts():
    for item in collect_layout_checks():
        assert item["passed"], f"{item['name']} failed ({item['detail']})"


def test_shared_library_symbols():
    for item in collect_symbol_checks():
        assert item["passed"], f"{item['name']} failed ({item['detail']})"


def test_c_header_syntax_and_static_asserts():
    for item in collect_c_header_checks():
        assert item["passed"], f"{item['name']} failed ({item['detail']})"


# ==============================================================================
# STANDALONE CLI RUNNER
# ==============================================================================
def run_abi_gate(
    ingest_so_path: str | None = None,
    demux_so_path: str | None = None,
    json_out: str | None = None,
) -> int:
    all_checks = (
        collect_layout_checks()
        + collect_symbol_checks(ingest_so_path, demux_so_path)
        + collect_c_header_checks()
    )
    passed = all(c["passed"] for c in all_checks)
    report = {"version": "v5.1.6-VECTOR_FSM", "checks": all_checks, "passed": passed}

    for item in all_checks:
        status_str = "PASS" if item["passed"] else "FAIL"
        print(f"[{status_str}] {item['name']}: {item['detail']}")

    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print("-" * 70)
    print(f"ABI GATE RESULT: {'GREEN (PASSED)' if passed else 'RED (FAILED)'}")
    return 0 if passed else 1



if __name__ == "__main__":
    arg_ingest = sys.argv[1] if len(sys.argv) > 1 else None
    arg_demux = sys.argv[2] if len(sys.argv) > 2 else None
    out_json = sys.argv[3] if len(sys.argv) > 3 else None
    sys.exit(run_abi_gate(arg_ingest, arg_demux, out_json))
