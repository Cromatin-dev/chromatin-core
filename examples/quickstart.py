#!/usr/bin/env python3
"""
Chromatin Core — Visual 30-Second Quickstart
Demonstrates both C-FFI Spokes using Python's built-in `ctypes` (zero dependencies):
  1. Spoke 1 (`chromatin-smart-ingest`): Visually shows where and why a mixed
     stream (Logs -> High-Entropy Binary -> JSON) is split into structural chunks.
  2. Spoke 2 (`chromatin-kafka-demux`): Routes a mixed batch of Kafka messages
     between `RawPass` (zero-compression bypass) and `Zstd/LZ4` compression.

Run after `make build`:
    python3 examples/quickstart.py
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# C-ABI Struct Definitions (64-bit host: x86_64 / aarch64)
# ---------------------------------------------------------------------------


class ChromatinFFIStateMachine(ctypes.Structure):
    """Exact 40-byte C-ABI state contract for `chromatin-smart-ingest`."""

    _fields_ = [
        ("session_id", ctypes.c_uint64),
        ("hardware_carriage", ctypes.c_size_t),
        ("logical_boundary", ctypes.c_size_t),
        ("current_stride_start", ctypes.c_size_t),
        ("anchor_lhc", ctypes.c_float),
        ("flags", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class ChromatinChunkBoundary(ctypes.Structure):
    """24-byte C-ABI output descriptor for a detected structural chunk."""

    _fields_ = [
        ("offset", ctypes.c_size_t),
        ("length", ctypes.c_size_t),
        ("lhc_value", ctypes.c_float),
        ("is_context_switch", ctypes.c_uint8),
    ]


class ChromatinDemuxConfig(ctypes.Structure):
    """16-byte C-ABI configuration for `chromatin-kafka-demux`."""

    _fields_ = [
        ("lhc_bypass_threshold", ctypes.c_float),
        ("max_batch_messages", ctypes.c_size_t),
    ]


class ChromatinKafkaMessage(ctypes.Structure):
    """24-byte C-ABI zero-copy input message descriptor."""

    _fields_ = [
        ("msg_id", ctypes.c_uint64),
        ("data_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("data_len", ctypes.c_size_t),
    ]


class ChromatinDemuxResult(ctypes.Structure):
    """16-byte C-ABI routing decision for a single message."""

    _fields_ = [
        ("msg_id", ctypes.c_uint64),
        ("lhc_value", ctypes.c_float),
        ("is_binary_bypass", ctypes.c_uint8),
    ]


assert ctypes.sizeof(ChromatinFFIStateMachine) == 40
assert ctypes.sizeof(ChromatinChunkBoundary) == 24
assert ctypes.sizeof(ChromatinDemuxConfig) == 16
assert ctypes.sizeof(ChromatinKafkaMessage) == 24
assert ctypes.sizeof(ChromatinDemuxResult) == 16


# ---------------------------------------------------------------------------
# Shared Library Resolver (Linux .so / macOS .dylib / Windows .dll)
# ---------------------------------------------------------------------------


def resolve_cdylib(crate_dir: str, lib_stem: str, env_override: str) -> Path:
    explicit = os.getenv(env_override)
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p

    repo_root = Path(__file__).resolve().parent.parent
    if sys.platform == "darwin":
        filename = f"lib{lib_stem}.dylib"
    elif os.name == "nt":
        filename = f"{lib_stem}.dll"
    else:
        filename = f"lib{lib_stem}.so"

    candidates = [
        repo_root / crate_dir / "target" / "release" / filename,
        repo_root / "crates" / crate_dir / "target" / "release" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Could not locate {filename}. Run `make build` first.\n"
        f"Searched: {', '.join(str(c) for c in candidates)}"
    )


def format_preview(raw: bytes, max_chars: int = 36) -> str:
    """Renders a single-line human-readable preview of bytes (ASCII or hex)."""
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in raw[:max_chars])
    if printable >= len(raw[:max_chars]) * 0.75:
        text = raw[:max_chars].decode("ascii", errors="replace").replace("\n", "\\n")
        return f'"{text}..."'
    hex_str = " ".join(f"{b:02X}" for b in raw[:12])
    return f"<BINARY hex: {hex_str} ...>"


# ---------------------------------------------------------------------------
# Demo 1: Spoke 1 — Visual structural Stream Splitting (`chromatin-smart-ingest`)
# ---------------------------------------------------------------------------


def demo_rag_structural_chunker(lib_path: Path) -> None:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.chromatin_process_buffer_monolith
    fn.argtypes = [
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinFFIStateMachine),
        ctypes.POINTER(ChromatinChunkBoundary),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    fn.restype = ctypes.c_int

    # Build a 3-part mixed stream with true ground-truth transition points:
    #   Part A: Structured server logs (~4,096 B)
    #   Part B: High-entropy binary dump (4,096 B)
    #   Part C: Structured JSON records (~4,096 B)
    log_line = b"2026-12-05T10:15:01Z INFO [worker-04] Request completed in 1.8ms\n"
    part_logs = log_line * (4096 // len(log_line))

    seed = 0x12345678
    part_binary = bytearray(4096)
    for i in range(len(part_binary)):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        part_binary[i] = (seed >> 24) & 0xFF

    json_line = b'{"event":"audit_ok","region":"eu-central-1","replicas":12}\n'
    part_json = json_line * (4096 // len(json_line))

    seam_1 = len(part_logs)
    seam_2 = seam_1 + len(part_binary)
    stream = part_logs + bytes(part_binary) + part_json
    buf = (ctypes.c_uint8 * len(stream)).from_buffer_copy(stream)

    state = ChromatinFFIStateMachine()
    splits_cap = 32
    out_splits = (ChromatinChunkBoundary * splits_cap)()
    out_count = ctypes.c_size_t(0)
    out_consumed = ctypes.c_size_t(0)

    chunks: list[tuple[int, int, float, int]] = []
    while True:
        status = fn(
            25.0,  # delta_threshold
            128,  # min_chunk_size
            8192,  # max_chunk_size
            0xC0DE_2026,
            buf,
            len(stream),
            0,
            ctypes.byref(state),
            out_splits,
            splits_cap,
            ctypes.byref(out_count),
            ctypes.byref(out_consumed),
        )
        for i in range(out_count.value):
            b = out_splits[i]
            chunks.append((b.offset, b.length, b.lhc_value, b.is_context_switch))
        if status == 0:
            break
        if status != 2:
            raise RuntimeError(f"RAG chunker failed with ChromatinStatus={status}")

    print("=== [1/2] SPOKE 1: Visual Structural Chunker (`chromatin-smart-ingest`) ===")
    print(f"Stream Layout : [0..{seam_1}) Logs | [{seam_1}..{seam_2}) Binary | [{seam_2}..{len(stream)}) JSON")
    print(f"Total Stream  : {len(stream):,} B -> Split into {len(chunks)} chunks:\n")

    for idx, (offset, length, lhc, ctx_switch) in enumerate(chunks):
        end = offset + length
        slice_bytes = stream[offset:end]
        tag = "CUT: CONTEXT SWITCH" if ctx_switch else "END: MAX_CAP / EOF "
        print(
            f"  Chunk #{idx} [{offset:5d}..{end:5d}) | len={length:4d} B | "
            f"LHC={lhc:6.2f} | {tag}"
        )
        print(f"           Preview: {format_preview(slice_bytes)}")
    print()


# ---------------------------------------------------------------------------
# Demo 2: Spoke 2 — Kafka Entropy & Periodicity Router (`chromatin-kafka-demux`)
# ---------------------------------------------------------------------------


def demo_kafka_demux_router(lib_path: Path) -> None:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.chromatin_demux_process_batch
    fn.argtypes = [
        ctypes.POINTER(ChromatinDemuxConfig),
        ctypes.POINTER(ChromatinKafkaMessage),
        ctypes.c_size_t,
        ctypes.POINTER(ChromatinDemuxResult),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    fn.restype = ctypes.c_int

    payloads = [
        ("micro_packet (<1024B)", b'{"ping":1}' * 32),
        (
            "structured_json_logs",
            b'{"service":"auth","user_id":481516,"action":"login_ok"}\n' * 64,
        ),
        (
            "periodic_uuid_noise",
            b"KAFKA_HDR_V2_TOPIC_001__________" + (b"\xCA\xFE\xBA\xBE\xDE\xAD\xBE\xEF" * 512),
        ),
        (
            "encrypted_random_blob",
            bytes(((i * 131 + 17) & 0xFF) for i in range(4096)),
        ),
    ]

    batch_size = len(payloads)
    raw_buffers = []
    messages = (ChromatinKafkaMessage * batch_size)()
    results = (ChromatinDemuxResult * batch_size)()
    out_count = ctypes.c_size_t(0)

    for idx, (_, data) in enumerate(payloads):
        c_buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        raw_buffers.append(c_buf)
        messages[idx].msg_id = 1000 + idx
        messages[idx].data_ptr = c_buf
        messages[idx].data_len = len(data)

    config = ChromatinDemuxConfig(lhc_bypass_threshold=80.0, max_batch_messages=256)
    status = fn(
        ctypes.byref(config),
        messages,
        batch_size,
        results,
        batch_size,
        ctypes.byref(out_count),
    )
    if status != 0:
        raise RuntimeError(f"Kafka demux failed with ChromatinDemuxStatus={status}")

    print("=== [2/2] SPOKE 2: Kafka Entropy Router (`chromatin-kafka-demux`) ===")
    for idx in range(out_count.value):
        res = results[idx]
        label, raw = payloads[idx]
        route = "RawPass (SKIP ZSTD/LZ4)" if res.is_binary_bypass else "COMPRESS (Zstd/LZ4)    "
        print(
            f"  msg_id={res.msg_id} | {label:<22} ({len(raw):4d} B) | "
            f"LHC={res.lhc_value:6.2f} -> {route}"
        )


def main() -> int:
    ingest_lib = resolve_cdylib(
        "chromatin-smart-ingest", "chromatin_smart_ingest", "CHROMATIN_INGEST_LIB"
    )
    demux_lib = resolve_cdylib(
        "chromatin-kafka-demux", "chromatin_kafka_demux", "CHROMATIN_DEMUX_LIB"
    )
    demo_rag_structural_chunker(ingest_lib)
    demo_kafka_demux_router(demux_lib)
    return 0


if __name__ == "__main__":
    sys.exit(main())

