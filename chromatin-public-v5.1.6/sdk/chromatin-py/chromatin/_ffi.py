from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# C-ABI Status Codes (synchronized with Rust FFI enums)
# ---------------------------------------------------------------------------
STATUS_SUCCESS = 0
STATUS_INVALID_PARAMETERS = 1
STATUS_BUFFER_OVERFLOW = 2
STATUS_EXECUTION_PANIC = 99
STATUS_INVALID_STATE_MISMATCH = 100


class ChromatinError(Exception):
    """Base exception for Chromatin C-FFI errors."""


class ChromatinPanicError(ChromatinError):
    """Raised when the Rust safety dome traps an internal panic (code 99)."""


class ChromatinStateMismatchError(ChromatinError):
    """Raised when a state machine is reused with a foreign session_id (code 100)."""


def raise_for_status(status: int, context: str) -> None:
    if status == STATUS_SUCCESS:
        return
    if status == STATUS_INVALID_PARAMETERS:
        raise ValueError(
            f"{context}: InvalidParameters (code 1). Check buffer length (>= 1024 B), "
            "chunk size bounds (min >= 128, max >= 1024, min <= max), and finite positive thresholds."
        )
    if status == STATUS_EXECUTION_PANIC:
        raise ChromatinPanicError(
            f"{context}: ExecutionPanic (code 99). Fault trapped cleanly at C-ABI boundary."
        )
    if status == STATUS_INVALID_STATE_MISMATCH:
        raise ChromatinStateMismatchError(
            f"{context}: InvalidStateMismatch (code 100). State machine session_id mismatch."
        )
    raise ChromatinError(f"{context}: Unexpected C-FFI status code {status}.")


# ---------------------------------------------------------------------------
# C-ABI Struct Definitions (64-bit host: x86_64 / aarch64, align(8))
# ---------------------------------------------------------------------------
class ChromatinChunkBoundary(ctypes.Structure):
    """24-byte C-ABI output descriptor for a detected structural chunk."""

    _fields_ = [
        ("offset", ctypes.c_size_t),
        ("length", ctypes.c_size_t),
        ("lhc_value", ctypes.c_float),
        ("is_context_switch", ctypes.c_uint8),
    ]


class ChromatinFFIStateMachine(ctypes.Structure):
    """Exact 40-byte C-ABI state contract for `chromatin-smart-ingest`."""

    _pack_ = 8
    _fields_ = [
        ("session_id", ctypes.c_uint64),
        ("hardware_carriage", ctypes.c_size_t),
        ("logical_boundary", ctypes.c_size_t),
        ("current_stride_start", ctypes.c_size_t),
        ("anchor_lhc", ctypes.c_float),
        ("flags", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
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
        ("data_ptr", ctypes.c_void_p),
        ("data_len", ctypes.c_size_t),
    ]


class ChromatinDemuxResult(ctypes.Structure):
    """16-byte C-ABI routing decision for a single message."""

    _fields_ = [
        ("msg_id", ctypes.c_uint64),
        ("lhc_value", ctypes.c_float),
        ("is_binary_bypass", ctypes.c_uint8),
    ]


# Compile-time ABI guards
assert ctypes.sizeof(ChromatinFFIStateMachine) == 40
assert ctypes.alignment(ChromatinFFIStateMachine) == 8
assert ctypes.sizeof(ChromatinChunkBoundary) == 24
assert ctypes.alignment(ChromatinChunkBoundary) == 8
assert ctypes.sizeof(ChromatinDemuxConfig) == 16
assert ctypes.alignment(ChromatinDemuxConfig) == 8
assert ctypes.sizeof(ChromatinKafkaMessage) == 24
assert ctypes.alignment(ChromatinKafkaMessage) == 8
assert ctypes.sizeof(ChromatinDemuxResult) == 16
assert ctypes.alignment(ChromatinDemuxResult) == 8


# ---------------------------------------------------------------------------
# Shared Library Resolver (.so / .dylib / .dll)
# ---------------------------------------------------------------------------
def _shared_lib_filename(lib_stem: str) -> str:
    if sys.platform == "darwin":
        return f"lib{lib_stem}.dylib"
    if os.name == "nt":
        return f"{lib_stem}.dll"
    return f"lib{lib_stem}.so"


def resolve_cdylib(
    crate_dir: str,
    lib_stem: str,
    env_var: str,
    explicit_path: str | os.PathLike[str] | None = None,
) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit shared library not found: {p}")

    env_override = os.getenv(env_var)
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Shared library from {env_var} not found: {p}")

    filename = _shared_lib_filename(lib_stem)
    # Walk up from sdk/chromatin-py/chromatin/_ffi.py -> repo root
    repo_root = Path(__file__).resolve().parents[3]
    cwd = Path.cwd()

    candidates = [
        repo_root / crate_dir / "target" / "release" / filename,
        repo_root / "crates" / crate_dir / "target" / "release" / filename,
        cwd / crate_dir / "target" / "release" / filename,
        cwd / "crates" / crate_dir / "target" / "release" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate {filename}. Build the native crates first with `make build` "
        f"or set {env_var}.\nSearched paths:\n  - {searched}"
    )


def ensure_c_buffer(data: bytes | bytearray | memoryview) -> tuple[ctypes.Array[ctypes.c_uint8], int]:
    """Obtains a zero-copy ctypes view over writable buffers or a single-copy buffer for immutable bytes."""
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    n = len(mv)
    if n == 0:
        return (ctypes.c_uint8 * 0)(), 0
    if not mv.readonly and mv.c_contiguous:
        return (ctypes.c_uint8 * n).from_buffer(mv), n
    return (ctypes.c_uint8 * n).from_buffer_copy(mv), n
