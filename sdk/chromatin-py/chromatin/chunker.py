from __future__ import annotations

import ctypes
import os
import secrets
from dataclasses import dataclass

from ._ffi import (
    STATUS_BUFFER_OVERFLOW,
    STATUS_SUCCESS,
    ChromatinChunkBoundary,
    ChromatinFFIStateMachine,
    ensure_c_buffer,
    raise_for_status,
    resolve_cdylib,
)


@dataclass(frozen=True, slots=True)
class ChunkBoundary:
    """Structural chunk boundary emitted by `ChromatinChunker`."""

    offset: int
    length: int
    lhc_value: float
    is_context_switch: bool

    @property
    def end(self) -> int:
        return self.offset + self.length


class ChromatinChunker:
    """
    Zero-allocation Python wrapper for Spoke 1 (`chromatin-smart-ingest`).

    Encapsulates the 40-byte `ChromatinFFIStateMachine` and automatically handles
    re-entrant `BufferOverflow` (code 2) draining loops without advancing `base_data_ptr`.
    """

    def __init__(
        self,
        delta_threshold: float = 25.0,
        min_chunk_size: int = 128,
        max_chunk_size: int = 16384,
        *,
        initial_capacity: int = 256,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if delta_threshold <= 0.0:
            raise ValueError("delta_threshold must be > 0.0")
        if min_chunk_size < 128:
            raise ValueError("min_chunk_size must be >= 128")
        if max_chunk_size < 1024 or min_chunk_size > max_chunk_size:
            raise ValueError("max_chunk_size must be >= 1024 and >= min_chunk_size")
        if initial_capacity < 1:
            raise ValueError("initial_capacity must be >= 1")

        self.delta_threshold = float(delta_threshold)
        self.min_chunk_size = int(min_chunk_size)
        self.max_chunk_size = int(max_chunk_size)

        resolved = resolve_cdylib(
            "chromatin-smart-ingest",
            "chromatin_smart_ingest",
            "CHROMATIN_INGEST_LIB",
            lib_path,
        )
        self._lib = ctypes.CDLL(str(resolved))
        self._fn = self._lib.chromatin_process_buffer_monolith
        self._fn.argtypes = [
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
        self._fn.restype = ctypes.c_int

        # Pre-allocated reusable output arena (capped at 256 per Rust stack buffer)
        self._capacity = min(int(initial_capacity), 256)
        self._out_splits = (ChromatinChunkBoundary * self._capacity)()
        self._out_count = ctypes.c_size_t(0)
        self._out_consumed = ctypes.c_size_t(0)

    def chunk(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: int | None = None,
    ) -> list[ChunkBoundary]:
        """
        Segments `data` (>= 1024 bytes) into structural chunks and returns their boundaries.
        Automatically drains re-entrant `BufferOverflow` iterations when more than
        `initial_capacity` chunks are produced.
        """
        c_buf, total_len = ensure_c_buffer(data)
        if total_len < 1024:
            raise ValueError(f"Input buffer must be at least 1024 bytes (got {total_len}).")

        sid = secrets.randbits(64) if session_id is None else int(session_id)
        state = ChromatinFFIStateMachine()
        boundaries: list[ChunkBoundary] = []

        while True:
            status = self._fn(
                self.delta_threshold,
                self.min_chunk_size,
                self.max_chunk_size,
                sid,
                c_buf,
                total_len,
                0,
                ctypes.byref(state),
                self._out_splits,
                self._capacity,
                ctypes.byref(self._out_count),
                ctypes.byref(self._out_consumed),
            )

            count = self._out_count.value
            for i in range(count):
                item = self._out_splits[i]
                boundaries.append(
                    ChunkBoundary(
                        offset=item.offset,
                        length=item.length,
                        lhc_value=float(item.lhc_value),
                        is_context_switch=bool(item.is_context_switch),
                    )
                )

            if status == STATUS_SUCCESS:
                break
            if status == STATUS_BUFFER_OVERFLOW:
                # Re-enter with the exact same `c_buf` and `state` per C-ABI contract
                continue
            raise_for_status(status, "chromatin_process_buffer_monolith")

        return boundaries

    def split_views(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: int | None = None,
    ) -> list[tuple[memoryview, ChunkBoundary]]:
        """
        Zero-copy helper returning `(memoryview_slice, ChunkBoundary)` pairs over `data`.
        """
        mv = memoryview(data)
        return [
            (mv[b.offset : b.end], b)
            for b in self.chunk(data, session_id=session_id)
        ]
