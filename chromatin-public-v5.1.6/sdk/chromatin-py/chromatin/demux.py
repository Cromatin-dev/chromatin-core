from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Sequence

from ._ffi import (
    ChromatinDemuxConfig,
    ChromatinDemuxResult,
    ChromatinKafkaMessage,
    ensure_c_buffer,
    raise_for_status,
    resolve_cdylib,
)


@dataclass(frozen=True, slots=True)
class BypassDecision:
    """Per-message routing decision returned by `ChromatinDemux`."""

    msg_id: int
    lhc_value: float
    is_binary_bypass: bool


class ChromatinDemux:
    """
    Ring-buffer Python wrapper for Spoke 2 (`chromatin-kafka-demux`).

    Pre-allocates C-ABI `ChromatinKafkaMessage` and `ChromatinDemuxResult` descriptor
    arrays once at initialization and reuses them across batches to minimize Python
    allocation and GIL overhead.
    """

    def __init__(
        self,
        lhc_bypass_threshold: float = 80.0,
        max_batch_messages: int = 1024,
        *,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if lhc_bypass_threshold <= 0.0:
            raise ValueError("lhc_bypass_threshold must be > 0.0")
        if max_batch_messages < 1:
            raise ValueError("max_batch_messages must be >= 1")

        self.lhc_bypass_threshold = float(lhc_bypass_threshold)
        self.max_batch_messages = int(max_batch_messages)

        resolved = resolve_cdylib(
            "chromatin-kafka-demux",
            "chromatin_kafka_demux",
            "CHROMATIN_DEMUX_LIB",
            lib_path,
        )
        self._lib = ctypes.CDLL(str(resolved))
        self._fn = self._lib.chromatin_demux_process_batch
        self._fn.argtypes = [
            ctypes.POINTER(ChromatinDemuxConfig),
            ctypes.POINTER(ChromatinKafkaMessage),
            ctypes.c_size_t,
            ctypes.POINTER(ChromatinDemuxResult),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._fn.restype = ctypes.c_int

        # Pre-allocated Zero-Allocation Ring Buffer descriptors
        self._config = ChromatinDemuxConfig(
            lhc_bypass_threshold=self.lhc_bypass_threshold,
            max_batch_messages=self.max_batch_messages,
        )
        self._ring_capacity = self.max_batch_messages
        self._messages_ring = (ChromatinKafkaMessage * self._ring_capacity)()
        self._results_ring = (ChromatinDemuxResult * self._ring_capacity)()
        self._out_count = ctypes.c_size_t(0)

    def _ensure_ring_capacity(self, required: int) -> None:
        if required <= self._ring_capacity:
            return
        self._ring_capacity = required
        self._messages_ring = (ChromatinKafkaMessage * required)()
        self._results_ring = (ChromatinDemuxResult * required)()
        self._config.max_batch_messages = required

    def route_batch(
        self,
        payloads: Sequence[bytes | bytearray | memoryview],
        *,
        msg_ids: Sequence[int] | None = None,
    ) -> list[BypassDecision]:
        """
        Evaluates a batch of raw payloads and returns routing decisions (`RawPass` vs `Compress`).
        Automatically chunks calls exceeding `max_batch_messages` across the pre-allocated ring.
        """
        total = len(payloads)
        if total == 0:
            return []
        if msg_ids is not None and len(msg_ids) != total:
            raise ValueError("msg_ids length must match payloads length.")

        decisions: list[BypassDecision] = []
        step = self._ring_capacity

        for base in range(0, total, step):
            batch = payloads[base : base + step]
            batch_len = len(batch)
            # Keep ctypes buffers alive across the FFI call boundary
            pinned_buffers: list[ctypes.Array[ctypes.c_uint8]] = []

            for idx, item in enumerate(batch):
                c_buf, item_len = ensure_c_buffer(item)
                if item_len == 0:
                    raise ValueError(f"Payload at index {base + idx} must not be empty.")
                pinned_buffers.append(c_buf)
                slot = self._messages_ring[idx]
                slot.msg_id = int(msg_ids[base + idx]) if msg_ids is not None else (base + idx)
                slot.data_ptr = ctypes.cast(c_buf, ctypes.c_void_p)
                slot.data_len = item_len

            status = self._fn(
                ctypes.byref(self._config),
                self._messages_ring,
                batch_len,
                self._results_ring,
                self._ring_capacity,
                ctypes.byref(self._out_count),
            )
            raise_for_status(status, "chromatin_demux_process_batch")

            count = self._out_count.value
            for idx in range(count):
                res = self._results_ring[idx]
                decisions.append(
                    BypassDecision(
                        msg_id=int(res.msg_id),
                        lhc_value=float(res.lhc_value),
                        is_binary_bypass=bool(res.is_binary_bypass),
                    )
                )

        return decisions

    def route_raw_pointers(
        self,
        descriptors: Sequence[tuple[int, int, int]],
    ) -> list[BypassDecision]:
        """
        Ultra-low-overhead fast path accepting `(msg_id, raw_ptr_address, data_len)` tuples
        directly without marshaling Python byte objects.
        """
        total = len(descriptors)
        if total == 0:
            return []

        self._ensure_ring_capacity(total)
        for idx, (mid, ptr_addr, length) in enumerate(descriptors):
            if ptr_addr == 0 or length == 0:
                raise ValueError(f"Invalid null/empty pointer descriptor at index {idx}.")
            slot = self._messages_ring[idx]
            slot.msg_id = int(mid)
            slot.data_ptr = ctypes.c_void_p(ptr_addr)
            slot.data_len = int(length)

        status = self._fn(
            ctypes.byref(self._config),
            self._messages_ring,
            total,
            self._results_ring,
            self._ring_capacity,
            ctypes.byref(self._out_count),
        )
        raise_for_status(status, "chromatin_demux_process_batch")

        return [
            BypassDecision(
                msg_id=int(self._results_ring[i].msg_id),
                lhc_value=float(self._results_ring[i].lhc_value),
                is_binary_bypass=bool(self._results_ring[i].is_binary_bypass),
            )
            for i in range(self._out_count.value)
        ]
