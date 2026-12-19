from __future__ import annotations

import sys
from pathlib import Path

import pytest

SDK_DIR = Path(__file__).resolve().parent.parent / "sdk" / "chromatin-py"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from chromatin import ChromatinChunker, ChromatinDemux  # noqa: E402


def test_sdk_chunker_reentrant_overflow_and_views():
    # Build stream with > 4 chunks while setting initial_capacity=1 to force BufferOverflow loops
    part_a = b"2026-12-11T10:00:00Z INFO [ingest] request ok\n" * 64
    part_b = bytes(((i * 131 + 17) & 0xFF) for i in range(3072))
    stream = (part_a + part_b) * 3

    chunker = ChromatinChunker(delta_threshold=25.0, max_chunk_size=4096, initial_capacity=1)
    views = chunker.split_views(stream)

    assert len(views) >= 4
    reconstructed = b"".join(bytes(mv) for mv, _ in views)
    assert reconstructed == stream
    assert any(b.is_context_switch for _, b in views)


def test_sdk_demux_batch_and_auto_chunking():
    # max_batch_messages=2 with 4 payloads verifies automatic ring chunking
    demux = ChromatinDemux(lhc_bypass_threshold=80.0, max_batch_messages=2)

    micro = b"ping" * 64
    logs = b'{"service":"api","status":200,"latency_ms":1.4}\n' * 64
    periodic = b"KAFKA_HDR_V2_TOPIC_001__________" + (b"\xCA\xFE\xBA\xBE\xDE\xAD\xBE\xEF" * 256)
    entropy = bytes(((i * 197 + 31) & 0xFF) for i in range(2048))

    decisions = demux.route_batch(
        [micro, logs, periodic, entropy],
        msg_ids=[10, 20, 30, 40],
    )

    assert [d.msg_id for d in decisions] == [10, 20, 30, 40]
    assert decisions[0].is_binary_bypass is False
    assert decisions[0].lhc_value == 0.0
    assert decisions[1].is_binary_bypass is False
    assert decisions[2].is_binary_bypass is True
    assert decisions[2].lhc_value == pytest.approx(255.0)
    assert decisions[3].is_binary_bypass is True
    assert decisions[3].lhc_value >= 80.0
