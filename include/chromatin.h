/*
 * Chromatin Core v5.1.6-VECTOR_FSM — C-ABI Contract Header
 *
 * SPDX-License-Identifier: BSL-1.1
 * Copyright (c) 2026 Cromatin-dev
 *
 * Target Architecture: 64-bit little-endian (x86_64, aarch64)
 * Struct Alignment   : 8 bytes (LP64 / LLP64 compatible)
 */

#ifndef CHROMATIN_H
#define CHROMATIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. COMMON STATUS CODES
 * ========================================================================= */

/**
 * Return status codes for `chromatin_process_buffer_monolith` (Spoke 1).
 */
typedef enum ChromatinStatus {
    CHROMATIN_STATUS_SUCCESS                = 0,
    CHROMATIN_STATUS_INVALID_PARAMETERS     = 1,
    CHROMATIN_STATUS_BUFFER_OVERFLOW        = 2,
    CHROMATIN_STATUS_EXECUTION_PANIC        = 99,
    CHROMATIN_STATUS_INVALID_STATE_MISMATCH = 100
} ChromatinStatus;

/**
 * Return status codes for `chromatin_demux_process_batch` (Spoke 2).
 */
typedef enum ChromatinDemuxStatus {
    CHROMATIN_DEMUX_STATUS_SUCCESS            = 0,
    CHROMATIN_DEMUX_STATUS_INVALID_PARAMETERS = 1,
    CHROMATIN_DEMUX_STATUS_BUFFER_OVERFLOW    = 2,
    CHROMATIN_DEMUX_STATUS_EXECUTION_PANIC    = 99
} ChromatinDemuxStatus;

/* =========================================================================
 * 2. SPOKE 1: STRUCTURAL STREAM PRE-CHUNKER (`chromatin-smart-ingest`)
 * ========================================================================= */

/**
 * Bitmask flags for `ChromatinFFIStateMachine.flags` (byte offset 36).
 */
#define CHROMATIN_FLAG_STATE_VALID    ((uint8_t)0x01u)
#define CHROMATIN_FLAG_ANCHOR_DEFINED ((uint8_t)0x02u)
#define CHROMATIN_FLAG_EOF_FINALIZED  ((uint8_t)0x04u)
#define CHROMATIN_FLAG_FSM_SIGMA      ((uint8_t)0x08u)

/**
 * Output chunk boundary descriptor (24 bytes, 8-byte aligned).
 */
typedef struct ChromatinChunkBoundary {
    size_t  offset;            /* Byte offset relative to `base_data_ptr` */
    size_t  length;            /* Chunk length in bytes */
    float   lhc_value;         /* Local Heterogeneity Coefficient [0.0..255.0] */
    uint8_t is_context_switch; /* 1 = structural density rupture, 0 = max_chunk_size / EOF */
    uint8_t _pad[3];           /* Explicit trailing ABI alignment padding */
} ChromatinChunkBoundary;

/**
 * Persistent 40-byte C-ABI state vector for `chromatin_process_buffer_monolith`.
 *
 * Cold Start: Zero-initialize all 40 bytes (`memset(&state, 0, sizeof(state))`)
 * before the first call; `incoming_session_id` will be latched automatically.
 */
typedef struct ChromatinFFIStateMachine {
    uint64_t session_id;           /* Offset  0 (8B): Bound stream session ID */
    size_t   hardware_carriage;    /* Offset  8 (8B): Intra-stride cursor [0..1024) */
    size_t   logical_boundary;     /* Offset 16 (8B): Start offset of current in-flight chunk */
    size_t   current_stride_start; /* Offset 24 (8B): Start offset of active 1024B macro-stride */
    float    anchor_lhc;           /* Offset 32 (4B): Baseline LHC anchor for active chunk */
    uint8_t  flags;                /* Offset 36 (1B): Bitmask of CHROMATIN_FLAG_* */
    uint8_t  _pad[3];              /* Offset 37 (3B): Explicit alignment padding */
} ChromatinFFIStateMachine;

/**
 * Processes an input byte buffer through the two-phase Vector FSM.
 *
 * CRITICAL BUFFER_OVERFLOW & RE-ENTRANCY CONTRACT:
 * If this function returns `CHROMATIN_STATUS_BUFFER_OVERFLOW` (2):
 *   1. Drain valid boundaries from `out_splits_ptr[0..*out_splits_count]`.
 *   2. Re-invoke with the EXACT SAME `base_data_ptr`, `total_data_len`,
 *      `incoming_session_id`, and `state_ptr` (do NOT advance `base_data_ptr`
 *      and do NOT mutate the buffer until `CHROMATIN_STATUS_SUCCESS` is returned).
 *   3. Supply a fresh/cleared `out_splits_ptr` buffer for the remaining cuts.
 *
 * Alignment: `state_ptr`, `out_splits_ptr`, `out_splits_count`, and
 * `out_consumed_bytes` MUST be 8-byte aligned. `base_data_ptr` accepts
 * arbitrary byte alignment (`total_data_len >= 1024`).
 */
int32_t chromatin_process_buffer_monolith(
    float                     config_delta_threshold,
    size_t                    config_min_chunk_size,
    size_t                    config_max_chunk_size,
    uint64_t                  incoming_session_id,
    const uint8_t            *base_data_ptr,
    size_t                    total_data_len,
    size_t                    start_analysis_offset,
    ChromatinFFIStateMachine *state_ptr,
    ChromatinChunkBoundary   *out_splits_ptr,
    size_t                    out_splits_capacity,
    size_t                   *out_splits_count,
    size_t                   *out_consumed_bytes
);

/* =========================================================================
 * 3. SPOKE 2: KAFKA BATCH ENTROPY ROUTER (`chromatin-kafka-demux`)
 * ========================================================================= */

/**
 * Demultiplexer configuration thresholds (16 bytes, 8-byte aligned).
 */
typedef struct ChromatinDemuxConfig {
    float  lhc_bypass_threshold; /* Default: 80.0f (routes LHC >= threshold to RawPass) */
    size_t max_batch_messages;   /* Upper guard on messages per call (0 = unlimited) */
} ChromatinDemuxConfig;

/**
 * Zero-copy input message descriptor (24 bytes, 8-byte aligned).
 */
typedef struct ChromatinKafkaMessage {
    uint64_t       msg_id;   /* Caller-assigned message identifier */
    const uint8_t *data_ptr; /* Pointer to message payload (arbitrary alignment) */
    size_t         data_len; /* Payload length in bytes (<1024B = zero-cycle bypass) */
} ChromatinKafkaMessage;

/**
 * Per-message routing decision (16 bytes, 8-byte aligned).
 */
typedef struct ChromatinDemuxResult {
    uint64_t msg_id;           /* Echoed message identifier */
    float    lhc_value;        /* Computed LHC [0.0..255.0]; 255.0 = periodic sentinel */
    uint8_t  is_binary_bypass; /* 1 = RawPass (skip compression), 0 = Compress */
    uint8_t  _pad[3];          /* Explicit trailing ABI alignment padding */
} ChromatinDemuxResult;

/**
 * Evaluates a batch of messages through the 5-circuit SIMD periodic
 * autocorrelator and LHC entropy scorer.
 *
 * Host Best Practice: Pre-allocate `messages_ptr` and `out_results_ptr` arrays
 * in a ring pool to avoid per-batch FFI marshaling overhead.
 */
int32_t chromatin_demux_process_batch(
    const ChromatinDemuxConfig  *config_ptr,
    const ChromatinKafkaMessage *messages_ptr,
    size_t                       messages_count,
    ChromatinDemuxResult        *out_results_ptr,
    size_t                       out_results_capacity,
    size_t                      *out_results_count
);

/* =========================================================================
 * 4. COMPILE-TIME 64-BIT C-ABI LAYOUT GUARDS
 * ========================================================================= */

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(void *) == 8, "Chromatin C-ABI requires a 64-bit target");
_Static_assert(sizeof(ChromatinFFIStateMachine) == 40, "ChromatinFFIStateMachine must be 40 bytes");
_Static_assert(sizeof(ChromatinChunkBoundary) == 24, "ChromatinChunkBoundary must be 24 bytes");
_Static_assert(sizeof(ChromatinDemuxConfig) == 16, "ChromatinDemuxConfig must be 16 bytes");
_Static_assert(sizeof(ChromatinKafkaMessage) == 24, "ChromatinKafkaMessage must be 24 bytes");
_Static_assert(sizeof(ChromatinDemuxResult) == 16, "ChromatinDemuxResult must be 16 bytes");
#elif defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(void *) == 8, "Chromatin C-ABI requires a 64-bit target");
static_assert(sizeof(ChromatinFFIStateMachine) == 40, "ChromatinFFIStateMachine must be 40 bytes");
static_assert(sizeof(ChromatinChunkBoundary) == 24, "ChromatinChunkBoundary must be 24 bytes");
static_assert(sizeof(ChromatinDemuxConfig) == 16, "ChromatinDemuxConfig must be 16 bytes");
static_assert(sizeof(ChromatinKafkaMessage) == 24, "ChromatinKafkaMessage must be 24 bytes");
static_assert(sizeof(ChromatinDemuxResult) == 16, "ChromatinDemuxResult must be 16 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* CHROMATIN_H */
