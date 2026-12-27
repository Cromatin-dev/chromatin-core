# 🧬 Chromatin Core

**Stateless Silicon-Level Entropy Router & High-Throughput In-Memory Stream Separator**

[![License: BSL 1.1](https://img.shields.io/badge/License-BSL_1.1-blue.svg)](LICENSE.md)
[![Language: Rust 2021](https://img.shields.io/badge/Language-Rust_2021-orange.svg)](https://rust-lang.org)
[![SIMD: AVX2 & NEON](https://img.shields.io/badge/SIMD-AVX2_%26_NEON-blueviolet.svg)](#hardware-acceleration--simd-parity)
[![CI](https://github.com/Cromatin-dev/chromatin-core/actions/workflows/ci.yml/badge.svg)](https://github.com/Cromatin-dev/chromatin-core/actions/workflows/ci.yml)

> **License Note:** Free for internal production use and research; a commercial license is only required to embed the engine into commercial database/streaming products or offer it as a hosted SaaS/PaaS service (converts to **Apache 2.0** on **Dec 1, 2030**). See [LICENSE.md](LICENSE.md).

**Chromatin Core** is a high-speed, zero-allocation **Entropy Router** and in-memory stream separator written in Rust. Combining hardware vector instructions (SIMD) with a bionic principle inspired by nature, it analyzes raw byte gradients directly inside the CPU cache—without tokenization or regular expressions. On a single core via Python C-FFI, it delivers a sustained baseline of **6.54 GB/s** for structural RAG pre-chunking and **9.27 GB/s** for full-scan Kafka stream routing (scaling on 12 cores up to **49.58 GB/s** for RAG and reaching **121.67–165.54 GB/s** peak throughput for Kafka on periodic binary noise).

Engineered as a FinOps primitive, Chromatin Core helps eliminate wasted CPU cycles at the pipeline boundary through byte-level entropy classification. In Kafka pipelines, it allows routing uncompressible encrypted payloads and repetitive digital noise into a direct bypass (`RawPass`) so brokers do not burn CPU cores on futile compression; in RAG pipelines, it helps strip binary clutter upfront and segment streams without breaking the structural integrity of text, logs, code, and JSON.


> *Hardware Note:* All throughput figures above were measured on dedicated cores of an **Intel Xeon E5-2696 v3** (`x86-64-v3`, Haswell-EP, AVX2, DDR4-2133).
---
## 📑 Table of Contents
* [How It Works in Memory](#-how-it-works-in-memory)
* [Why Chromatin Core?](#why-chromatin-core-engineering--finops-impact)
* [Hub & Spoke Architecture](#%EF%B8%8F-hub--spoke-architecture)
* [Verified Performance Benchmarks](#-verified-performance-benchmarks)
* [Quick Start](#-quick-start)
* [Usage (3-Line Python SDK Integration)](#-usage-3-line-python-sdk-integration)
* [C-ABI Contract Reference](#-c-abi-contract-reference)
* [Hardware Acceleration & SIMD Parity](#-hardware-acceleration--simd-parity)
* [Memory Safety & Zero-OOB Guarantees](#%EF%B8%8F-memory-safety--zero-oob-guarantees)
* [Repository Layout](#-repository-layout)
* [Roadmap](#%EF%B8%8F-roadmap)
* [License](#%EF%B8%8F-license)
---
## 🔍 How It Works in Memory

### 1. RAG Pipeline (`chromatin-smart-ingest`): Two-Phase Vector FSM
The engine cruises across uniform data in fast `1024B` macro-strides (**Polymerase**). The moment local byte-gradient density (`LHC`) shifts sharply inside a stride, it switches to fine-grained `64B` micro-steps (**SigmaFactor**) to pinpoint the exact structural boundary:

```text
Input Stream : [ Plain Text / Logs (LHC ~20)  ] [ Binary Dump (LHC ~85) ] [ JSON Payload (LHC ~29) ]
FSM Phase    : |-- Polymerase (1024B stride) ->|Sigma(64B)|-- Polymer ->|Sigma(64B)|-- ... ----->
Output Cuts  : [     Chunk #0: Text / Logs    ] ✂️ [  Chunk #1 Binary  ] ✂️ [ Chunk #2: JSON ]
                                                Cut                      Cut
                                      (is_context_switch = 1)   (is_context_switch = 1)
```

### 2. Kafka Pipeline (`chromatin-kafka-demux`): Two-Stage Ingress Filter (Periodicity Guard + LHC Core)
On its own, the byte-gradient `LHC` metric catches high-entropy chaos (encryption, archives) but is blind to low-gradient repetitive patterns (zero-fills, alignment paddings, duplicated `UUID`s). To close this blind spot, the Kafka Spoke puts a fast 3-point autocorrelator guard (`192B` sampled past the `+32B` header) in front of the `LHC` engine—diverting periodic noise straight to `RawPass` before running full SIMD gradient scoring on the remaining messages:

```text
Kafka Batch   :  [ msg #1: JSON Logs (LHC ~28) ]  [ msg #2: UUID / Zero-Pad (16B) ]  [ msg #3: Encrypted/ZIP (LHC ~85) ]
Stage 1 (Guard):  pass to Stage 2                 ├──► RawPass (periodic guard)       pass to Stage 2
Stage 2 (LHC)  : ├──► Zstd / LZ4 Compress         │                                  ├──► RawPass (LHC >= threshold)
```
---
### Why Chromatin Core? (Engineering & FinOps Impact)
* **Up to 31.9% End-to-End Compression CPU Savings:** Flags uncompressible encrypted/compressed blobs and repetitive binary frames (`2B–16B` periodic patterns, UUIDs, zero-paddings) for a zero-allocation `RawPass` (`memcpy`) bypass—or optional lightweight `RLE`/`LZ4` routing—before `Zstd` matchfinders burn CPU cycles, while isolating binary clutter upfront to reduce downstream RAG tokenization overhead.
* **Zero-Retention & Payload-Agnostic Design:** Unlike NLP splitters or regex parsers, Chromatin Core is silicon-blind to natural language semantics. Operating exclusively on hardware byte-gradient deltas inside CPU registers (`0` heap allocations), it never retains, logs, or parses payload contents—eliminating PII leakage surface at the routing layer.
* **User-Space Portability (No Special Hardware Required):** Delivers near-memory-bus line rates on standard `x86_64` (AVX2) and `ARM64` (NEON / AWS Graviton) CPUs without kernel drivers or proprietary accelerator cards (such as Intel QAT), while staying `#![no_std]`-ready for SmartNIC / **NVIDIA BlueField-3 DPU** offload.


---

## 🏗️ Hub & Spoke Architecture

### From Problem to Topology: Why One Core Hub and Two Independent Spokes?
Both RAG ingestion pipelines and Kafka brokers face the same fundamental bottleneck: separating structured text and logs from high-entropy or non-textual payloads before downstream processing burns CPU cycles and electrical watts turning raw compute into wasted heat:


* **In Kafka Ingress:** Filtering out uncompressible high-entropy streams (encryption, compressed archives) and repetitive binary noise *before* running `Zstd`/`LZ4` prevents burning CPU cycles on payloads that will not compress.
* **In RAG Pipelines:** Detecting sharp transitions between plain prose, embedded JSON dumps, Base64 images, and binary blobs *before* tokenization prevents polluting vector embeddings and wasting LLM context windows.

Computing true Shannon entropy ($H = -\sum_{i} p_i \log_2 p_i$) could solve this, yet it requires building frequency histograms and evaluating logarithms—capping single-core throughput at ~0.3–0.8 GB/s. To run at memory-bus speed, **Chromatin Core** borrows a bionic principle from molecular biology—specifically how cellular machinery distinguishes loosely packed, readable **euchromatin** from densely packed, silent **heterochromatin** by scanning local structural gradients rather than decoding every base pair.

Replacing Shannon entropy with a **hardware-vectorized pseudo-entropy metric (`LHC`)**—measuring local byte-to-byte gradient roughness via SIMD Sum of Absolute Differences (`vpsadbw` / `vabdq_u8`)—allows the engine to detect transitions between sparse text and dense binary payloads in a single clock cycle. Because both workloads rely on this exact same physical signal, they share a single `#![no_std]` math **Hub** (`chromatin-lhc`).

Beyond that shared core metric, however, the two workloads diverge sharply:
1. **Continuous Stream State vs. Whole-Message Evaluation:** The RAG chunker (`Spoke 1`) operates over continuous byte streams where sharp transitions in byte density and local entropy can span arbitrary buffer slices—when an entropy boundary is triggered, the engine yields the cut offset and exits the call while preserving a compact 40-byte state machine for the next slice. In contrast, Kafka ingress routing (`Spoke 2`) evaluates each message as a complete, self-contained unit without partial exits or cross-call state, eliminating state-tracking and synchronization overhead.
2. **Bare-Metal Vectorization vs. FFI Crash Safety:** The core math engine (`Hub`) compiles with `panic = "abort"` to strip unwinding tables and maximize register allocation, while the C-FFI boundaries (`Spokes`) compile as isolated root manifests with `panic = "unwind"` so `std::panic::catch_unwind` can trap faults without crashing host runtimes (Python/Go/C++).
3. **Distinct Workloads & Zero Dead Code:** The two Spokes solve fundamentally different problems: `Spoke 1` detects structural boundaries inside text streams, while `Spoke 2` filters binary and periodic noise out of broker batches. Because Kafka pipelines do not need RAG chunking logic—and vice versa—compiling each Spoke independently with targeted feature flags (`feature = "rag"` vs. `feature = "kafka"`) tailors the underlying math core to each workload and produces a minimal, single-purpose binary with zero dead code.


To satisfy these diverging constraints with zero runtime overhead, Chromatin Core isolates each Spoke as an independent root manifest while relying on ThinLTO to inline the shared SIMD core directly across crate boundaries:


```mermaid
graph LR
    Host["Host Runtime (Python / Go / C++)"]
    
    subgraph Spoke1 ["SPOKE 1: chromatin-smart-ingest (cdylib, panic=unwind)"]
        FFI1["40B C-ABI State Machine<br/>(Hydration / Flush + catch_unwind)"]
        FSM["Two-Phase Vector FSM<br/>Polymerase (1024B) / SigmaFactor (64B)"]
        LUT["4 KB L1-Aligned Reciprocal LUT<br/>(Acquire/Release Atomic Guard)"]
    end

    subgraph Spoke2 ["SPOKE 2: chromatin-kafka-demux (cdylib, panic=unwind)"]
        AC["5-Circuit Branchless Autocorrelator<br/>(2B, 3B, 4B, 8B, 16B UUID)"]
        FFI2["Batch Router C-ABI<br/>(Micro-packet <1024B Zero-Cycle Bypass)"]
    end

    subgraph Hub ["HUB: chromatin-lhc (#![no_std], panic=abort)"]
        SIMD["Zero-OOB SIMD Engine<br/>x86_64 AVX2 + ARM64 NEON"]
        
    end

    Host <-->|"Zero-Copy Slice + 40B State"| FFI1
    Host <-->|"Batch Descriptor Array"| AC
    FFI1 --> FSM
    AC --> FFI2
    FSM -->|"ThinLTO Inlined (feature: rag)"| SIMD
    FFI2 -->|"ThinLTO Inlined (feature: kafka)"| SIMD
    FSM <--> LUT
```

* **Hub (`chromatin-lhc`):** A `#![no_std]`-compatible static math core (`0` external dependencies, `0` heap allocations) computing the Local Heterogeneity Coefficient (LHC) via Sum of Absolute Differences (SAD).
* **Spoke 1 (`chromatin-smart-ingest`):** A stateful C-FFI structural chunker governed by a strict **40-byte C-ABI** state contract (`ChromatinFFIStateMachine`) and driven by a nature-inspired two-phase **Vector FSM**. Like biological transcription machinery scanning DNA, the engine first cruises rapidly in large `1024B` macro-strides (**Polymerase phase**) to conserve compute cycles on uniform data; the moment an entropy inflection is detected inside a stride, it shifts into fine-grained `64B` micro-steps (**SigmaFactor phase**) to pinpoint the exact structural cut boundary without breaking structural integrity.
* **Spoke 2 (`chromatin-kafka-demux`):** A stateless batch demultiplexer with a two-stage ingress filter: first, a 3-point payload sampler (`+32B` header skip) paired with a 5-circuit branchless autocorrelator isolates repetitive periodic noise in 192 bytes; second, non-periodic messages undergo a full-payload SIMD pseudo-entropy (`LHC`) scan to separate high-entropy encrypted/compressed blobs (`RawPass`) from compressible text and logs.


### Why Detect Periodic Binary Noise?
Standard byte-gradient metrics (`LHC`) catch high-entropy chaos (encryption, compressed archives) but are blind to low-gradient repetitive structures such as zero-filled buffers, alignment paddings, duplicated `UUID`/`u64` arrays, and stuck sensor frames. Left unfiltered, repetitive binary streams trigger severe hash-table collision storms in dictionary compressors (`Zstd`/`LZ4`) and pollute vector indexes; the 5-circuit autocorrelator isolates these patterns in 192 sampled bytes before compression or embedding occurs.

---
## 📊 Verified Performance Benchmarks

Measured on 12 dedicated cores of an **Intel Xeon E5-2696 v3** (`x86-64-v3`, AVX2/FMA/BMI2) across mixed C-FFI industrial workloads (14 real-world corpora including OpenStack `nova.log`, `cinder.log`, Silesia Corpus, XML, OSDB, and NCBI SRA streams) and native `Criterion` benchmarks:

| Workload / Pipeline | Engine / Mode (Cores · Runtime · Dataset & Mix) | Throughput | Key Quality & FinOps Metrics |
| :--- | :--- | :--- | :--- |
| **Core Math Engine** (`chromatin-lhc`) | **1T** · Native AVX2 (`Criterion`) · Synthetic & real dumps | **14.25 GB/s** | `0` heap allocations, `Zero-Div` L1-aligned LUT |
| **Core Math Engine** (`chromatin-lhc`) | **12T** · Native `rayon` + AVX2 · `732.71 MiB` (`SRR1810902` dump) / `64 MiB` (L3 micro-batch) | **59.74 GB/s** (55.64 GiB/s) | Out-of-cache DDR4 bus limit (`732.71 MiB`); reaches **76.89 GB/s** (71.61 GiB/s) in L3 cache (`64 MiB`) |
| **RAG Structural Chunker** (`smart-ingest`) | **12T** · Python C-FFI · `OpenStack nova.log` (100% structured logs) | **49.58 GB/s** (46.18 GiB/s) | **0.00% False Positives** on structured text and logs |
| **RAG Structural Chunker** (`smart-ingest`) | **12T** · Python C-FFI · `512.00 MiB` 14-corpus mix (59.5% text/logs, 40.5% binary) | **33.65 GB/s** | **97,677** structural cuts; re-entrant `BufferOverflow` safe |
| **RAG Structural Chunker** (`smart-ingest`) | **1T** · Python C-FFI · `366.08 MiB` real corpora (53.2% text/logs, 46.8% binary) | **6.54 GB/s** (6.09 GiB/s) | Single-core stateful FSM baseline (**52,084** structural cuts) |
| **Kafka Demultiplexer** (`kafka-demux`) | **12T** · C-FFI Ring Buffer · `256.00 MiB` (100% periodic binary frames, 36,699 msgs) | **165.54 GB/s** (154.17 GiB/s) | **100.00% Precision**, **98.58% Recall**, **99.29% Accuracy** |
| **Kafka Demultiplexer** (`kafka-demux`) | **12T** · C-FFI Ring Buffer · `512.00 MiB` 14-corpus mix (40.5% periodic/binary noise, 59.5% text/logs; 65,707 msgs) | **121.67 GB/s** (113.31 GiB/s) | **40.5% noise** isolated to `RawPass` (`0.00% FP`) |
| **Kafka Demultiplexer** (`kafka-demux`) | **12T** · Python C-FFI · `366.08 MiB` real corpora without periodic noise (46.8% high-entropy binary, 53.2% text/logs) | **18.04 GB/s** (16.80 GiB/s) | Full `LHC` byte-level scan; **100.00% Precision**, `0.00% FP` |
| **Kafka Demultiplexer** (`kafka-demux`) | **1T** · Python C-FFI · `366.08 MiB` real corpora without periodic noise (46.8% high-entropy binary, 53.2% text/logs) | **9.27 GB/s** (8.63 GiB/s) | Single-core worst-case baseline; **100.00% Precision**, `0.00% FP` |

> *Note on Kafka Demux Throughput:* Effective logical throughput (**121.67–165.54 GB/s**) exceeds sequential DRAM bandwidth (~60 GB/s) on streams rich in periodic binary noise and micro-packets (`<1024B`) because the 3-point scanner triggers an early exit at the first payload probe (`+32B`) when invoked with pre-allocated C-ABI descriptor ring buffers. On real corpora without periodic noise (**9.27 GB/s** 1T / **18.04 GB/s** 12T), throughput reflects full byte-level `LHC` scanning across all payloads plus Python `ctypes` batch marshaling.

### End-to-End Kafka + `Zstd` Pipeline Impact (`benchmarks/bench_zstd_e2e.py`)

Measured on **973.00 MiB** (`65,536` messages) assembled from `./datasets` (`$CHROMATIN_DATASETS_DIR`: ~57.9% compressible logs/text/XML, ~42.1% high-entropy binary dumps and periodic frames) using native `libzstd` (`level=3`) on **Intel Xeon E5-2696 v3**:


| Concurrency | Blind `Zstd` Only (Wall / Throughput) | `Chromatin RawPass + Zstd` (Wall / Throughput) | Router Overhead | End-to-End Time & CPU Saved | Output Footprint (`Ratio`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1T** (Single Core) | `3.026 s` (`0.34 GB/s`) | **`2.061 s` (`0.49 GB/s`)** | `200.23 ms` | **`31.9%` saved** (`1.47x` faster) | `442.2 → 497.7 MiB` (`2.20x → 1.96x`, `+12.5%` for `42.1%` uncompressed `RawPass`) |
| **12T** (Multi-Core) | `1.060 s` (`0.96 GB/s`) | **`0.842 s` (`1.21 GB/s`)** | `32.87 ms` | **`20.6%` saved** (`1.26x` faster) | `442.2 → 497.7 MiB` (`2.20x → 1.96x`, `+12.5%` for `42.1%` uncompressed `RawPass`) |

> *Note on Host Runtime Overhead:* Both pipelines in `bench_zstd_e2e.py` are orchestrated from Python via `ctypes` (`65,536` per-message C-FFI transitions). On `12T`, Python GIL scheduling between `ZSTD_compress` calls accounts for ~10% of the wall-clock difference compared to `1T`; in native host runtimes (`Rust`, `Go`, `C++`) without GIL contention, end-to-end multi-core savings track the single-core baseline (**~30–35%**).


### Single-Core Industry Reference Baselines (Comparable Haswell-EP Hardware)

To contextualize our single-core C-FFI baselines (**6.54 GB/s** for stateful RAG chunking and **9.27 GB/s** for worst-case full-scan Kafka demultiplexing on Intel Xeon E5-2696 v3 / Haswell-EP), the tables below list established industry reference throughput ranges that standard chunkers, tokenizers, and ingress tools achieve on a single core of comparable Haswell-EP hardware under similar mixed-corpus conditions:

#### 1. Structural Pre-Filtering vs. Full Tokenization & Regex Splitting (Single Core vs. `6.54 GB/s` 1T)

> *Scope Note:* Unlike BPE tokenizers or regex splitters that decode UTF-8 and emit token IDs, `chromatin-smart-ingest` acts as an **L1 structural pre-filter** operating on raw byte gradients (`64B` alignment grid). The reference numbers below illustrate the throughput gap when using Chromatin to isolate binary clutter *before* invoking downstream parsers or GPU embedding models:


| Pre-Filter / Chunker / Tokenizer Architecture (Single Haswell-EP Core) | Reference 1T Throughput | Throughput Ratio (`6.54 GB/s` 1T) |
| :--- | :--- | :--- |
| **Python Regex Splitters (`LangChain RecursiveCharacterTextSplitter`)** | 0.02 – 0.05 GB/s | **130x – 320x** |
| **Rust BPE Tokenizers (`tiktoken` / `HuggingFace tokenizers`)** | 0.03 – 0.08 GB/s | **80x – 210x** |
| **Compiled Rust Regex / Aho-Corasick Splitters (`text-splitter` / `semchunk`)** | 0.15 – 0.45 GB/s | **14x – 43x** |
| **Chromatin RAG Structural Chunker (`1T` Python C-FFI, stateful Vector FSM)** | **6.54 GB/s** (measured) | **Baseline** |

#### 2. Stream Ingress Routers & Compressors (Single Core vs. `9.27 GB/s` 1T)


| Ingress / Compression Method (Single Haswell-EP Core) | Reference 1T Throughput | Throughput Ratio (`9.27 GB/s` 1T) |
| :--- | :--- | :--- |
| **Content Sniffing / Regex (`libmagic` / `file`)** | 0.1 – 0.5 GB/s | **18x – 90x** |
| **Shannon Entropy $H = -\sum_{i} p_i \log_2 p_i$** | 0.3 – 0.8 GB/s | **11x – 30x** |
| **Zstd Compression (levels 1–3) / Gzip** | 0.4 – 1.2 GB/s | **8x – 23x** |
| **Standard `LZ4` Compression (scalar C, default in Kafka/Linux)** | 0.5 – 0.75 GB/s | **12x – 18x** |
| **SIMD-Accelerated `LZ4` Compression (AVX2 / Intel IPP)** | 0.8 – 1.5 GB/s | **6x – 11x** |
| **SIMD JSON Parsing (`simdjson`)** | 2.0 – 3.5 GB/s | **2.6x – 4.6x** |
| **SIMD-Accelerated `LZ4` Decompression** | 4.0 – 5.5 GB/s | **1.7x – 2.3x** |
| **Chromatin Kafka Demux (`1T` Python C-FFI, full `LHC` scan)** | **9.27 GB/s** (measured) | **Baseline** |

---

## 🔬 Hardware Acceleration & SIMD Parity

Chromatin Core is built to run natively across heterogeneous server fleets (`x86_64` and `ARM64`) while producing consistent chunking and filtering decisions regardless of CPU vendor:

* **Native SIMD Acceleration (`x86_64` AVX2 & `ARM64` NEON):** Both critical hot paths—byte-gradient entropy scoring (`LHC`) and the 5-circuit periodic noise detector (strides `2B, 3B, 4B, 8B, and 16B` UUID)—are implemented directly using hardware vector intrinsics: 256-bit **AVX2** (`vpsadbw` and cross-lane sliding shifts) on Intel/AMD, and 128-bit **NEON** (`vaddlvq_u8` widening reduction without 8-bit overflow) on AWS Graviton and Apple Silicon.
* **Cross-Architecture Result Parity:** Each SIMD path maintains bit-exact parity with its ISA scalar reference. Because the branchless overlapping tail vector duplicates a single boundary pair at `len - (W + 1)` on vector-aligned lengths (`W = 32` for AVX2, `W = 16` for NEON), cross-ISA `LHC` scores carry an intentional, bounded `<= 255/N` variance on single blocks (and up to `<= 255/64 ≈ 3.98` across sixteen 64-byte cells in a `1024B` RAG macro-stride, which can cause slight boundary divergence near threshold edges while keeping periodic-noise bypass decisions identical across x86 and ARM).
* **Zero-Config Runtime Dispatch:** When compiled with the `std` feature, the binary automatically detects `AVX2` support at runtime on `x86_64` and enables hardware acceleration without requiring target-specific builds. `ARM64` uses native NEON out of the box, while legacy hardware seamlessly falls back to a bit-exact scalar path with zero risk of illegal instruction (`SIGILL`) crashes.


---

## 🛡️ Memory Safety & Zero-OOB Guarantees

To run at memory-bus speed, Chromatin Core relies on `unsafe` Rust and hardware SIMD intrinsics—engineered to eliminate the three classic failure modes of high-speed native libraries:

* **Verified by Miri (`0` UB, `0` Leaks, `0` Data Races):** Covered execution paths across all three crates—including raw pointer arithmetic, lock-free table initialization, and the 40-byte C-ABI state boundary—pass `cargo +nightly miri test`, Rust's official undefined-behavior detector, with zero memory errors or data races.
* **Buffer-Overrun Safe on Arbitrary Lengths (`Zero-OOB`):** A common pitfall in SIMD byte-shifting algorithms is reading past the end of an input buffer (`Segfault`) on the final vector load. Chromatin Core bounds its lookahead pass with an overlapping tail vector so the CPU never reads a single byte past `len - 1`—safely accepting unpadded buffers of any arbitrary byte length.
* **Transactional FFI Isolation (`Hydration / Flush`):** When invoked from Python, Go, or C++, host state is first unpacked into stack-local Rust variables, processed inside a `std::panic::catch_unwind` safety dome without mutating host memory in place, and committed back atomically only on success. Even if an internal fault occurs, the calling host process will never suffer corrupted state or a hard crash.

---
## 🚀 Quick Start

### Pre-Built Binaries & Python Wheel (Zero-Compile)
Pre-built C-ABI archives (`chromatin-core-v*-linux-x86_64.tar.gz` and `chromatin-core-v*-macos-arm64.tar.gz` bundling `.so`/`.dylib` + `include/chromatin.h`) and the pure-Python SDK wheel (`chromatin_core-*-py3-none-any.whl`) are available on the **[GitHub Releases](https://github.com/Cromatin-dev/chromatin-core/releases)** page.

### Supported Platforms & Prerequisites (Building from Source)
* **OS & Architecture:** 64-bit **Linux** or **macOS** (`x86_64` or `ARM64` / Apple Silicon; **Windows** supported via **WSL2**)
* **Rust Toolchain:** `1.75+` (`cargo`)
* **Python:** `3.10+` with `pytest` (for C-ABI layout gates and stateful FSM integration tests)
* **Build & Fetch Utilities:** `bash`, `make`, C-compatible linker (`cc` / `gcc` / `clang`), plus `curl` (or `wget`), `unzip`, and `tar` (for optional corpus downloads)

### Build, Test & Benchmark (Zero-Download Out of the Box)

No external datasets are required to verify or benchmark Chromatin Core: when no dataset files are present on disk, both the Rust (`64 MiB`) and Python (`256 MiB`) benchmarks automatically fall back to a deterministic in-memory synthetic stream.

```bash
# 1. Build the core hub and both C-FFI shared libraries (.so / .dylib) in release mode
make build

# 2. Optional: install the zero-dependency Python SDK wrapper (`py.typed` included)
pip install --no-build-isolation -e sdk/chromatin-py

# 3. Run the 30-second visual C-FFI demonstration for both Spokes
python3 examples/quickstart.py

# 4. Verify #![no_std] compatibility and run Rust unit tests + Python C-ABI / Vector FSM suites
make test

# 5. Verify zero Undefined Behavior (UB) & zero memory leaks via Rust Miri
make miri

# 6. Run native Rust Criterion benchmarks (uses built-in 64 MiB synthetic stream or CHROMATIN_BENCH_DATASET)
make bench

# 7. Run end-to-end Python C-FFI throughput benchmark (uses built-in 256 MiB synthetic mix, no downloads needed)
make bench-py

# 8. Run cross-architecture Roofline core-scaling benchmark (1T..NT, NUMA first-touch + OOM guard)
python3 benchmarks/bench_scaling.py
```

### Optional: Reproducing Benchmarks on Real-World Corpora
To reproduce our mixed-corpus measurements on public scientific and systems datasets (Silesia Corpus, OpenStack Loghub, and NCBI SRA), run `./scripts/fetch_datasets.sh`—it downloads the archives, verifies archive integrity (`unzip -tq` / `tar -tzf`), and organizes them into `./datasets/` (or `$CHROMATIN_DATASETS_DIR`):

```bash
# Fetch the lightweight corpus bundle (~310 MiB unpacked: Silesia + OpenStack, skipping the 732 MiB SRA dump)
./scripts/fetch_datasets.sh --light

# Or fetch the full bundle including the 732.71 MiB SRR1810902 dump (~1.05 GiB total):
# ./scripts/fetch_datasets.sh

# Re-run the C-FFI benchmark against the downloaded real-world corpora
make bench-py
```


> **Host Integration Best Practice (Zero-Allocation Ring Buffer):**
> When invoking `chromatin_demux_process_batch` from managed runtimes (Python, Go, JVM), pre-allocate and reuse `ChromatinKafkaMessage` descriptor arrays and `ChromatinDemuxResult` buffers inside a ring pool. Dynamically constructing or mutating `ctypes`/FFI descriptor structs on the fly per batch incurs ~20x host-side GIL/allocation overhead (~5 GB/s ceiling in Python), whereas reusing pre-allocated C-ABI buffers unlocks full memory-bus throughput (**>120 GB/s** on 12 cores).
---
## 💻 Usage (3-Line Python SDK Integration)

Install the zero-dependency wrapper with `pip install --no-build-isolation -e sdk/chromatin-py` (or add `sdk/chromatin-py` to `PYTHONPATH`). A standalone zero-import demo script is also included in [`examples/quickstart.py`](examples/quickstart.py):

```text
=== [1/2] SPOKE 1: Visual Structural Chunker (`chromatin-smart-ingest`) ===
Stream Layout : [0..4095) Logs | [4095..8191) Binary | [8191..12262) JSON
Total Stream  : 12,262 B -> Split into 3 chunks:

  Chunk #0 [    0.. 4160) | len=4160 B | LHC= 20.59 | CUT: CONTEXT SWITCH
           Preview: "2026-12-05T10:15:01Z INFO [worker-04..."
  Chunk #1 [ 4160.. 8256) | len=4096 B | LHC= 85.49 | CUT: CONTEXT SWITCH
           Preview: <BINARY hex: 0A 16 87 C9 41 A3 3E AF BB A0 28 96 ...>
  Chunk #2 [ 8256..12262) | len=4006 B | LHC= 29.11 | END: MAX_CAP / EOF
           Preview: "t":"audit_ok","region":"eu-central-1..."

=== [2/2] SPOKE 2: Kafka Entropy Router (`chromatin-kafka-demux`) ===
  msg_id=1000 | micro_packet (<1024B)  ( 320 B) | LHC=  0.00 -> COMPRESS (Zstd/LZ4)
  msg_id=1001 | structured_json_logs   (3584 B) | LHC= 27.69 -> COMPRESS (Zstd/LZ4)
  msg_id=1002 | periodic_uuid_noise    (4128 B) | LHC=255.00 -> RawPass (SKIP ZSTD/LZ4)
  msg_id=1003 | encrypted_random_blob  (4096 B) | LHC=85.24 -> RawPass (SKIP ZSTD/LZ4)
```

### 1. Structural RAG Chunking (`ChromatinChunker`)
`ChromatinChunker` encapsulates the 40-byte `ChromatinFFIStateMachine` and automatically drains re-entrant `BufferOverflow` iterations behind a zero-copy `memoryview` API:

```python
from chromatin import ChromatinChunker

chunker = ChromatinChunker(delta_threshold=25.0, min_chunk_size=128, max_chunk_size=8192)
for view, boundary in chunker.split_views(payload):
    process_chunk(view, is_context_switch=boundary.is_context_switch)
```

### 2. Kafka Stream Entropy Routing (`ChromatinDemux`)
`ChromatinDemux` pre-allocates C-ABI descriptor ring buffers once at initialization and reuses them across batches (`route_batch` for byte payloads, or `route_raw_pointers` for zero-marshal `(msg_id, ptr_addr, len)` tuples):

```python
from chromatin import ChromatinDemux

demux = ChromatinDemux(lhc_bypass_threshold=80.0, max_batch_messages=256)
for decision in demux.route_batch(batch):
    route = "RawPass" if decision.is_binary_bypass else "Compress"
```

---

## 📦 Repository Layout

```text
chromatin-core/
├── LICENSE.md                  # Business Source License 1.1 (BSL 1.1 -> Apache 2.0 on 2030-12-01)
├── README.md                   # Architecture overview, benchmarks, and quick start
├── Makefile                    # Unified build, test, and benchmark targets
├── pyproject.toml              # Pytest test-suite configuration
├── chromatin-monorepo/         # HUB: #![no_std] core math workspace (panic = "abort")
│   ├── Cargo.toml
│   └── chromatin-lhc/
├── chromatin-smart-ingest/     # SPOKE 1: Stateful RAG chunker (cdylib, panic = "unwind", 40B C-ABI)
├── chromatin-kafka-demux/      # SPOKE 2: High-load Kafka router (cdylib, AVX2 + NEON autocorrelator)
├── include/                    # Public C-ABI header (`chromatin.h`) with compile-time layout assertions
├── sdk/
│   └── chromatin-py/           # Zero-dependency Python C-FFI wrapper (`py.typed` included)
├── examples/                   # Runnable 30-second C-FFI quickstart demo (quickstart.py)
├── tests/                      # C-ABI layout gates, stateful FSM, SDK & periodicity test suites
├── benchmarks/                 # Self-contained corpus throughput, Zstd E2E & Roofline scaling benchmarks
└── scripts/                    # Benchmark dataset fetcher (fetch_datasets.sh)

```
---
## 📐 C-ABI Contract Reference

Both C-FFI Spokes expose a strict 64-bit C-ABI (`x86_64` / `aarch64`, 8-byte struct alignment) verified at compile time:

### Binary Layout & Alignment Rules

| C-ABI Struct | Spoke | Size | Align | Description |
| :--- | :--- | :---: | :---: | :--- |
| `ChromatinFFIStateMachine` | `smart-ingest` | **40 B** | 8 B | Persistent stream state (`session_id`, stride/chunk cursors, `anchor_lhc`, flags). Zero-initialize for cold start. |
| `ChromatinChunkBoundary` | `smart-ingest` | **24 B** | 8 B | Output chunk descriptor (`offset`, `length`, `lhc_value`, `is_context_switch`). |
| `ChromatinDemuxConfig` | `kafka-demux` | **16 B** | 8 B | Batch router thresholds (`lhc_bypass_threshold`, `max_batch_messages`). |
| `ChromatinKafkaMessage` | `kafka-demux` | **24 B** | 8 B | Zero-copy message input descriptor (`msg_id`, `data_ptr`, `data_len`). |
| `ChromatinDemuxResult` | `kafka-demux` | **16 B** | 8 B | Per-message routing decision (`msg_id`, `lhc_value`, `is_binary_bypass`). |

> **Pointer Alignment:** All C-ABI struct pointers (`state_ptr`, `out_splits_ptr`, `config_ptr`, `messages_ptr`, `out_results_ptr`) must be 8-byte aligned. Raw payload pointers (`base_data_ptr` / `data_ptr`) accept **arbitrary byte alignment** (`_mm256_loadu_si256` / `vld1q_u8`).

### Status Return Codes (`ChromatinStatus` / `ChromatinDemuxStatus`)

| Code | Status | Host Action |
| :---: | :--- | :--- |
| **`0`** | `Success` | Slice or batch completed. Caller may advance or release input buffers. |
| **`1`** | `InvalidParameters` | Phase 0 guard rejected inputs (null/unaligned struct pointer, `total_data_len < 1024`, `min > max`, or `NaN`). |
| **`2`** | `BufferOverflow` | Output array filled before EOF. Drain `out_splits[0..*out_splits_count]` and re-invoke with the **exact same** `base_data_ptr` and `state_ptr` (do **not** advance `base_data_ptr`). |
| **`99`** | `ExecutionPanic` | Internal fault trapped by `catch_unwind`; host memory remains untouched. |
| **`100`** | `InvalidStateMismatch` | `incoming_session_id` does not match an active `ChromatinFFIStateMachine` (`smart-ingest` only). |

<details>
<summary><strong>Formal Proof: Zero-OOB SIMD Lookahead & ARM64 <code>STLR</code> Coherency</strong></summary>

#### 1. Mathematical Proof of `Zero-OOB` SIMD Lookahead
For an input slice of length $N \ge W + 1$ (where $W = 32$ for AVX2 and $W = 16$ for NEON), valid zero-based byte indices lie strictly within $[0, N - 1]$.
The main vector loop executes $\text{chunks\_count} = \lfloor (N - 1) / W \rfloor$ iterations, loading `curr_ptr` at `offset` and `next_ptr` at `offset + 1`. On the final iteration $i = \text{chunks\_count} - 1$:

$$\text{offset}_{\max} = \left( \left\lfloor \frac{N - 1}{W} \right\rfloor - 1 \right) \times W \le N - (W + 1)$$

Consequently, the lookahead vector load at `next_ptr = base_ptr + offset + 1` reads $W$ bytes starting at most at index $N - W$, so its terminal byte lands at:

$$\text{final\_read\_index} = (N - W) + W - 1 = N - 1$$

For vector-aligned lengths ($N \bmod W = 0$), a single overlapping tail vector loads from `len - (W + 1)` (upper bound $(N - W - 1) + 1 + (W - 1) = N - 1$); for unaligned lengths, the remaining suffix `data[chunks_count * W .. N]` is reconciled via `.windows(2)` in L1 cache. Zero out-of-bounds reads can occur on any buffer length.

#### 2. Lock-Free `Acquire` / `Release` Coherency on Weakly-Ordered ARM64
In `chromatin-lhc/src/lut.rs`, the 4 KB (`1025 × f32`) reciprocal lookup table is lazily hydrated once inside a 64-byte cache-line-aligned `UnsafeCell` guarded by an `AtomicU8` state machine (`UNINIT = 0 → WRITING = 1 → READY = 2`):
* **Writer Thread:** Populates `[f32; 1025]` and commits via `STATE_GUARD.store(STATE_READY, Ordering::Release)`, compiling to `STLR` on ARMv8/ARM64—architecturally guaranteeing all prior table stores are visible to every core before `STATE_READY` becomes observable.
* **Reader Threads:** Spin via `core::hint::spin_loop()` until `STATE_GUARD.load(Ordering::Acquire) == STATE_READY` (`LDAR` on ARM64), establishing a strict `happens-before` edge before returning an immutable `&'static [f32; 1025]` reference.

</details>

---
## 🗺️ Roadmap

* **`v5.1.6` (Current):** User-space engine (`x86_64` AVX2 & `ARM64` NEON), discrete `1024B`/`64B` Vector FSM, 5-circuit branchless periodic noise autocorrelator, strict 40-byte C-ABI state contract (`include/chromatin.h`), zero-dependency Python SDK (`sdk/chromatin-py` with `py.typed`), cross-architecture Roofline benchmark (`benchmarks/bench_scaling.py`), and full `Miri` memory-safety verification (`0 UB`).
* **`Q1 2027` — Observability Filter (`Fluent Bit`) & Go SDK (`cgo`):** Native C filter plugin for **Fluent Bit** (`flb-filter-chromatin`) to drop or divert binary log floods at edge collectors, plus an idiomatic Go (`cgo` + `runtime.Pinner`) ring-buffer wrapper over `include/chromatin.h`.
* **`2027` — `x86_64-v4` (AVX-512) & Two-Step `Polymerase`:** Folding 64-byte `SigmaFactor` micro-steps into single 512-bit `ZMM` registers (`_mm512_sad_epu8`) to saturate multi-channel DDR5 memory buses and streamlining `Polymerase` macro-strides (`128B + 896B`).
* **Adaptive Tiered Compression (`Zstd` / `LZ4` / `RawPass`):** Reference dispatcher routing structured payloads (`LHC < 65`) to `Zstd`, dense telemetry (`65 ≤ LHC < 80`) to lightweight `LZ4`, and high-entropy/periodic noise to `RawPass` to eliminate the `+12.5%` storage delta on periodic streams while preserving ~30% CPU savings.
* **`2028` — Edge & SmartNIC Offload:** Compiling the bare-metal `#![no_std]` core directly into **NVIDIA BlueField-3 DPU** firmware to filter binary and periodic noise before data crosses the host PCIe bus.



---

## ⚖️ License

**Chromatin Core** is licensed under the **Business Source License 1.1 (BSL 1.1)** — see [LICENSE.md](LICENSE.md) for full terms.

* **Licensor:** [@Cromatin-dev](https://github.com/Cromatin-dev)
* **Commercial Licensing & Inquiries:** For commercial licensing, enterprise integration, or partnership inquiries, contact the Licensor at [cromatin-dev@proton.me](mailto:cromatin-dev@proton.me).
* **Additional Use Grant (Free Production Use):** You may freely use, modify, and deploy Chromatin Core in internal production environments of any scale, as well as for academic research and evaluation.
* **Commercial Restriction:** Offering Chromatin Core (or a derivative) as a hosted commercial Managed Service, SaaS/PaaS data ingestion API, or embedding it into commercial database/streaming infrastructure products requires a separate commercial license from the Licensor.
* **Open-Source Conversion:** On **December 1, 2030** (`Change Date: 2030-12-01`, or four years after the first public release of a given version, whichever comes first), the codebase automatically converts to **Apache License 2.0**.

---
Copyright © 2026 [@Cromatin-dev](https://github.com/Cromatin-dev). All rights reserved.
