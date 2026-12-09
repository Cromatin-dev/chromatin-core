.PHONY: all build quickstart test bench bench-py miri clean

SHELL := /usr/bin/env bash
RUSTFLAGS_NATIVE ?= -C target-cpu=native

all: build

build:
	@echo "==> [1/3] Building HUB: chromatin-lhc (release)..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo build --manifest-path chromatin-monorepo/Cargo.toml --release
	@echo "==> [2/3] Building SPOKE 1: chromatin-smart-ingest (cdylib, panic=unwind)..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo build --manifest-path chromatin-smart-ingest/Cargo.toml --release
	@echo "==> [3/3] Building SPOKE 2: chromatin-kafka-demux (cdylib, panic=unwind)..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo build --manifest-path chromatin-kafka-demux/Cargo.toml --release
	@echo "==> Build complete."

quickstart: build
	@echo "==> Running 30-second C-FFI visual quickstart..."
	python3 examples/quickstart.py


test: build
	@echo "==> [1/5] Checking HUB #![no_std] bare-metal compatibility (rag & kafka)..."
	cargo check --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --no-default-features --features "rag"
	cargo check --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --no-default-features --features "kafka"
	@echo "==> [2/5] Running HUB unit tests (profile: rag + std)..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo test --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --features "rag std" --release
	@echo "==> [3/5] Running HUB unit tests (profile: kafka + std, zero-LUT)..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo test --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --no-default-features --features "kafka std" --release
	@echo "==> [4/5] Running SPOKE 1 & SPOKE 2 unit tests..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo test --manifest-path chromatin-smart-ingest/Cargo.toml --release
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo test --manifest-path chromatin-kafka-demux/Cargo.toml --release
	@echo "==> [5/5] Running Python C-FFI & ABI test suite (pytest)..."
	pytest -v tests/ --ignore=tests/archive

bench: build
	@echo "==> Running Criterion hardware benchmarks..."
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo bench --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --features std --bench lhc_bench
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo bench --manifest-path chromatin-kafka-demux/Cargo.toml --bench demux_bench

bench-py: build
	@echo "==> Running C-FFI mixed-corpus Python benchmark..."
	python3 benchmarks/bench_corpus_mix.py

miri:
	@echo "==> Running Miri UB & memory leak verification..."
	RUSTFLAGS="" MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --features "rag std"
	RUSTFLAGS="" MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test --manifest-path chromatin-monorepo/Cargo.toml -p chromatin-lhc --no-default-features --features "kafka std"
	RUSTFLAGS="" MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test --manifest-path chromatin-smart-ingest/Cargo.toml
	RUSTFLAGS="" MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test --manifest-path chromatin-kafka-demux/Cargo.toml

clean:
	cargo clean --manifest-path chromatin-monorepo/Cargo.toml
	cargo clean --manifest-path chromatin-smart-ingest/Cargo.toml
	cargo clean --manifest-path chromatin-kafka-demux/Cargo.toml
