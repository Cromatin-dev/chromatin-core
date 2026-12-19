use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use chromatin_lhc::{calculate_lhc_raw, LhcEnginePath};
use rayon::prelude::*;

fn bench_chromatin_lhc_parallel_stream(c: &mut Criterion) {
    let data = std::env::var("CHROMATIN_BENCH_DATASET")
        .ok()
        .and_then(|path| std::fs::read(path).ok())
        .filter(|bytes| bytes.len() >= 64 * 1024)
        .unwrap_or_else(|| {
            eprintln!("[INFO] CHROMATIN_BENCH_DATASET not set or invalid; running on deterministic 64 MiB synthetic workload.");
            // Deterministic 64MB fallback buffer (exceeds typical L3 cache sizes)
            let mut buf = vec![0u8; 64 * 1024 * 1024];
            let mut seed: u32 = 0x1234_5678;
            for b in buf.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
            buf
        });

    let mut group = c.benchmark_group("Chromatin_Core_Parallel_Hardware_Line");
    group.throughput(Throughput::Bytes(data.len() as u64));

    let chunks: Vec<&[u8]> = data.chunks(64 * 1024).collect();

    // Verify SIMD hardware acceleration is active before running the timed loop
    let (_, _, probe_path) = calculate_lhc_raw(chunks[0]);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        probe_path,
        LhcEnginePath::Avx2VectorLoad,
        "AVX2 is not active! Run bench with `--features std` or `RUSTFLAGS='-C target-cpu=native'`"
    );
    #[cfg(target_arch = "aarch64")]
    assert_eq!(
        probe_path,
        LhcEnginePath::NeonVectorLoad,
        "NEON SIMD path is not active!"
    );

    group.bench_function("simd_parallel_rayon_ingest", |b| {
        b.iter(|| {
            let _results: Vec<(u64, f32, LhcEnginePath)> = chunks
                .par_iter()
                .map(|chunk| calculate_lhc_raw(black_box(chunk)))
                .collect();
            black_box(_results);
        })
    });
    group.finish();
}

criterion_group!(benches, bench_chromatin_lhc_parallel_stream);
criterion_main!(benches);

