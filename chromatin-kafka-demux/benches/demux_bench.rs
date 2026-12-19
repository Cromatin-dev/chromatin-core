use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use chromatin_kafka_demux::{
    chromatin_demux_process_batch, ChromatinDemuxConfig, ChromatinDemuxResult, ChromatinKafkaMessage,
};

fn bench_kafka_demux_batch(c: &mut Criterion) {
    let payload_data = std::env::var("CHROMATIN_BENCH_DATASET")
        .ok()
        .and_then(|path| std::fs::read(path).ok())
        .filter(|bytes| bytes.len() >= 100 * 1024)
        .unwrap_or_else(|| {
            eprintln!("[INFO] CHROMATIN_BENCH_DATASET not set or invalid; running on deterministic 64 MiB mixed synthetic workload.");
            // Deterministic 64MB mixed payload fallback (JSON + periodic frames + high-entropy noise)
            let total_size = 64 * 1024 * 1024;
            let msg_len = total_size / 100;
            let mut buf = Vec::with_capacity(total_size);
            let text_block = b"{\"timestamp\":\"2026-12-01T00:00:00Z\",\"level\":\"INFO\",\"service\":\"ingest\",\"msg\":\"ok\"}\n";
            let binary_block = b"\xCA\xFE\xBA\xBE\xBE\xBA\xFE\xCA\xDE\xAD\xBE\xEF\x01\x02\x03\x04";
            let mut seed: u32 = 0x1234_5678;

            for i in 0..100 {
                let target_end = if i == 99 { total_size } else { (i + 1) * msg_len };
                match i % 3 {
                    0 => {
                        while buf.len() < target_end {
                            let take = (target_end - buf.len()).min(text_block.len());
                            buf.extend_from_slice(&text_block[..take]);
                        }
                    }
                    1 => {
                        while buf.len() < target_end {
                            let take = (target_end - buf.len()).min(binary_block.len());
                            buf.extend_from_slice(&binary_block[..take]);
                        }
                    }
                    _ => {
                        while buf.len() < target_end {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            buf.push((seed >> 24) as u8);
                        }
                    }
                }
            }
            buf
        });

    let msg_size = payload_data.len() / 100;
    let mut mock_messages = Vec::with_capacity(100);

    for i in 0..100 {
        let start = i * msg_size;
        let end = start + msg_size;
        mock_messages.push(ChromatinKafkaMessage {
            msg_id: i as u64,
            data_ptr: payload_data[start..end].as_ptr(),
            data_len: msg_size,
        });
    }

    let config = ChromatinDemuxConfig {
        lhc_bypass_threshold: 80.0,
        max_batch_messages: 100,
    };

    let mut out_results = vec![
        ChromatinDemuxResult {
            msg_id: 0,
            lhc_value: 0.0,
            is_binary_bypass: 0
        };
        100
    ];
    let mut out_results_count = 0usize;

    let mut group = c.benchmark_group("Chromatin_Middleware_Kafka_Demux");
    group.throughput(Throughput::Bytes((msg_size * 100) as u64));

    group.bench_function("demux_binary_garbage_routing", |b| {
        b.iter(|| {
            let local_config = ChromatinDemuxConfig {
                lhc_bypass_threshold: config.lhc_bypass_threshold,
                max_batch_messages: config.max_batch_messages,
            };
            let status = unsafe {
                chromatin_demux_process_batch(
                    &local_config,
                    mock_messages.as_ptr(),
                    mock_messages.len(),
                    out_results.as_mut_ptr(),
                    out_results.len(),
                    &mut out_results_count,
                )
            };
            black_box(status);
        })
    });
    group.finish();
}

criterion_group!(benches, bench_kafka_demux_batch);
criterion_main!(benches);
