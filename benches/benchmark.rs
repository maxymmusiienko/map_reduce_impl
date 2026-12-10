use std::sync::Arc;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

use map_reduce_impl::algorithms::matrix_vector_multiplication::{multiply_matrix_vector, MvmInput};
use map_reduce_impl::algorithms::word_count::WordCountTask;
use map_reduce_impl::core::traits::MapReduceEngine;
use map_reduce_impl::engines::rayon_pool::RayonEngine;
use map_reduce_impl::engines::sequential::SequentialEngine;
use map_reduce_impl::engines::thread_pool::ThreadPoolEngine;

/// Генерує синтетичний датасет для WordCount
fn generate_word_dataset(num_lines: usize) -> Vec<String> {
    let base_phrases = [
        "Rust concurrency is fearless and memory safe without garbage collection",
        "MapReduce pattern distributes data processing across multiple worker threads",
        "Systems programming requires deep understanding of ownership and lifetimes",
        "Work stealing schedulers balance CPU load dynamically at runtime",
        "Cryptographic algorithms and lattice reductions benefit from parallel execution",
    ];

    (0..num_lines)
        .map(|i| base_phrases[i % base_phrases.len()].to_string())
        .collect()
}

/// Генерує детерміновану розріджену матрицю (щільність ~50%) та вектор для MVM
fn generate_mvm_dataset(num_rows: usize, num_cols: usize) -> Vec<MvmInput> {
    let mut inputs = Vec::with_capacity((num_rows * num_cols) / 2 + num_cols);

    for j in 0..num_cols {
        inputs.push(MvmInput::Vector {
            j,
            val: (j as f64) * 0.25 + 1.0,
        });
    }

    for i in 0..num_rows {
        for j in 0..num_cols {
            if (i + j) % 2 == 0 {
                let val = ((i * 7 + j * 13) % 20) as f64 - 9.5;
                inputs.push(MvmInput::Matrix { i, j, val });
            }
        }
    }

    inputs
}

fn bench_word_count(c: &mut Criterion) {
    let mut group = c.benchmark_group("WordCount_Engines");
    group.sample_size(20);

    let dataset_size = 100_000;
    let dataset = generate_word_dataset(dataset_size);
    let task = Arc::new(WordCountTask);

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let seq_engine = SequentialEngine;
    group.bench_with_input(
        BenchmarkId::new("Sequential", dataset_size),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = seq_engine.execute(Arc::clone(&task), black_box(data.clone()));
                black_box(res);
            });
        },
    );

    let pool_engine = ThreadPoolEngine::new(num_threads);
    group.bench_with_input(
        BenchmarkId::new(format!("CustomThreadPool_{}t", num_threads), dataset_size),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = pool_engine.execute(Arc::clone(&task), black_box(data.clone()));
                black_box(res);
            });
        },
    );

    let rayon_engine = RayonEngine;
    group.bench_with_input(
        BenchmarkId::new("Rayon", dataset_size),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = rayon_engine.execute(Arc::clone(&task), black_box(data.clone()));
                black_box(res);
            });
        },
    );

    group.finish();
}

fn bench_matrix_vector(c: &mut Criterion) {
    let mut group = c.benchmark_group("MatrixVector_Striping_Engines");
    group.sample_size(20);

    let num_rows = 600;
    let num_cols = 600;
    let beta = 30; // 20 смуг -> 12 000 ключів (i, s) у Раунді 1
    let label = format!("{}x{}_beta{}", num_rows, num_cols, beta);

    let dataset = generate_mvm_dataset(num_rows, num_cols);

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    // 1. Sequential Engine
    let seq_engine = SequentialEngine;
    group.bench_with_input(
        BenchmarkId::new("Sequential", &label),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = multiply_matrix_vector(
                    &seq_engine,
                    black_box(data.clone()),
                    num_rows,
                    beta,
                );
                black_box(res);
            });
        },
    );

    // 2. Custom ThreadPool Engine
    let pool_engine = ThreadPoolEngine::new(num_threads);
    group.bench_with_input(
        BenchmarkId::new(format!("CustomThreadPool_{}t", num_threads), &label),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = multiply_matrix_vector(
                    &pool_engine,
                    black_box(data.clone()),
                    num_rows,
                    beta,
                );
                black_box(res);
            });
        },
    );

    // 3. Rayon Engine
    let rayon_engine = RayonEngine;
    group.bench_with_input(
        BenchmarkId::new("Rayon", &label),
        &dataset,
        |b, data| {
            b.iter(|| {
                let res = multiply_matrix_vector(
                    &rayon_engine,
                    black_box(data.clone()),
                    num_rows,
                    beta,
                );
                black_box(res);
            });
        },
    );

    group.finish();
}

criterion_group!(benches, bench_word_count, bench_matrix_vector);
criterion_main!(benches);
