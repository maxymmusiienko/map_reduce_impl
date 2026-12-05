//! Scalable Matrix-Vector Multiplication (MVM) using a two-round MapReduce Striping pattern.
//!
//! This module implements a distributed/parallel matrix-vector product $y = M \cdot v$
//! by partitioning the columns of matrix $M$ and elements of vector $v$ into vertical
//! stripes of width $\beta$.
//!
//! # Algorithm Overview
//! 1. **Round 1 (`StripingRound1`):** Maps matrix entries $M_{i,j}$ and vector entries $v_j$
//!    to stripe index $s = \lfloor j / \beta \rfloor$. Reducers compute partial dot products
//!    $\text{partial}(i, s)$ for each row $i$ within stripe $s$.
//! 2. **Round 2 (`StripingRound2`):** Aggregates all partial sums $\text{partial}(i, s)$
//!    across all stripes $s$ for a given row $i$ to produce the final vector entry $y_i$.

use std::collections::HashMap;
use std::sync::Arc;

use crate::core::traits::{MapReduceEngine, MapReduceTask};

/// Represents a single input element for the Matrix-Vector Multiplication pipeline.
#[derive(Clone, Debug, PartialEq)]
pub enum MvmInput {
    /// A non-zero entry $M_{i,j}$ of the matrix at row `i` and column `j`.
    Matrix { i: usize, j: usize, val: f64 },
    /// An entry $v_j$ of the vector at index `j`.
    Vector { j: usize, val: f64 },
}

/// Intermediate payload emitted during the Map phase of Round 1.
#[derive(Clone, Debug)]
enum StripeElement {
    Matrix { j: usize, val: f64 },
    Vector { j: usize, val: f64 },
}

/// Round 1 task: partitions inputs into vertical stripes of width `beta` and computes
/// partial row sums `partial(i, s)`.
struct StripingRound1 {
    /// Width of each vertical column stripe ($\beta > 0$).
    beta: usize,
    /// Total number of rows $n$ in the matrix.
    num_rows: usize,
}

impl MapReduceTask for StripingRound1 {
    type Input = MvmInput;
    /// Composite key `(row_index, stripe_index)`.
    type IntermediateKey = (usize, usize);
    type IntermediateValue = StripeElement;
    /// Partial dot product `partial(i, s)` for row `i` within stripe `s`.
    type Output = f64;

    fn map(&self, input: Self::Input) -> Vec<(Self::IntermediateKey, Self::IntermediateValue)> {
        match input {
            MvmInput::Matrix { i, j, val } => {
                // Integer division on `usize` naturally computes floor(j / beta)
                let s = j / self.beta;
                vec![((i, s), StripeElement::Matrix { j, val })]
            }
            MvmInput::Vector { j, val } => {
                let s = j / self.beta;
                // Replicate vector element across all `num_rows` within stripe `s`
                (0..self.num_rows)
                    .map(|i| ((i, s), StripeElement::Vector { j, val }))
                    .collect()
            }
        }
    }

    fn reduce(
        &self,
        _key: &Self::IntermediateKey,
        values: &[Self::IntermediateValue],
    ) -> Self::Output {
        // 1. Collect vector entries belonging to stripe `s` into a local lookup table (Vmap)
        let mut v_map: HashMap<usize, f64> = HashMap::new();
        for elem in values {
            if let StripeElement::Vector { j, val } = elem {
                v_map.insert(*j, *val);
            }
        }

        // 2. Accumulate products M_{i,j} * v_j for row `i` within stripe `s`
        let mut sum = 0.0;
        for elem in values {
            if let StripeElement::Matrix { j, val } = elem {
                if let Some(&v_val) = v_map.get(j) {
                    sum += val * v_val;
                }
            }
        }

        sum
    }
}

/// Round 2 task: aggregates partial sums across all stripes for each row `i`.
struct StripingRound2;

impl MapReduceTask for StripingRound2 {
    /// Tuple of `((row_index, stripe_index), partial_sum)` produced by Round 1.
    type Input = ((usize, usize), f64);
    /// Target row index `i`.
    type IntermediateKey = usize;
    /// Partial sum value from a single stripe.
    type IntermediateValue = f64;
    /// Final computed value $y_i$ for row `i`.
    type Output = f64;

    fn map(&self, input: Self::Input) -> Vec<(Self::IntermediateKey, Self::IntermediateValue)> {
        let ((i, _s), partial_sum) = input;
        vec![(i, partial_sum)]
    }

    fn reduce(
        &self,
        _key: &Self::IntermediateKey,
        values: &[Self::IntermediateValue],
    ) -> Self::Output {
        values.iter().sum()
    }
}

/// Executes a two-round MapReduce Matrix-Vector Multiplication ($y = M \cdot v$).
///
/// # Arguments
/// * `engine` - Any execution engine implementing [`MapReduceEngine`].
/// * `inputs` - A collection of [`MvmInput`] variants representing matrix and vector entries.
/// * `num_rows` - Total number of rows in the matrix ($n$).
/// * `beta` - Stripe width parameter ($\beta > 0$) controlling column partitioning granularity.
///
/// # Returns
/// A [`HashMap`] mapping each row index `i` to its resulting scalar value $y_i$.
///
/// # Panics
/// Panics if `beta == 0`.
pub fn multiply_matrix_vector<E: MapReduceEngine>(
    engine: &E,
    inputs: Vec<MvmInput>,
    num_rows: usize,
    beta: usize,
) -> HashMap<usize, f64> {
    assert!(beta > 0, "Stripe width beta must be greater than 0");

    // Round 1: Compute partial sums per (row, stripe) pair
    let round1 = Arc::new(StripingRound1 { beta, num_rows });
    let partial_sums = engine.execute(round1, inputs);

    // Transform HashMap<((i, s), sum)> into Vec for Round 2 ingestion
    let round2_inputs: Vec<((usize, usize), f64)> = partial_sums.into_iter().collect();

    // Round 2: Sum partial results across all stripes for each row
    let round2 = Arc::new(StripingRound2);
    engine.execute(round2, round2_inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::rayon_pool::RayonEngine;
    use crate::engines::sequential::SequentialEngine;
    use crate::engines::thread_pool::ThreadPoolEngine;

    const EPSILON: f64 = 1e-9;

    /// Helper to assert floating-point map equality within EPSILON tolerance.
    fn assert_maps_approx_eq(expected: &HashMap<usize, f64>, actual: &HashMap<usize, f64>) {
        assert_eq!(
            expected.len(),
            actual.len(),
            "Result maps have different number of rows"
        );
        for (row, &exp_val) in expected {
            let act_val = actual
                .get(row)
                .unwrap_or_else(|| panic!("Missing row {} in actual output", row));
            assert!(
                (exp_val - act_val).abs() < EPSILON,
                "Mismatch at row {}: expected {}, got {}",
                row,
                exp_val,
                act_val
            );
        }
    }

    #[test]
    fn test_small_dense_mvm() {
        // Matrix M (2x3):
        // [ 1.0,  2.0,  3.0 ]
        // [ 4.0,  5.0,  6.0 ]
        // Vector v (3x1): [ 10.0, 20.0, 30.0 ]^T
        // Expected y = [ 1*10 + 2*20 + 3*30, 4*10 + 5*20 + 6*30 ]^T = [ 140.0, 320.0 ]^T

        let inputs = vec![
            MvmInput::Matrix { i: 0, j: 0, val: 1.0 },
            MvmInput::Matrix { i: 0, j: 1, val: 2.0 },
            MvmInput::Matrix { i: 0, j: 2, val: 3.0 },
            MvmInput::Matrix { i: 1, j: 0, val: 4.0 },
            MvmInput::Matrix { i: 1, j: 1, val: 5.0 },
            MvmInput::Matrix { i: 1, j: 2, val: 6.0 },
            MvmInput::Vector { j: 0, val: 10.0 },
            MvmInput::Vector { j: 1, val: 20.0 },
            MvmInput::Vector { j: 2, val: 30.0 },
        ];

        let mut expected = HashMap::new();
        expected.insert(0, 140.0);
        expected.insert(1, 320.0);

        let engine = SequentialEngine;
        // Use beta = 2 so columns {0, 1} go to stripe 0, and column {2} goes to stripe 1
        let result = multiply_matrix_vector(&engine, inputs, 2, 2);

        assert_maps_approx_eq(&expected, &result);
    }

    #[test]
    fn test_sparse_matrix_with_zero_rows() {
        // Matrix M (3x4) where row 1 is completely empty (all zeros)
        // M[0, 1] = 2.5, M[2, 3] = -4.0
        // Vector v: v[1] = 4.0, v[3] = 2.0 (v[0] and v[2] are implicitly 0.0)
        // Expected: y[0] = 10.0, y[1] = 0.0, y[2] = -8.0

        let inputs = vec![
            MvmInput::Matrix { i: 0, j: 1, val: 2.5 },
            MvmInput::Matrix { i: 2, j: 3, val: -4.0 },
            MvmInput::Vector { j: 1, val: 4.0 },
            MvmInput::Vector { j: 3, val: 2.0 },
        ];

        let mut expected = HashMap::new();
        expected.insert(0, 10.0);
        expected.insert(1, 0.0);
        expected.insert(2, -8.0);

        let engine = SequentialEngine;
        let result = multiply_matrix_vector(&engine, inputs, 3, 2);

        assert_maps_approx_eq(&expected, &result);
    }

    #[test]
    fn test_consistency_across_all_engines() {
        let num_rows = 80;
        let num_cols = 80;
        let beta = 15; // Creates ceil(80 / 15) = 6 stripes

        let mut inputs = Vec::new();
        let mut expected = HashMap::new();

        // Generate deterministic matrix and vector
        let vector: Vec<f64> = (0..num_cols).map(|j| (j as f64) * 0.5 + 1.0).collect();
        for (j, &val) in vector.iter().enumerate() {
            inputs.push(MvmInput::Vector { j, val });
        }

        for i in 0..num_rows {
            let mut row_sum = 0.0;
            for j in 0..num_cols {
                // Make ~50% of elements non-zero
                if (i + j) % 2 == 0 {
                    let val = ((i * 7 + j * 13) % 10) as f64 - 4.5;
                    inputs.push(MvmInput::Matrix { i, j, val });
                    row_sum += val * vector[j];
                }
            }
            expected.insert(i, row_sum);
        }

        let seq_engine = SequentialEngine;
        let pool_engine = ThreadPoolEngine::new(4);
        let rayon_engine = RayonEngine;

        let seq_res = multiply_matrix_vector(&seq_engine, inputs.clone(), num_rows, beta);
        let pool_res = multiply_matrix_vector(&pool_engine, inputs.clone(), num_rows, beta);
        let rayon_res = multiply_matrix_vector(&rayon_engine, inputs, num_rows, beta);

        assert_maps_approx_eq(&expected, &seq_res);
        assert_maps_approx_eq(&expected, &pool_res);
        assert_maps_approx_eq(&expected, &rayon_res);
    }

    #[test]
    #[should_panic(expected = "Stripe width beta must be greater than 0")]
    fn test_zero_beta_panics() {
        let engine = SequentialEngine;
        multiply_matrix_vector(&engine, vec![], 5, 0);
    }
}
