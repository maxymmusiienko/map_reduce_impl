//! Relational Selection ($\sigma_P(R)$) implemented over the MapReduce paradigm.
//!
//! This module provides a parallel filtering operator for tabular data represented as
//! rows of dynamically typed [`DbValue`] cells.
//!
//! # Algorithm Overview
//! 1. **Map Phase:** Evaluates a [`Predicate`] against a target column (`column_idx`)
//!    for each incoming [`Row`]. Matching rows are emitted as `(row, ())` pairs,
//!    utilizing zero-sized unit values to avoid redundant heap allocations.
//! 2. **Shuffle Phase:** Groups identical rows by key, naturally deduplicating
//!    entries under relational set semantics.
//! 3. **Reduce Phase:** Emits each unique matching row.

use std::sync::Arc;

use crate::core::traits::{MapReduceEngine, MapReduceTask};

/// Represents a single database tuple (row) as an ordered sequence of column values.
pub type Row = Vec<DbValue>;

/// Dynamically typed cell value supporting primitive database types.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DbValue {
    /// Represents a SQL `NULL` value.
    Null,
    /// Boolean flag (`true` or `false`).
    Bool(bool),
    /// 64-bit signed integer.
    Int(i64),
    /// UTF-8 encoded string.
    Text(String),
    /// Arbitrary binary blob.
    Bytes(Vec<u8>),
}

/// Filter condition evaluated against a specific column cell during the Map phase.
#[derive(Debug, Clone)]
pub enum Predicate {
    /// Matches [`DbValue::Int`] strictly less than the specified threshold.
    LessThan(i64),
    /// Matches [`DbValue::Int`] strictly greater than the specified threshold.
    GreaterThan(i64),
    /// Matches any [`DbValue`] structurally equal to the target value.
    Equals(DbValue),
    /// Matches any [`DbValue`] other than [`DbValue::Null`].
    IsNotNull,
}

impl Predicate {
    /// Evaluates the predicate against a single cell value.
    ///
    /// Type mismatches (e.g., evaluating `LessThan` against [`DbValue::Text`] or
    /// [`DbValue::Null`]) safely evaluate to `false`.
    pub fn matches(&self, value: &DbValue) -> bool {
        match (self, value) {
            (Predicate::LessThan(max), DbValue::Int(v)) => v < max,
            (Predicate::GreaterThan(min), DbValue::Int(v)) => v > min,
            (Predicate::Equals(target), val) => val == target,
            (Predicate::IsNotNull, DbValue::Null) => false,
            (Predicate::IsNotNull, _) => true,
            _ => false,
        }
    }
}

/// MapReduce task executing relational selection $\sigma_{\text{predicate}}(R)$ on a target column.
pub struct SelectionMapReduce {
    /// Zero-based index of the column to evaluate.
    pub column_idx: usize,
    /// Filtering condition applied to the target column.
    pub predicate: Predicate,
}

impl MapReduceTask for SelectionMapReduce {
    type Input = Row;
    /// Zero-sized type (`0` bytes) used as payload since no aggregation is required.
    type IntermediateValue = ();
    /// The entire row acts as the key to preserve tuple integrity and enable set deduplication.
    type IntermediateKey = Row;
    type Output = Row;

    fn map(&self, row: Self::Input) -> Vec<(Self::IntermediateKey, Self::IntermediateValue)> {
        let is_match = row
            .get(self.column_idx)
            .map(|val| self.predicate.matches(val))
            .unwrap_or(false);

        if is_match {
            vec![(row, ())]
        } else {
            vec![]
        }
    }

    fn reduce(
        &self,
        key: &Self::IntermediateKey,
        _values: &[Self::IntermediateValue],
    ) -> Self::Output {
        key.clone()
    }
}

/// Convenience helper executing relational selection across any [`MapReduceEngine`].
///
/// # Arguments
/// * `engine` - Execution backend (`SequentialEngine`, `ThreadPoolEngine`, or `RayonEngine`).
/// * `rows` - Input table rows to filter.
/// * `column_idx` - Zero-based column index targeted by `predicate`.
/// * `predicate` - Filtering condition applied to each row.
///
/// # Returns
/// A [`Vec<Row>`] containing all unique rows satisfying the predicate.
pub fn select_rows<E: MapReduceEngine>(
    engine: &E,
    rows: Vec<Row>,
    column_idx: usize,
    predicate: Predicate,
) -> Vec<Row> {
    let task = Arc::new(SelectionMapReduce {
        column_idx,
        predicate,
    });
    engine.execute(task, rows).into_keys().collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use super::*;
    use crate::engines::rayon_pool::RayonEngine;
    use crate::engines::sequential::SequentialEngine;
    use crate::engines::thread_pool::ThreadPoolEngine;

    fn sample_table() -> Vec<Row> {
        vec![
            vec![DbValue::Int(1), DbValue::Text("Alice".into()), DbValue::Int(450)],
            vec![DbValue::Int(2), DbValue::Text("Bob".into()), DbValue::Int(700)],
            vec![DbValue::Int(3), DbValue::Text("Charlie".into()), DbValue::Int(300)],
            vec![DbValue::Int(4), DbValue::Text("Diana".into()), DbValue::Null],
            vec![DbValue::Int(5), DbValue::Text("Eve".into()), DbValue::Text("invalid".into())],
        ]
    }

    #[test]
    fn test_less_than_selection_and_type_safety() {
        let engine = SequentialEngine;
        let rows = sample_table();

        // Filter column 2 (salary/score) < 500.
        // Rows with Null or Text in column 2 must be safely ignored without panicking.
        let filtered = select_rows(&engine, rows, 2, Predicate::LessThan(500));

        let actual_set: HashSet<Row> = filtered.into_iter().collect();
        let expected_set: HashSet<Row> = [
            vec![DbValue::Int(1), DbValue::Text("Alice".into()), DbValue::Int(450)],
            vec![DbValue::Int(3), DbValue::Text("Charlie".into()), DbValue::Int(300)],
        ]
            .into_iter()
            .collect();

        assert_eq!(actual_set, expected_set);
    }

    #[test]
    fn test_set_deduplication() {
        let engine = SequentialEngine;
        let duplicate_row = vec![DbValue::Int(10), DbValue::Bool(true)];
        let rows = vec![
            duplicate_row.clone(),
            duplicate_row.clone(),
            duplicate_row.clone(),
        ];

        let filtered = select_rows(&engine, rows, 1, Predicate::Equals(DbValue::Bool(true)));

        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0], duplicate_row);
    }

    #[test]
    fn test_out_of_bounds_column_index() {
        let engine = SequentialEngine;
        let rows = sample_table();

        // Column index 99 does not exist; should safely return empty result
        let filtered = select_rows(&engine, rows, 99, Predicate::IsNotNull);
        assert!(filtered.is_empty());
    }

    #[test]
    fn test_consistency_across_all_engines() {
        let num_rows = 5_000;
        let rows: Vec<Row> = (0..num_rows)
            .map(|i| {
                vec![
                    DbValue::Int(i),
                    DbValue::Text(format!("user_{}", i % 50)),
                    DbValue::Int((i * 17) % 1000),
                ]
            })
            .collect();

        let seq_engine = SequentialEngine;
        let pool_engine = ThreadPoolEngine::new(4);
        let rayon_engine = RayonEngine;

        let predicate = Predicate::GreaterThan(750);

        let seq_res: HashSet<Row> =
            select_rows(&seq_engine, rows.clone(), 2, predicate.clone())
                .into_iter()
                .collect();
        let pool_res: HashSet<Row> =
            select_rows(&pool_engine, rows.clone(), 2, predicate.clone())
                .into_iter()
                .collect();
        let rayon_res: HashSet<Row> =
            select_rows(&rayon_engine, rows, 2, predicate)
                .into_iter()
                .collect();

        assert!(!seq_res.is_empty());
        assert_eq!(seq_res, pool_res);
        assert_eq!(seq_res, rayon_res);
    }
}
