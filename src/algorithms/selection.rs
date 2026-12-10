use crate::core::traits::MapReduceTask;

pub type Row = Vec<DbValue>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DbValue {
    Null,
    Bool(bool),
    Int(i64),
    Text(String),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone)]
pub enum Predicate {
    LessThan(i64),
    Equals(DbValue),
}

impl Predicate {
    fn matches(&self, value: &DbValue) -> bool {
        match (self, value) {
            (Predicate::LessThan(max), DbValue::Int(v)) => v < max,
            (Predicate::Equals(target), val) => val == target,
            _ => false,
        }
    }
}

pub struct SelectionMapReduce {
    pub column_idx: usize,
    pub predicate: Predicate,
}

impl MapReduceTask for SelectionMapReduce {
    type Input = Row;
    type IntermediateValue = ();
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
