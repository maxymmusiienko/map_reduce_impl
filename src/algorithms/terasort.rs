use crate::core::traits::MapReduceTask;

#[derive(Clone, Debug)]
enum IntermediateElement {
    Pivot(usize),
    Object(usize)
}
struct TeraSortRound1 {
    p: usize,
    N: usize,
}

impl MapReduceTask for TeraSortRound1 {
    type Input = (usize, usize);
    type IntermediateValue = IntermediateElement;
    type IntermediateKey = usize;
    type Output = (usize, usize);

    fn map(&self, input: Self::Input) -> Vec<(Self::IntermediateKey, Self::IntermediateValue)> {
        todo!()
    }

    fn reduce(&self, key: &Self::IntermediateKey, values: &[Self::IntermediateValue]) -> Self::Output {
        todo!()
    }
}
