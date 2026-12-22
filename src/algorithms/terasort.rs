use rand::Rng;
use crate::core::traits::MapReduceTask;

#[derive(Clone, Debug)]
enum IntermediateElement {
    Pivot(usize),
    Object(usize)
}
struct TeraSortRound1 {
    p: usize,
    n: usize,
}

impl MapReduceTask for TeraSortRound1 {
    type Input = (usize, usize);
    type IntermediateValue = IntermediateElement;
    type IntermediateKey = usize;
    type Output = (usize, usize);

    fn map(&self, input: Self::Input) -> Vec<(Self::IntermediateKey, Self::IntermediateValue)> {
        let mut rng = rand::rng();
        let alpha = rng.random_range(0.0..1.0);
        let mut out = Vec::with_capacity(if alpha <= self.p as f64 / self.n as f64 {
            self.p + 1
        } else {
            1
        });

        if alpha <= self.p as f64 / self.n as f64 {
            for w in 0..self.p {
                out.push((w, IntermediateElement::Pivot(input.1)));
            }
        }

        out.push((input.0 % self.p, IntermediateElement::Object(input.1)));
        out
    }

    fn reduce(&self, key: &Self::IntermediateKey, values: &[Self::IntermediateValue]) -> Self::Output {
        todo!()
    }
}
