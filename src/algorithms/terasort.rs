use rand::Rng;
use crate::core::traits::MapReduceTask;

#[derive(Clone, Debug, Copy)]
enum IntermediateElement {
    Pivot(usize),
    Object(usize)
}

impl IntermediateElement {
    fn value(&self) -> usize {
        match self {
            IntermediateElement::Pivot(i) => *i,
            IntermediateElement::Object(i) => *i
        }
    }
}

struct TeraSortRound1 {
    p: usize,
    n: usize,
}

impl MapReduceTask for TeraSortRound1 {
    type Input = (usize, usize);
    type IntermediateValue = IntermediateElement;
    type IntermediateKey = usize;
    type Output = Vec<(usize, usize)>;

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

    fn reduce(
        &self,
        _key: &Self::IntermediateKey,
        values: &[Self::IntermediateValue],
    ) -> Self::Output {
        let mut objects = Vec::new();
        let mut pivots = Vec::new();

        for elem in values {
            match elem {
                IntermediateElement::Object(s) => objects.push(*s),
                IntermediateElement::Pivot(s) => pivots.push(*s),
            }
        }pivots.sort_unstable();

        objects
            .into_iter()
            .map(|s| {
                let i = pivots.partition_point(|&pivot| pivot < s);
                (i, s)
            })
            .collect()
    }
}
