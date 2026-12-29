//! Read format v1 directly from read-only storage. The compiler specializes the
//! inner products for each input width. No weight allocation or unsafe casts.
use crate::{InputError, Model, Output, REPLICAS};

type Word = [u8; 8];

fn read<const N: usize>(words: &mut &[Word]) -> [f64; N] {
    let (head, tail) = words.split_at(N);
    *words = tail;
    std::array::from_fn(|i| f64::from_le_bytes(head[i]))
}

fn layer<const IN: usize, const OUT: usize>(
    words: &mut &[Word],
    inputs: &[f64; IN],
    activation: fn(f64) -> f64,
) -> [f64; OUT] {
    let sums: [f64; OUT] = std::array::from_fn(|_| {
        let weights = read::<IN>(words);
        weights.iter().zip(inputs).map(|(w, x)| w * x).sum()
    });
    let bias = read::<OUT>(words);
    std::array::from_fn(|i| activation(sums[i] + bias[i]))
}

fn evaluate<const N: usize>(
    bytes: &[u8],
    sample: &[f64],
    mut emit: impl FnMut(Output),
) -> Result<(), InputError> {
    let (mut words, remainder) = bytes.as_chunks::<8>();
    assert!(remainder.is_empty());
    let min = read::<N>(&mut words);
    let max = read::<N>(&mut words);
    let xmin = read::<N>(&mut words);
    let gain = read::<N>(&mut words);
    let ymin = read::<N>(&mut words);
    let scale = read::<5>(&mut words);
    let offset = read::<5>(&mut words);
    assert_eq!(words.len(), REPLICAS * (6 * N + 6 + 5 * 6 + 5));

    if sample.len() != N {
        return Err(InputError::Width {
            expected: N,
            actual: sample.len(),
        });
    }
    for (index, &x) in sample.iter().enumerate() {
        if !(min[index]..=max[index]).contains(&x) {
            return Err(InputError::Range { index });
        }
    }
    if !(99.0..=101.0).contains(&(sample[0] + sample[1] + sample[2])) {
        return Err(InputError::TextureSum);
    }
    let inputs: [f64; N] = std::array::from_fn(|i| (sample[i] - xmin[i]) * gain[i] + ymin[i]);
    for _ in 0..REPLICAS {
        let hidden: [f64; 6] = layer(&mut words, &inputs, |x| {
            -1.0 + 2.0 / (1.0 + (-2.0 * x).exp())
        });
        let output: Output = layer(&mut words, &hidden, |x| 1.0 / (1.0 + (-x).exp()));
        emit(std::array::from_fn(|i| output[i] * scale[i] + offset[i]));
    }
    Ok(())
}

impl Model {
    pub(crate) fn evaluate(
        self,
        sample: &[f64],
        emit: impl FnMut(Output),
    ) -> Result<(), InputError> {
        match self {
            Self::H2 => evaluate::<3>(include_bytes!("../models/h2.bin"), sample, emit),
            Self::H3 => evaluate::<4>(include_bytes!("../models/h3.bin"), sample, emit),
            Self::H4 => evaluate::<5>(include_bytes!("../models/h4.bin"), sample, emit),
            Self::H5 => evaluate::<6>(include_bytes!("../models/h5.bin"), sample, emit),
        }
    }
}
