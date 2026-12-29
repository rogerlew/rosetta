//! Rosetta3 pedotransfer functions with all four trained ensembles embedded.
//!
//! ```
//! use rosetta_soil::Model;
//! let soil = Model::H3.predict(&[45., 35., 20., 1.45])?;
//! assert!((soil.ks - 14.97508930454535).abs() < 1e-10);
//! # Ok::<(), rosetta_soil::InputError>(())
//! ```
#![forbid(unsafe_code)]
mod network;

use rayon::prelude::*;
use std::{array, fmt};

/// Number of networks per model, in ascending database sequence order.
pub const REPLICAS: usize = 1000;

/// `[θr, θs, log10(α), log10(n), log10(Ks)]`.
pub type Output = [f64; 5];

/// Input columns accumulate in order from H2 through H5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// Sand, silt and clay (mass percentages).
    H2,
    /// H2 plus bulk density (g/cm³).
    H3,
    /// H3 plus water content at 33 kPa (cm³/cm³).
    H4,
    /// H4 plus water content at 1500 kPa (cm³/cm³).
    H5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputError {
    Width {
        expected: usize,
        actual: usize,
    },
    /// Non-finite or out of bounds, with zero-based column index.
    Range {
        index: usize,
    },
    TextureSum,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Width { expected, actual } => {
                write!(f, "expected {expected} inputs, got {actual}")
            }
            Self::Range { index } => write!(f, "input at column {index} outside model range"),
            Self::TextureSum => {
                f.write_str("sand + silt + clay must be between 99 and 101 percent")
            }
        }
    }
}

impl std::error::Error for InputError {}

/// Hydraulic properties in physical units. Water contents are in cm³/cm³.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub theta_r: f64,
    pub theta_s: f64,
    /// Inverse air-entry scale (1/cm).
    pub alpha: f64,
    /// Dimensionless van Genuchten n.
    pub npar: f64,
    /// Saturated hydraulic conductivity (cm/day).
    pub ks: f64,
    /// Wilting point at 15,000 cm suction.
    pub wp: f64,
    /// Field capacity following Twarakavi et al. (2009).
    pub fc: f64,
}

impl Prediction {
    /// Apply inverse log transforms *after* averaging in network output space.
    pub fn from_mean([theta_r, theta_s, log_alpha, log_n, log_ks]: Output) -> Self {
        let alpha = 10_f64.powf(log_alpha);
        let npar = 10_f64.powf(log_n);
        let ks = 10_f64.powf(log_ks);
        let span = theta_s - theta_r;
        let wp = theta_r + span / (1.0 + (alpha * 15000.0).powf(npar)).powf((npar - 1.0) / npar);
        let fc = theta_r + span * npar.powf(-0.60 * (2.0 + ks.log10()));
        Self {
            theta_r,
            theta_s,
            alpha,
            npar,
            ks,
            wp,
            fc,
        }
    }
}

/// Population moments over all replicas in the coordinates of [Output].
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub mean: Output,
    pub std: Output,
    pub cov: [Output; 5],
    pub skew: Output,
    pub kurtosis_excess: Output,
}

impl Summary {
    /// Compute the reference population statistics (ddof = 0).
    pub fn from_replicas(rows: &[Output; REPLICAS]) -> Self {
        let mut sums = [0.0; 5];
        for row in rows {
            add(&mut sums, *row);
        }
        let mean = sums.map(|x| x / REPLICAS as f64);
        let mut cov = [[0.0; 5]; 5];
        for row in rows {
            let delta: Output = array::from_fn(|i| row[i] - mean[i]);
            for i in 0..5 {
                for j in 0..5 {
                    cov[i][j] += delta[i] * delta[j];
                }
            }
        }
        let cov = cov.map(|row| row.map(|x| x / REPLICAS as f64));
        let std = array::from_fn(|i| cov[i][i].sqrt());
        let mut skew = [0.0; 5];
        let mut fourth = [0.0; 5];
        for row in rows {
            for i in 0..5 {
                let z = (row[i] - mean[i]) / std[i];
                skew[i] += z.powi(3);
                fourth[i] += z.powi(4);
            }
        }
        Self {
            mean,
            std,
            cov,
            skew: skew.map(|x| x / REPLICAS as f64),
            kurtosis_excess: fourth.map(|x| x / REPLICAS as f64 - 3.0),
        }
    }
}

fn add(sums: &mut Output, row: Output) {
    for (sum, x) in sums.iter_mut().zip(row) {
        *sum += x;
    }
}

impl Model {
    /// Estimate one sample without retaining individual predictions.
    pub fn predict(self, sample: &[f64]) -> Result<Prediction, InputError> {
        let mut sums = [0.0; 5];
        self.evaluate(sample, |row| add(&mut sums, row))?;
        Ok(Prediction::from_mean(sums.map(|x| x / REPLICAS as f64)))
    }

    /// Predict independent samples in parallel, preserving order and per-row errors.
    pub fn predict_batch<T: AsRef<[f64]> + Sync>(
        self,
        samples: &[T],
    ) -> Vec<Result<Prediction, InputError>> {
        if let [row] = samples {
            return vec![self.predict(row.as_ref())];
        }
        samples
            .par_iter()
            .map(|row| self.predict(row.as_ref()))
            .collect()
    }

    /// All 1,000 network outputs, before inverse log transforms.
    pub fn replicas(self, sample: &[f64]) -> Result<Vec<Output>, InputError> {
        let mut rows = Vec::with_capacity(REPLICAS);
        self.evaluate(sample, |row| rows.push(row))?;
        Ok(rows)
    }

    /// Ensemble statistics for a single sample.
    pub fn summary(self, sample: &[f64]) -> Result<Summary, InputError> {
        let rows = self.replicas(sample)?;
        Ok(Summary::from_replicas(rows.as_slice().try_into().unwrap()))
    }
}
