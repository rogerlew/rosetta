//! Native array operations for the Python compatibility layer.
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray2,
    ndarray::{Array2, Array3},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rosetta_soil::{Model, Prediction, REPLICAS, Summary};
use std::sync::LazyLock;

// Python historically computes even invalid rows' moments from a constant
// ensemble. Keep this convention at the boundary, including rounding effects.
const INVALID: [f64; 5] = [-9.9; 5];
static INVALID_SUMMARY: LazyLock<Summary> =
    LazyLock::new(|| Summary::from_replicas(&[INVALID; REPLICAS]));

fn inputs(number: usize, data: PyReadonlyArray2<'_, f64>) -> PyResult<(Model, Array2<f64>)> {
    let model = match number {
        2 => Model::H2,
        3 => Model::H3,
        4 => Model::H4,
        5 => Model::H5,
        _ => return Err(PyValueError::new_err("model_no must be 2, 3, 4 or 5")),
    };
    let view = data.as_array();
    if view.ncols() != number + 1 {
        return Err(PyValueError::new_err(format!(
            "H{number} expects {} columns",
            number + 1
        )));
    }
    // Own the data before releasing the GIL, including for strided NumPy views.
    Ok((model, view.as_standard_layout().into_owned()))
}

#[pyfunction]
fn predict<'py>(
    py: Python<'py>,
    number: usize,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (model, samples) = inputs(number, data)?;
    let result = py.detach(|| {
        let rows: Vec<_> = samples
            .as_slice()
            .unwrap()
            .chunks_exact(number + 1)
            .collect();
        let predictions = model.predict_batch(&rows);
        let mut result = Array2::zeros((7, rows.len()));
        for (mut column, prediction) in result.columns_mut().into_iter().zip(predictions) {
            let p = prediction.unwrap_or_else(|_| Prediction::from_mean(INVALID_SUMMARY.mean));
            for (cell, value) in column
                .iter_mut()
                .zip([p.theta_r, p.theta_s, p.alpha, p.npar, p.ks, p.wp, p.fc])
            {
                *cell = value;
            }
        }
        result
    });
    Ok(result.into_pyarray(py))
}

#[pyfunction]
fn summary<'py>(
    py: Python<'py>,
    number: usize,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (model, samples) = inputs(number, data)?;
    let results: Vec<_> = py.detach(|| {
        samples
            .as_slice()
            .unwrap()
            .chunks_exact(number + 1)
            .map(|row| model.summary(row))
            .collect()
    });
    let n = results.len();
    let get = |i: usize| results[i].as_ref().unwrap_or_else(|_| &INVALID_SUMMARY);
    let out = PyDict::new(py);
    for (name, values) in [
        (
            "sum_res_mean",
            Array2::from_shape_fn((5, n), |(j, i)| get(i).mean[j]),
        ),
        (
            "sum_res_std",
            Array2::from_shape_fn((5, n), |(j, i)| get(i).std[j]),
        ),
        (
            "sum_res_skew",
            Array2::from_shape_fn((5, n), |(j, i)| get(i).skew[j]),
        ),
        (
            "sum_res_kurt",
            Array2::from_shape_fn((5, n), |(j, i)| get(i).kurtosis_excess[j]),
        ),
    ] {
        out.set_item(name, values.into_pyarray(py))?;
    }
    let cov = Array3::from_shape_fn((5, 5, n), |(j, k, i)| get(i).cov[j][k]);
    let valid = Array2::from_shape_fn((5, n), |(_, i)| results[i].is_ok());
    out.set_item("sum_res_cov", cov.into_pyarray(py))?;
    out.set_item("sum_res_bool", valid.into_pyarray(py))?;
    Ok(out)
}

#[pyfunction]
fn replicas<'py>(
    py: Python<'py>,
    number: usize,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (model, samples) = inputs(number, data)?;
    let (raw, valid) = py.detach(|| {
        let mut raw = Array3::from_elem((samples.nrows(), REPLICAS, 5), INVALID[0]);
        let mut valid = Vec::with_capacity(samples.nrows());
        for (mut dest, row) in raw.outer_iter_mut().zip(samples.outer_iter()) {
            let result = model.replicas(row.as_slice().unwrap());
            valid.push(result.is_ok());
            if let Ok(values) = result {
                dest.as_slice_mut()
                    .unwrap()
                    .copy_from_slice(values.as_flattened());
            }
        }
        (raw.permuted_axes([1, 2, 0]), valid)
    });
    let out = PyDict::new(py);
    out.set_item("res", [raw.into_pyarray(py)])?;
    out.set_item("data_bool", [valid.into_pyarray(py)])?;
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(predict, m)?)?;
    m.add_function(wrap_pyfunction!(summary, m)?)?;
    m.add_function(wrap_pyfunction!(replicas, m)?)?;
    Ok(())
}
