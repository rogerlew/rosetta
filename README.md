# Rosetta version 3-alpha (3a) 

Pedotransfer functions by Schaap et al., 2001 and Zhang and Schaap, 2016.

Rosetta predicts van Genuchten soil water retention curve parameters utilizing a
weighted recalibration of the Rosetta pedotransfer model with improved estimates of hydraulic parameter 
distributions and summary statistics (Rosetta3). Journal of Hydrology.

This version of Rosetta has been refactored by Roger Lew (2021) for use as a Python3 package under GNU GPL V2.

This version of Rosetta has been refactored by Roger Lew and OpenAI Codex (gpt-5-codex high) to use duckdb as replacement for sqlite

For more information regrading Rosetta see https://cals.arizona.edu/research/rosetta/


## Rust and PyO3

The [Rust implementation](rust/README.md) uses the package name `rosetta-ptf`
on crates.io and PyPI. Both Rust and Python use `rosetta_ptf` in code.
Both packages embed the trained H2–H5 ensembles. The Python implementation
described below remains the reference and supports the older 102–105 models.

Install the [PyPI package](https://pypi.org/project/rosetta-ptf/) with
`python -m pip install rosetta-ptf`, then use `from rosetta_ptf import Rosetta3`.

## Storage Backend

Rosetta now ships with a DuckDB-backed metadata store (`db/rosetta.duckdb`) replacing the legacy SQLite database. The
switch eliminates the write-lock contention that arose whenever multiple jobs hit the SQLite file on shared HPC
filesystems. SQLite hands each connection a shared lock for reads but escalates to `RESERVED` as soon as one writer
appears; on NFS, Lustre, or GPFS a single long transaction can stall every reader with `database is locked` errors. DuckDB
keeps those reads lock-free, and Rosetta opens the database in read-only mode by default. 

`sqlite` contains the original database

`db` is the new database extracted from sqlite

You can rebuild the bundled dataset with the helper scripts under `_migration/`:

```bash
# Export each SQLite table to Parquet (one-off migration step)
python _migration/dump_sqlite_to_parquet.py

# Create or refresh the DuckDB file from those Parquet tables
python _migration/create_duckdb.py --replace
```

## Installation

Easiest method of installation is to clone to your dist-packages folder.


e.g. homebrew Python install on MacOS
```bash
% cd /opt/homebrew/lib/python3.9/site-packages/rosetta/
% git clone https://github.com/rogerlew/rosetta
% cd ~
```

## Rosetta can be used from Python
```python
> from rosetta import Rosetta
> import numpy as np
> ros = Rosetta(model_no=3, debug=False)
> data = np.array([[35.0, 50.0, 15.0, 0.2]]) # sand, silt, clay, bulk density
> ros.predict(data)
{'theta_r': array([0.14238712]), 
 'theta_s': array([0.7368426]), 
 'alpha': array([0.00368141]), 
 'npar': array([1.44084392]), 
 'ks': array([1047.97575913])}
```

`data` should be a np.array with shape of nsamp, ninput. The ninput parameters should coorespond to the model.

The `model_no` parameter specifies the Rosetta model.


| model_no | Model Name | Input Parameters |
|----------|------------|------------------|
| 2 | NEW SSC | sand, silt, clay |
| 3 | NEW SSC BD | sand, silt, clay, bulk density |
| 4 | NEW SSC BD TH33 | sand, silt, clay, bulk density, theta at 33 kPa |
| 5 | NEW SSC BD TH33 TH1500 | (sand, silt, clay, bulk density, theta at 33 kPa and 1500 kPa |
| 102 | OLD SSC | sand, silt, clay |
| 103 | OLD SSC BD | sand, silt, clay, bulk density |
| 104 | OLD SSC BD TH33 | sand, silt, clay, bulk density, theta at 33 kPa |
| 105 | OLD SSC BD TH33 TH1500 | sand, silt, clay, bulk density, theta at 33 kPa and 1500 kPa |

The expected units are:<br/>
SSC in weight %<br/>
BD in g/cm3<br/>
TH33 and T1500 as cm3/cm3<br/>

## Twarakavi et al., (2009) Wilting Point and Field Capacity Estimates
```python
>>> ros.predict(data, calc_wilting_point=True, calc_field_capacity=True)
{'theta_r': array([0.14238712]), 
 'theta_s': array([0.7368426]), 
 'alpha': array([0.00368141]), 
 'npar': array([1.44084392]), 
 'ks': array([1047.97575913]), 
 'wp': array([0.2437112]), 
 'fc': array([0.34023513])}
```

## Rosetta3 and Rosetta2 classes

The `Rosetta` class is intended to be backwards compatible with the original library. A more pythonic interface is provided by `Rosetta3()` (`Rosetta(model_no=3)` (also `Rosetta2`, `Rosetta4` and `Rosetta5`). These provide a `.predict_kwargs()` method that accepts parameters as arguments and return scalars. By default these will also estimate wilting point and field capacity.

Rosetta2 and Rosetta3 use streaming prediction by default. Streaming evaluates
one serialized ANN replica at a time and retains only summary accumulators, so
normal predictions do not keep all replicas in memory. The generic `Rosetta`
class and Rosetta4/Rosetta5 retain their resident compatibility default; pass
`streaming=True` to opt those classes into streaming. Pass `streaming=False`
to any constructor when compatibility with the resident model path is needed.
The replica-level `predict_raw` API is resident-only and must be called with
`streaming=False`.

```python
> from rosetta import Rosetta3
> ros = Rosetta3()
> ros.predict_kwargs(sand=35.0, silt=50.0, clay=15.0, bd=0.2)
{'theta_r': 0.14238712, 
 'theta_s': 0.7368426, 
 'alpha': 0.00368141, 
 'npar': 1.44084392, 
 'ks': 1047.97575913,
 'wp': 0.2437112, 
 'fc': 0.34023513}
```

For example, explicit resident mode is available for legacy raw output:

```python
> ros = Rosetta3(streaming=False)
> raw = ros.predict_raw(np.array([[35.0, 50.0, 15.0, 0.2]]), streaming=False)
```

## CLI interface by calling Rosetta as a module
```
%  python3 -m rosetta -h
usage: __main__.py [-h] [--raw] [--calc_wilting_point] [--calc_field_capacity] [-i INPUT] [-o OUTPUT] model_n

Rosetta 3 pedotransfer function CLI.

positional arguments:
  model_n

optional arguments:
  -h, --help            show this help message and exit
  --raw                 get raw data
  --calc_wilting_point  calculate wilting point
  --calc_field_capacity
                        calculate field capacity
  -i INPUT, --input INPUT
                        input from file
  -o OUTPUT, --output OUTPUT
                        store predicted data

% python3 -m rosetta 3 -i test_input_H3w.txt -o test_output_H3w.txt
```

## Tests

Two focused regression suites ship with the package:

- `tests/test_rosetta_regression.py` locks Rosetta2 and Rosetta3 predictions to known baselines so storage changes keep
  numerical behaviour intact.
- `tests/test_performance.py` offers an opt-in microbenchmark (`ROSETTA_RUN_BENCHMARKS=1`) that records init/prediction
  timings, making it easy to track performance across backend updates.
