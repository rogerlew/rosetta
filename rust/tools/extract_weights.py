"""Rebuild the versioned H2–H5 payloads from this checkout's reference database."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ann import PTF_Model
from db import DB

MODELS = ROOT / "rust/models"
SOURCE = "db/rosetta.duckdb"
INPUTS = ["sand", "silt", "clay", "bd", "th33", "th1500"]
OUTPUTS = ["theta_r", "theta_s", "alpha", "npar", "ks"]


def check(actual, expected):
    if actual != expected:
        raise ValueError(f"Unexpected model data: {actual!r} != {expected!r}")


def extract(db, number, manifest):
    (model,) = PTF_Model(number, db, streaming=True).ann_models
    width = number + 1
    check(model.model_id, number)
    check(model.nmodel, 1000)
    inputs, outputs = model.PS_data_in, model.PS_data_out
    check([s.decode() for s in inputs.var_names], INPUTS[:width])
    check([s.decode() for s in outputs.var_names], OUTPUTS)

    # Store the actual mapminmax and unscaling coefficients before the networks.
    scales = {}
    payload = bytearray()
    for obj, fields in [(inputs, ["data_min", "data_max", "xmin", "gain", "ymin"]),
                        (outputs, ["scs", "sco"])]:
        for field in fields:
            values = getattr(obj, field).ravel().astype("<f8")
            scales[field] = values.tolist()
            payload.extend(values.tobytes())

    cursor = db.get_cursor()
    rows = cursor.execute(model._ann_query() + " ORDER BY A.seq").fetchall()
    hashes = []
    for seq, row in enumerate(rows, 1):
        ann = model._ann_from_row(row)
        check(row[1], seq)
        check(ann._hash_id, row[0])
        check(ann.model, number)
        check(ann.cnf.tolist(), [seq, width, 2, 6, 0, 5])
        check(ann.transfer_names, ["tansig", "logsig"])
        hashes.append(row[0].decode())
        for layer, shape in enumerate([(6, width), (5, 6)]):
            check(ann.w[layer].shape, shape)
            check(ann.b[layer].shape, (shape[0], 1))
            for array in (ann.w[layer], ann.b[layer]):
                if not np.isfinite(array).all():
                    raise ValueError(f"Non-finite weight in H{number}, replica {seq}")
                payload.extend(array.astype("<f8").tobytes(order="C"))

    check(len(set(hashes)), 1000)
    check(hashes, manifest.setdefault("replica_hashes_by_seq_from_1", hashes))
    filename = f"h{number}.bin"
    (MODELS / filename).write_bytes(payload)
    manifest["models"][filename] = {
        "model_id": number, "inputs": INPUTS[:width], "scales": scales,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main():
    sources = [SOURCE, "ann.py", "db.py", "rosetta.py"]
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *sources], cwd=ROOT, check=True)
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", *sources], cwd=ROOT, text=True
    ).strip()
    manifest = {
        "format_version": 1,
        "source": SOURCE,
        "source_revision": revision,
        "source_sha256": hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
        "license": "GPL-2.0-or-later (see LICENSE)",
        "encoding": "little-endian f64, row-major",
        "header": ["data_min", "data_max", "xmin", "gain", "ymin", "scs", "sco"],
        "replica": ["hidden_weights", "hidden_bias", "output_weights", "output_bias"],
        "layers": [[6, "tansig"], [5, "logsig"]],
        "outputs": OUTPUTS,
        "log10_outputs": OUTPUTS[2:],
        "models": {},
    }
    with DB(database_path=ROOT / SOURCE) as db:
        for number in range(2, 6):
            extract(db, number, manifest)
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
