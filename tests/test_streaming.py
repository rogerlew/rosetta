import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TESTS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rosetta import Rosetta, Rosetta2, Rosetta3  # noqa: E402
from rosetta.ann import PTF_Model  # noqa: E402
from rosetta.db import DB  # noqa: E402
import rosetta.db as db_module  # noqa: E402


class _CursorOnlyDB:
    def __init__(self, db):
        self._db = db

    def get_cursor(self):
        return self._db.get_cursor()


class RosettaStreamingTests(unittest.TestCase):

    def test_cursor_iter_rows_does_not_materialize_rows(self):
        with DB() as db:
            cursor = db.get_cursor()
            cursor.execute('SELECT "seq" FROM "Ann" LIMIT 3')
            rows = cursor.iter_rows()

            self.assertIsNone(cursor._rows)
            first = next(rows)
            self.assertIsInstance(first[0], (int, np.integer))
            self.assertIsNone(cursor._rows)
            self.assertEqual(2, len(list(rows)))
            self.assertIsNone(cursor._rows)
            cursor.close()

    def test_rosetta2_and_rosetta3_default_to_streaming(self):
        for model_class in (Rosetta2, Rosetta3):
            with self.subTest(model_class=model_class.__name__):
                model = model_class()
                self.assertTrue(model.streaming)
                self.assertTrue(model.ptf_model.streaming)
                self.assertTrue(
                    all(ann_model._ann_sequence is None for ann_model in model.ptf_model.ann_models)
                )
                self.assertTrue(all(ann_model.nmodel > 900 for ann_model in model.ptf_model.ann_models))

    def test_generic_rosetta_retains_resident_compatibility_default(self):
        model = Rosetta(model_no=3)

        self.assertFalse(model.streaming)
        self.assertTrue(all(ann_model._ann_sequence for ann_model in model.ptf_model.ann_models))

    def test_resident_mode_accepts_cursor_only_db_compatibility_wrapper(self):
        data = np.array([[45.0], [35.0], [20.0], [1.45]])
        with DB() as db:
            model = PTF_Model(3, _CursorOnlyDB(db), streaming=False)
            result = model.predict(data, summary_data=True, streaming=False)

        self.assertTrue(result['sum_res_bool'].all())

    def test_streaming_override_rejects_cursor_only_db(self):
        data = np.array([[45.0], [35.0], [20.0], [1.45]])
        with DB() as db:
            model = PTF_Model(3, _CursorOnlyDB(db), streaming=False)

        with self.assertRaisesRegex(ValueError, 'requires a DB with database_path'):
            model.predict(data, summary_data=True, streaming=True)

    def test_streaming_matches_resident_summary_for_all_model_generations(self):
        inputs = {
            2: np.array([[45.0, 35.0, 20.0], [40.0, 30.0, 30.0], [40.0, 30.0, 10.0]]).T,
            3: np.array([[45.0, 35.0, 20.0, 1.45], [40.0, 30.0, 30.0, 1.30], [80.0, 20.0, 5.0, 1.45]]).T,
            102: np.array([[90.0, 5.0, 5.0], [40.0, 35.0, 25.0], [40.0, 30.0, 10.0]]).T,
            103: np.array([[90.0, 5.0, 5.0, 1.5], [40.0, 35.0, 25.0, 1.5], [40.0, 30.0, 10.0, 1.5]]).T,
            104: np.array([[90.0, 5.0, 5.0, 1.5, 0.1], [40.0, 35.0, 25.0, 1.5, 0.2], [40.0, 30.0, 10.0, 1.5, 0.1]]).T,
            105: np.array([[90.0, 5.0, 5.0, 1.5, 0.1, 0.05], [40.0, 35.0, 25.0, 1.5, 0.2, 0.05], [40.0, 30.0, 10.0, 1.5, 0.1, 0.05]]).T,
        }

        for model_no, data in inputs.items():
            with self.subTest(model_no=model_no):
                with DB() as db:
                    resident = PTF_Model(model_no, db, streaming=False).predict(
                        data,
                        summary_data=True,
                        streaming=False,
                    )
                with DB() as db:
                    streaming = PTF_Model(model_no, db, streaming=True).predict(
                        data,
                        summary_data=True,
                    )

                self.assertEqual(resident['var_names'], streaming['var_names'])
                valid_columns = np.all(resident['sum_res_bool'], axis=0)
                for key in (
                    'sum_res_mean',
                    'sum_res_std',
                    'sum_res_cov',
                    'sum_res_skew',
                    'sum_res_kurt',
                ):
                    np.testing.assert_allclose(
                        streaming[key][..., valid_columns],
                        resident[key][..., valid_columns],
                        rtol=1e-6,
                        atol=1e-7,
                        equal_nan=True,
                        err_msg=f'{key} mismatch for model {model_no}',
                    )
                np.testing.assert_allclose(
                    streaming['sum_res_mean'][..., ~valid_columns],
                    resident['sum_res_mean'][..., ~valid_columns],
                )
                np.testing.assert_array_equal(streaming['sum_res_bool'], resident['sum_res_bool'])

    def test_predict_raw_requires_explicit_resident_mode(self):
        data = np.array([[45.0, 35.0, 20.0, 1.45]])
        model = Rosetta3()

        with self.assertRaisesRegex(ValueError, 'requires streaming=False'):
            model.predict_raw(data, streaming=True)

        raw = model.predict_raw(data, summary_data=False, streaming=False)
        self.assertGreater(raw['res'][0].shape[0], 900)
        self.assertTrue(model.ptf_model.ann_models[0]._ann_sequence)

    def test_streaming_prediction_does_not_promote_to_resident_models(self):
        model = Rosetta3()
        for _ in range(2):
            result = model.predict_kwargs(45.0, 35.0, 20.0, 1.45)
            self.assertIn('theta_r', result)

        self.assertTrue(all(ann_model._ann_sequence is None for ann_model in model.ptf_model.ann_models))

    def test_predict_can_explicitly_select_resident_compatibility_mode(self):
        model = Rosetta3()
        data = np.array([[45.0, 35.0, 20.0, 1.45]])

        streaming = model.predict(data)
        resident = model.predict(data, streaming=False)

        for key in ('theta_r', 'theta_s', 'alpha', 'npar', 'ks'):
            np.testing.assert_allclose(streaming[key], resident[key], rtol=1e-6, atol=1e-7)
        self.assertTrue(model.ptf_model.ann_models[0]._ann_sequence)

    def test_streaming_ptf_rejects_raw_output(self):
        data = np.array([[45.0], [35.0], [20.0]])
        with DB() as db:
            model = PTF_Model(2, db, streaming=True)
            with self.assertRaisesRegex(ValueError, 'requires streaming=False'):
                model.predict(data, summary_data=False)

    def test_streaming_prediction_closes_db_on_replica_parse_failure(self):
        closed = []

        class TrackingDB:
            def __init__(self, *args, **kwargs):
                self._db = DB(*args, **kwargs)

            def __enter__(self):
                return self._db.__enter__()

            def __exit__(self, exc_type, exc_value, traceback):
                closed.append(True)
                return self._db.__exit__(exc_type, exc_value, traceback)

        with DB() as db:
            model = PTF_Model(2, db, streaming=True).ann_models[0]

        model._ann_from_row = lambda row: (_ for _ in ()).throw(ValueError('malformed ANN'))
        with patch.object(db_module, 'DB', TrackingDB):
            with self.assertRaisesRegex(ValueError, 'malformed ANN'):
                list(model._iter_anns())

        self.assertEqual([True], closed)
        self.assertIsNone(model._ann_sequence)

    def test_empty_sample_input_preserves_summary_shapes(self):
        data = np.empty((4, 0), dtype=float)
        with DB() as db:
            resident = PTF_Model(3, db, streaming=False).predict(
                data,
                summary_data=True,
                streaming=False,
            )
        with DB() as db:
            streaming = PTF_Model(3, db, streaming=True).predict(data, summary_data=True)

        for result in (resident, streaming):
            self.assertEqual((5, 0), result['sum_res_mean'].shape)
            self.assertEqual((5, 0), result['sum_res_bool'].shape)
            self.assertEqual((5, 5, 0), result['sum_res_cov'].shape)
        for key in (
            'sum_res_mean',
            'sum_res_std',
            'sum_res_cov',
            'sum_res_skew',
            'sum_res_kurt',
        ):
            np.testing.assert_allclose(streaming[key], resident[key], equal_nan=True)
        np.testing.assert_array_equal(streaming['sum_res_bool'], resident['sum_res_bool'])

    def test_all_invalid_input_preserves_all_summary_fields(self):
        data = np.array([[40.0], [30.0], [10.0]])
        with DB() as db:
            resident = PTF_Model(2, db, streaming=False).predict(
                data,
                summary_data=True,
                streaming=False,
            )
        with DB() as db:
            streaming = PTF_Model(2, db, streaming=True).predict(data, summary_data=True)

        for key in (
            'sum_res_mean',
            'sum_res_std',
            'sum_res_cov',
            'sum_res_skew',
            'sum_res_kurt',
        ):
            np.testing.assert_allclose(streaming[key], resident[key], equal_nan=True)
        np.testing.assert_array_equal(streaming['sum_res_bool'], resident['sum_res_bool'])


if __name__ == '__main__':
    unittest.main()
