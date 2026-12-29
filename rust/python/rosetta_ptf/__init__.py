"""Rosetta3 estimates from the embedded Rust H2–H5 ensembles."""

import numpy as np

from . import _native

__all__ = ["Rosetta", "Rosetta2", "Rosetta3", "Rosetta4", "Rosetta5"]
_NAMES = ("theta_r", "theta_s", "alpha", "npar", "ks")


class Rosetta:
    """Use model 2, 3, 4 or 5. Input rows follow the original Rosetta order."""

    def __init__(self, model_no):
        if model_no not in (2, 3, 4, 5):
            raise ValueError("model_no must be 2, 3, 4 or 5")
        self.model_no = int(model_no)

    def predict(self, data, calc_wilting_point=False, calc_field_capacity=False):
        """Return one array per property, with optional wp and fc water contents."""
        values = _native.predict(self.model_no, np.asarray(data, dtype=np.float64))
        result = dict(zip(_NAMES, values))
        if calc_wilting_point:
            result["wp"] = values[5]
        if calc_field_capacity:
            result["fc"] = values[6]
        return result

    def predict_raw(self, data, summary_data=True):
        """Return moments or all replicas. Alpha, npar and ks are in log10 space."""
        rows = np.asarray(data, dtype=np.float64)
        if summary_data:
            result = _native.summary(self.model_no, rows)
            result["var_names"] = list(_NAMES)
        else:
            result = _native.replicas(self.model_no, rows)
            result["varout"] = [[name.encode() for name in _NAMES]]
        result.update(nsamp=len(rows), nout=len(_NAMES), nin=rows.shape[1])
        return result

    def _single(self, row, wp, fc):
        return {name: float(values[0]) for name, values in self.predict([row], wp, fc).items()}


class Rosetta2(Rosetta):
    def __init__(self):
        super().__init__(2)

    def predict_kwargs(self, sand, silt, clay, calc_wilting_point=True, calc_field_capacity=True):
        return self._single([sand, silt, clay], calc_wilting_point, calc_field_capacity)


class Rosetta3(Rosetta):
    def __init__(self):
        super().__init__(3)

    def predict_kwargs(self, sand, silt, clay, bd, calc_wilting_point=True, calc_field_capacity=True):
        return self._single([sand, silt, clay, bd], calc_wilting_point, calc_field_capacity)


class Rosetta4(Rosetta):
    def __init__(self):
        super().__init__(4)

    def predict_kwargs(self, sand, silt, clay, bd, th33,
                       calc_wilting_point=True, calc_field_capacity=True):
        return self._single([sand, silt, clay, bd, th33], calc_wilting_point, calc_field_capacity)


class Rosetta5(Rosetta):
    def __init__(self):
        super().__init__(5)

    def predict_kwargs(self, sand, silt, clay, bd, th33, th1500,
                       calc_wilting_point=True, calc_field_capacity=True):
        return self._single([sand, silt, clay, bd, th33, th1500],
                            calc_wilting_point, calc_field_capacity)
