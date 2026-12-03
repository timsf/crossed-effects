import numpy as np
import numpy.typing as npt


IntArr = npt.NDArray[np.integer]
FloatArr = npt.NDArray[np.floating]


def group_sum(labels: IntArr, arr: FloatArr, n_groups: int) -> FloatArr:
    """Row g sums the rows of arr labelled g; a label without rows sums to zero."""

    out = np.zeros((n_groups,) + arr.shape[1:])
    np.add.at(out, labels, arr)
    return out
