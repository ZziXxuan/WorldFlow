"""Held-out diagnostics for uncertainty produced by the ego-response model.

The world model is a candidate-ranking aid, not the failure oracle. Calibration
checks whether its predictive intervals are honest enough to support screening;
only a real closed-loop VUT trace can verify a failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RegressionCalibrationReport:
    """Accuracy and interval-coverage diagnostics on unseen VUT transitions."""

    rmse: float
    gaussian_nll: float
    coverage_50: float
    coverage_90: float
    coverage_95: float
    calibration_error: float
    examples: int


def regression_calibration(
    mean: NDArray[np.floating],
    variance: NDArray[np.floating],
    target: NDArray[np.floating],
    mask: NDArray[np.bool_] | None = None,
) -> RegressionCalibrationReport:
    """Evaluate Gaussian predictive intervals without fitting evaluation data.

    Coverage asks how often the held-out target falls inside a nominal interval
    (50%, 90%, or 95%). Large coverage error warns that uncertainty-discounted
    candidate ranking may be overconfident or overly conservative.
    """

    prediction = np.asarray(mean, dtype=np.float64)
    uncertainty = np.asarray(variance, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    if prediction.shape != uncertainty.shape or prediction.shape != truth.shape:
        raise ValueError("mean, variance, and target must have identical shapes")
    if prediction.ndim < 2:
        raise ValueError("regression calibration expects batched trajectory values")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(truth)):
        raise ValueError("prediction and target must be finite")
    if not np.all(np.isfinite(uncertainty)) or np.any(uncertainty < 0):
        raise ValueError("variance must be finite and non-negative")
    valid = np.ones(prediction.shape, dtype=bool)
    if mask is not None:
        point_mask = np.asarray(mask, dtype=bool)
        if point_mask.shape != prediction.shape[:-1]:
            raise ValueError("mask must match all dimensions except trajectory features")
        valid = np.broadcast_to(point_mask[..., None], prediction.shape)
    residual = (truth - prediction)[valid]
    variance_values = np.maximum(uncertainty[valid], 1e-8)
    if not len(residual):
        raise ValueError("calibration mask selects no values")
    standardized = np.abs(residual) / np.sqrt(variance_values)
    nominal = np.asarray([0.50, 0.90, 0.95])
    gaussian_z = np.asarray([0.67448975, 1.64485363, 1.95996398])
    coverage = np.asarray([np.mean(standardized <= value) for value in gaussian_z])
    return RegressionCalibrationReport(
        rmse=float(np.sqrt(np.mean(np.square(residual)))),
        gaussian_nll=float(
            np.mean(
                0.5
                * (
                    np.log(2.0 * np.pi * variance_values)
                    + np.square(residual) / variance_values
                )
            )
        ),
        coverage_50=float(coverage[0]),
        coverage_90=float(coverage[1]),
        coverage_95=float(coverage[2]),
        calibration_error=float(np.mean(np.abs(coverage - nominal))),
        examples=int(len(residual)),
    )
