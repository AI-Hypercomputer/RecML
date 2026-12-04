# Copyright 2024 RecML authors <recommendations-ml@google.com>.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Confusion metrics."""

from collections.abc import Sequence
import math
from typing import Any, Self

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from recml.core.metrics import base_metrics

# pylint: disable=redefined-outer-name
EPSILON = 1e-7
_AUTO_CHUNK_MIN_ELEMENTS = 16_000_000
_MAX_SCAN_UNROLL = 10
_MAX_INT32_COUNT_CLASSES = 2_000_000_000


class ConfusionMetric(base_metrics.Metric):
  """Computes the confusion matrix of binary predictions and labels.

  Note: For several confusion metrics, only a subset of true positives, true
  negatives, false positives, and false negatives are required. However, by
  sharing the same computation logic across all metrics, we effectively allow
  XLA to dedup multiple computations of the confusion matrix over the same
  inputs and thresholds during it's optimization passes.
  """

  true_positives: jax.Array
  true_negatives: jax.Array
  false_positives: jax.Array
  false_negatives: jax.Array

  @classmethod
  def from_model_output(
      cls,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None = None,
      *,
      threshold: float | Sequence[float] = 0.5,
      **_,
  ) -> Self:
    if not isinstance(threshold, Sequence):
      threshold = [threshold]

    tp, tn, fp, fn = estimate_confusion_matrix(
        predictions=y_pred,
        labels=y_true,
        weights=weights,
        thresholds=threshold,
    )
    return cls(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
    )

  def merge(self, other: Self) -> Self:
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        true_negatives=self.true_negatives + other.true_negatives,
        false_positives=self.false_positives + other.false_positives,
        false_negatives=self.false_negatives + other.false_negatives,
    )


class Precision(ConfusionMetric):
  """Precision confusion metric."""

  def compute(self) -> float | Sequence[float]:
    precision_ = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_positives
    )
    return _maybe_squeeze(precision_)  # pyrefly: ignore[bad-return]


class Recall(ConfusionMetric):
  """Recall confusion metric."""

  def compute(self) -> float | Sequence[float]:
    recall_ = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_negatives
    )
    return _maybe_squeeze(recall_)  # pyrefly: ignore[bad-return]


class FBeta(ConfusionMetric):
  """FBeta confusion metric."""

  beta: float

  @classmethod
  def from_model_output(
      cls,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None = None,
      *,
      threshold: float | Sequence[float] = 0.5,
      beta: float = 1.0,
      **_,
  ) -> Self:
    if not isinstance(threshold, Sequence):
      threshold = [threshold]

    tp, tn, fp, fn = estimate_confusion_matrix(
        predictions=y_pred,
        labels=y_true,
        weights=weights,
        thresholds=threshold,
    )
    return cls(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        beta=beta,
    )

  def merge(self, other: Self) -> Self:
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        true_negatives=self.true_negatives + other.true_negatives,
        false_positives=self.false_positives + other.false_positives,
        false_negatives=self.false_negatives + other.false_negatives,
        beta=self.beta,
    )

  def compute(self) -> float | Sequence[float]:
    precision_ = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_positives
    )
    recall_ = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_negatives
    )
    return _maybe_squeeze(  # pyrefly: ignore[bad-return]
        _np_divide_no_nan(
            np.multiply(precision_, recall_) * (self.beta + 1.0),
            np.multiply(precision_, self.beta) + recall_,
        )
    )


class AUCPR(ConfusionMetric):
  """Computes the area under the precision-recall curve."""

  @classmethod
  def from_model_output(
      cls,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None = None,
      *,
      from_logits: bool = False,
      num_thresholds: int = 200,
      **_,
  ) -> Self:
    if from_logits:
      y_pred = jax.nn.sigmoid(y_pred)

    tp, tn, fp, fn = estimate_confusion_matrix(
        predictions=y_pred,
        labels=y_true,
        weights=weights,
        thresholds=default_thresholds(num_thresholds),  # pyrefly: ignore[bad-argument-type]
    )
    return cls(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
    )

  def compute(self) -> float:
    """Computes the area under the precision-recall curve.

    Interpolation formula inspired by section 4 of Davis & Goadrich 2006 [1]
    and adapted from Keras's implementation here [2].

    Returns:
      The area under the precision-recall curve.

    References:
      [1] https://pages.cs.wisc.edu/~jdavis/davisgoadrichcamera2.pdf
      [2] keras/src/metrics/confusion_metrics.py
    """

    tp = self.true_positives
    fp = self.false_positives
    fn = self.false_negatives
    num_thresholds = tp.shape[0]

    tp = np.sum(tp, axis=-1) if tp.ndim > 1 else tp
    fp = np.sum(fp, axis=-1) if fp.ndim > 1 else fp
    fn = np.sum(fn, axis=-1) if fn.ndim > 1 else fn

    dtp = tp[: num_thresholds - 1] - tp[1:]

    p = tp + fp
    dp = p[: num_thresholds - 1] - p[1:]
    prec_slope = _np_divide_no_nan(dtp, np.maximum(dp, 0))
    intercept = tp[1:] - np.multiply(prec_slope, p[1:])

    safe_p_ratio = np.where(
        np.logical_and(p[: num_thresholds - 1] > 0, p[1:] > 0),
        _np_divide_no_nan(p[: num_thresholds - 1], np.maximum(p[1:], 0)),
        np.ones_like(p[1:]),
    )

    pr_auc_increment = _np_divide_no_nan(
        prec_slope * (dtp + intercept * np.log(safe_p_ratio)),
        np.maximum(tp[1:] + fn[1:], 0),
    )
    return np.sum(pr_auc_increment)


class AUCROC(AUCPR):
  """Computes the area under the receiver operating characteristic curve."""

  def compute(self) -> float:
    tp_rate = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_negatives
    )
    fp_rate = _np_divide_no_nan(
        self.false_positives, self.false_positives + self.true_negatives
    )
    # We negate the integral because the thresholds are in ascending order.
    return -np.trapezoid(tp_rate, fp_rate)


class PrecisionAtRecall(ConfusionMetric):
  """Computes best precision where recall is >= specified value."""

  recall: float

  @classmethod
  def from_model_output(
      cls,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None = None,
      *,
      num_thresholds: int = 200,
      recall: float = 0.1,
      **_,
  ) -> Self:

    tp, tn, fp, fn = estimate_confusion_matrix(
        predictions=y_pred,
        labels=y_true,
        weights=weights,
        thresholds=default_thresholds(num_thresholds),  # pyrefly: ignore[bad-argument-type]
    )
    return cls(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        recall=recall,
    )

  def merge(self, other: Self) -> Self:
    if self.recall != other.recall:
      raise ValueError(
          "Recalls must be the same to merge PrecisionAtRecall metrics."
      )
    return type(self)(
        true_positives=self.true_positives + other.true_positives,
        true_negatives=self.true_negatives + other.true_negatives,
        false_positives=self.false_positives + other.false_positives,
        false_negatives=self.false_negatives + other.false_negatives,
        recall=self.recall,
    )

  def compute(self) -> float:
    """Computes best precision where recall is >= specified value.

    Returns:
      The precision at recall.

    References:
      [1] keras/src/metrics/confusion_metrics.py
      [2] https://github.com/tensorflow/tensorflow/issues/37256
    """

    recalls = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_negatives
    )
    precisions = _np_divide_no_nan(
        self.true_positives, self.true_positives + self.false_positives
    )
    index = np.argmin(np.abs(recalls - self.recall))
    return precisions[index]


def precision(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    threshold: float | Sequence[float] = 0.5,
    **_,
) -> Precision:
  """Computes precision from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    threshold: A scalar threshold to compute the precision at or optionally a
      sequence of thresholds to compute the precision at. If `y_pred` is log
      probabilities then the threshold must be set to 0.0. Defaults to 0.5.
    **_: Unused keyword arguments.

  Returns:
    A precision metric accumulation.
  """
  return Precision.from_model_output(
      y_true, y_pred, weights, threshold=threshold
  )


def recall(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    threshold: float | Sequence[float] = 0.5,
    **_,
) -> Recall:
  """Computes recall from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    threshold: A scalar threshold to compute the recall at or optionally a
      sequence of thresholds to compute the recall at. If `y_pred` is log
      probabilities then the threshold must be set to 0.0. Defaults to 0.5.
    **_: Unused keyword arguments.

  Returns:
    A recall metric accumulation.
  """
  return Recall.from_model_output(y_true, y_pred, weights, threshold=threshold)


def fbeta_score(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    beta: float,
    threshold: float | Sequence[float] = 0.5,
    **_,
) -> FBeta:
  """Computes the F-beta score from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    beta: The beta parameter of the F-beta score.s
    threshold: A scalar threshold to compute the F-beta score at or optionally a
      sequence of thresholds to compute the F-beta score at. If `y_pred` is log
      probabilities then the threshold must be set to 0.0. Defaults to 0.5.
    **_: Unused keyword arguments.

  Returns:
    A F-beta score metric accumulation.
  """
  return FBeta.from_model_output(
      y_true, y_pred, weights, beta=beta, threshold=threshold
  )


def f1_score(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    threshold: float | Sequence[float] = 0.5,
    **_,
) -> FBeta:
  """Computes the F-1 score from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    threshold: A scalar threshold to compute the F-1 score at or optionally a
      sequence of thresholds to compute the F-1 score at. If `y_pred` is log
      probabilities then the threshold must be set to 0.0. Defaults to 0.5.
    **_: Unused keyword arguments.

  Returns:
    A F-1 score metric accumulation.
  """
  return fbeta_score(y_true, y_pred, weights, threshold=threshold, beta=1.0)


def aucpr(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    from_logits: bool = False,
    num_thresholds: int = 200,
    **_,
) -> AUCPR:
  """Computes the area under the precision-recall curve from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    from_logits: Whether the y_pred are logits instead of probabilities.
      Defaults to False.
    num_thresholds: The number of thresholds to use to estimate the confusion
      matrix.
    **_: Unused keyword arguments.

  Returns:
    A AUC-PR metric accumulation.
  """
  return AUCPR.from_model_output(
      y_true,
      y_pred,
      weights,
      from_logits=from_logits,
      num_thresholds=num_thresholds,
  )


def aucroc(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    from_logits: bool = False,
    num_thresholds: int = 200,
    **_,
) -> AUCROC:
  """Computes the area under the receiver operating characteristic curve.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    from_logits: Whether the y_pred are logits instead of probabilities.
      Defaults to False.
    num_thresholds: The number of thresholds to use to estimate the confusion
      matrix.
    **_: Unused keyword arguments.

  Returns:
    An AUC-ROC metric accumulation.
  """
  return AUCROC.from_model_output(
      y_true,
      y_pred,
      weights,
      from_logits=from_logits,
      num_thresholds=num_thresholds,
  )


def precision_at_recall(
    y_true: jax.Array,
    y_pred: jax.Array,
    weights: jax.Array | None = None,
    *,
    recall: float = 0.1,
    num_thresholds: int = 200,
    **_,
) -> PrecisionAtRecall:
  """Computes best precision where recall is >= specified value from observations.

  Args:
    y_true: The true labels of shape [..., num_classes].
    y_pred: The predicted logits of shape [..., num_classes].
    weights: Optional weights of shape [..., num_classes].
    recall: The recall value to find the corresponding precision.
    num_thresholds: The number of thresholds to use to estimate the confusion
      matrix.
    **_: Unused keyword arguments.

  Returns:
    A precision at recall metric accumulation.
  """
  return PrecisionAtRecall.from_model_output(
      y_true,
      y_pred,
      weights,
      recall=recall,
      num_thresholds=num_thresholds,
  )


def _as_1d_thresholds(thresholds: Sequence[float]) -> jax.Array:
  """Converts `thresholds` to a 1D float32 JAX array."""
  thresholds_arr = jnp.asarray(thresholds, dtype=jnp.float32)
  if thresholds_arr.ndim != 1:
    raise ValueError(
        f"thresholds must be 1D. Got shape {thresholds_arr.shape}."
    )
  return thresholds_arr


def estimate_confusion_matrix_batched(
    predictions: jax.Array,
    labels: jax.Array,
    weights_batch: jax.Array,
    thresholds: Sequence[float] = (0.0,),
    *,
    sparse_positive_indices: jax.Array | None = None,
    threshold_batch_size: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Estimates the confusion matrix of binary predictions across weight batches.

  A prediction is classified as positive when `predictions > threshold` (strict
  inequality).

  Args:
    predictions: The predictions of shape [*sample_dims, *class_dims].
    labels: The labels of shape [*sample_dims, *class_dims], where non-zero
      entries indicate positives. Ignored for positive detection when
      `sparse_positive_indices` is provided (only shape equality with
      `predictions` is checked).
    weights_batch: A batch of `K` sample weight arrays of shape `[K,
      *sample_dims]` with `0 <= len(sample_dims) < predictions.ndim` (so `1 <=
      weights_batch.ndim <= predictions.ndim` and `weights_batch.shape[1:] ==
      predictions.shape[:len(sample_dims)]`).
    thresholds: A 1D sequence of float threshold values.
    sparse_positive_indices: Optional integer indices of positive classes with
      shape `[*sample_dims, L]`, where `L` is the number of positive-index slots
      per sample. Requires an integer dtype and a single trailing class axis
      (`len(class_dims) == 1`, with `num_classes = predictions.shape[-1]`).
      Duplicate IDs along `axis=-1` and out-of-range padding IDs (`< 0` or `>=
      num_classes`) are ignored. When `None`, positives are read from `labels`.
    threshold_batch_size: Optional positive integer (`>= 1`) chunk size for
      threshold evaluation. Values `>= len(thresholds)` (or empty `predictions`)
      evaluate all thresholds in a single `jax.vmap`; smaller explicit values
      chunk `predictions` scans via `jax.lax.scan` with up to
      `min(threshold_batch_size, 10)` thresholds unrolled per step. When `None`,
      `predictions` scans auto-chunk in 10-way unrolled steps once
      `predictions.size * len(thresholds) >= 16_000_000` and `len(thresholds) >
      10`, and use a single `jax.vmap` otherwise. On the sparse path, `tp` is
      evaluated separately over `sparse_positive_indices` and uses `jax.lax.map`
      only when `sparse_positive_indices.size > 0` and either
      `threshold_batch_size < len(thresholds)` (using `threshold_batch_size`) or
      `threshold_batch_size is None` with `sparse_positive_indices.size *
      len(thresholds) >= 16_000_000` and `len(thresholds) > 10` (using batch
      size 10).

  Returns:
    A tuple of `(tp, tn, fp, fn)` arrays, each of shape `[K, len(thresholds)]`
    and dtype `float32`.

  Raises:
    ValueError: If `predictions.shape != labels.shape`, `weights_batch.ndim < 1`
      or `weights_batch.ndim > predictions.ndim`, `weights_batch.shape[1:]` does
      not match the leading dimensions of `predictions`, `thresholds` is not 1D,
      `threshold_batch_size` is not a positive integer, or
      `sparse_positive_indices` is provided with `len(class_dims) != 1`, a
      rank/leading-shape mismatch against `predictions.shape[:-1]`, or a
      non-integer dtype.
  """
  if predictions.shape != labels.shape:
    raise ValueError(
        "Predictions and labels must have the same shape. Got"
        f" {predictions.shape} and {labels.shape} respectively."
    )
  if weights_batch.ndim < 1:
    raise ValueError(
        "weights_batch must have at least 1 dimension. Got"
        f" {weights_batch.ndim}."
    )
  sample_ndims = weights_batch.ndim - 1
  if (
      sample_ndims >= predictions.ndim
      or weights_batch.shape[1:] != predictions.shape[:sample_ndims]
  ):
    raise ValueError(
        "weights_batch sample dimensions do not match predictions. Got "
        f"{weights_batch.shape} and {predictions.shape}."
    )
  thresholds_arr = _as_1d_thresholds(thresholds)
  if threshold_batch_size is not None and (
      isinstance(threshold_batch_size, bool)
      or not isinstance(threshold_batch_size, int)
      or threshold_batch_size <= 0
  ):
    raise ValueError(
        "threshold_batch_size must be a positive integer when provided. Got"
        f" {threshold_batch_size!r}."
    )
  if sparse_positive_indices is not None:
    if sample_ndims != predictions.ndim - 1:
      raise ValueError(
          "sparse_positive_indices requires weights_batch of shape"
          " [K, *predictions.shape[:-1]]. Got"
          f" weights_batch={weights_batch.shape} and"
          f" predictions={predictions.shape}."
      )
    if (
        sparse_positive_indices.ndim != predictions.ndim
        or sparse_positive_indices.shape[:-1] != predictions.shape[:-1]
    ):
      raise ValueError(
          "sparse_positive_indices shape mismatch. Got "
          f"{sparse_positive_indices.shape} and {predictions.shape}."
      )
    if not jnp.issubdtype(sparse_positive_indices.dtype, jnp.integer):
      raise ValueError(
          "sparse_positive_indices must have an integer dtype. Got"
          f" {sparse_positive_indices.dtype}."
      )

  k_slices = weights_batch.shape[0]
  num_samples = math.prod(predictions.shape[:sample_ndims])
  num_classes_per_sample = math.prod(predictions.shape[sample_ndims:])
  num_thresholds = thresholds_arr.shape[0]
  # Keep per-sample counts exact in int32 below ~2^31 - 1 (float32 loses
  # integer precision above 2^24); fall back to float32 to avoid int32 overflow.
  count_dtype = (
      jnp.int32
      if num_classes_per_sample < _MAX_INT32_COUNT_CLASSES
      else jnp.float32
  )

  # Flatten to 2D (num_samples, num_classes_per_sample) to restore T(8, 128)
  # tiling when a leading sample dimension has size 1.
  preds_2d = predictions.reshape(num_samples, num_classes_per_sample)

  def _resolve_batch_size(num_elements: int) -> int | None:
    if threshold_batch_size is not None:
      return threshold_batch_size
    # 10 is the XLA:TPU v5e/v6e Multi-Output Reduction Fusion ceiling and evenly
    # divides 200 and 500.
    if num_elements * num_thresholds >= _AUTO_CHUNK_MIN_ELEMENTS:
      return _MAX_SCAN_UNROLL
    return None

  def _pred_pos_for_threshold(threshold: jax.Array) -> jax.Array:
    return jnp.sum(preds_2d > threshold, axis=1, dtype=count_dtype)

  effective_batch_size = _resolve_batch_size(predictions.size)
  use_scan = (
      effective_batch_size is not None
      and num_thresholds > effective_batch_size
      and predictions.size > 0
  )

  if sparse_positive_indices is not None:
    num_classes = predictions.shape[-1]
    idx_int = jnp.asarray(sparse_positive_indices)
    # Widen narrow integer dtypes: JAX weak-int promotion lattice overflows
    # int8/int16 in `sorted_idx < num_classes` when num_classes > 127.
    if idx_int.dtype.itemsize < 4:
      idx_int = idx_int.astype(jnp.int32)
    sorted_idx = jnp.sort(idx_int, axis=-1)
    is_new = jnp.concatenate(
        [
            jnp.ones_like(sorted_idx[..., :1], dtype=jnp.bool_),
            sorted_idx[..., 1:] != sorted_idx[..., :-1],
        ],
        axis=-1,
    )
    valid_unique = (sorted_idx >= 0) & (sorted_idx < num_classes) & is_new
    safe_idx = jnp.where(valid_unique, sorted_idx, 0)
    pos_preds = jnp.take_along_axis(predictions, safe_idx, axis=-1)
    pos_preds_2d = pos_preds.reshape(
        num_samples, sparse_positive_indices.shape[-1]
    )
    valid_unique_2d = valid_unique.reshape(
        num_samples, sparse_positive_indices.shape[-1]
    )
    pos_counts = jnp.sum(valid_unique_2d, axis=1, dtype=count_dtype)

    def _tp_for_threshold(threshold: jax.Array) -> jax.Array:
      return jnp.sum(
          (pos_preds_2d > threshold) & valid_unique_2d,
          axis=1,
          dtype=count_dtype,
      )

    tp_batch_size = _resolve_batch_size(pos_preds_2d.size)
    if (
        tp_batch_size is not None
        and num_thresholds > tp_batch_size
        and pos_preds_2d.size > 0
    ):
      tp_t = jax.lax.map(
          _tp_for_threshold, thresholds_arr, batch_size=tp_batch_size
      )
    else:
      tp_t = jax.vmap(_tp_for_threshold)(thresholds_arr)

    if use_scan:
      unroll = min(effective_batch_size, _MAX_SCAN_UNROLL)
      _, pred_pos_t = jax.lax.scan(
          lambda _, threshold: (None, _pred_pos_for_threshold(threshold)),
          None,
          thresholds_arr,
          unroll=unroll,
      )
    else:
      pred_pos_t = jax.vmap(_pred_pos_for_threshold)(thresholds_arr)
  else:
    y_true_2d = jnp.asarray(labels, dtype=jnp.bool_).reshape(
        num_samples, num_classes_per_sample
    )
    pos_counts = jnp.sum(y_true_2d, axis=1, dtype=count_dtype)

    if use_scan:

      def _dense_tp_for_threshold(threshold: jax.Array) -> jax.Array:
        return jnp.sum(
            (preds_2d > threshold) & y_true_2d, axis=1, dtype=count_dtype
        )

      unroll = min(effective_batch_size, _MAX_SCAN_UNROLL)
      # Split pred_pos and tp scans so boolean intermediates stay in registers
      # instead of spilling to HBM on large sample counts.
      _, pred_pos_t = jax.lax.scan(
          lambda _, threshold: (None, _pred_pos_for_threshold(threshold)),
          None,
          thresholds_arr,
          unroll=unroll,
      )
      _, tp_t = jax.lax.scan(
          lambda _, threshold: (None, _dense_tp_for_threshold(threshold)),
          None,
          thresholds_arr,
          unroll=unroll,
      )
    else:

      def _count_for_threshold(
          threshold: jax.Array,
      ) -> tuple[jax.Array, jax.Array]:
        y_pred_pos = preds_2d > threshold
        pred_pos = jnp.sum(y_pred_pos, axis=1, dtype=count_dtype)
        tp_sample = jnp.sum(y_pred_pos & y_true_2d, axis=1, dtype=count_dtype)
        return tp_sample, pred_pos

      tp_t, pred_pos_t = jax.vmap(_count_for_threshold)(thresholds_arr)

  fp_t = pred_pos_t - tp_t
  fn_t = pos_counts[None, :] - tp_t
  num_classes_scalar = jnp.asarray(num_classes_per_sample, dtype=count_dtype)
  tn_t = (num_classes_scalar - pos_counts)[None, :] - fp_t
  if count_dtype == jnp.float32:
    tn_t = jnp.maximum(tn_t, 0.0)

  w_flat = jnp.asarray(weights_batch, dtype=jnp.float32).reshape(
      k_slices, num_samples
  )

  all_counts = (
      jnp.stack([tp_t, tn_t, fp_t, fn_t], axis=0)
      .astype(jnp.float32)
      .reshape(4 * num_thresholds, num_samples)
  )
  # Force exact float32 accumulation: TPU MXU default matmul precision uses
  # bfloat16, which truncates integer counts above 256 (2^8).
  contracted = jnp.matmul(
      w_flat, all_counts.T, precision=jax.lax.Precision.HIGHEST
  ).reshape(k_slices, 4, num_thresholds)
  return (
      contracted[:, 0, :],
      contracted[:, 1, :],
      contracted[:, 2, :],
      contracted[:, 3, :],
  )


def estimate_confusion_matrix(
    predictions: jt.Float[jt.Array, "* C"],
    labels: jt.Float[jt.Array, "* C"],
    weights: jt.Float[jt.Array, "* C"] | None = None,
    thresholds: Sequence[float] = (0.0,),
) -> tuple[
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N"],
]:
  """Estimates the confusion matrix of binary predictions and labels.

  Vectorizes threshold evaluation (delegating `weights is None` and lower-rank
  weights when `predictions.ndim > 0` to `estimate_confusion_matrix_batched`,
  which chunks thresholds on large tensors) to avoid inefficiencies in
  `keras.metrics._ConfusionMatrixConditionCount`.

  Args:
    predictions: The predictions of shape [..., num_classes].
    labels: The labels of shape [..., num_classes].
    weights: Optional weights, either `None`, full-rank `[..., num_classes]`, or
      a leading shape prefix broadcastable to `predictions`.
    thresholds: A 1D sequence of float threshold values of len [num_thresholds].

  Returns:
    A tuple of true positives, true negatives, false positives, and false
    negatives, all of shape [num_thresholds] and dtype `float32`.

  Raises:
    ValueError: If `predictions.shape != labels.shape`, `weights` matches
      neither `predictions.shape` nor a leading shape prefix of `predictions`,
      or `thresholds` is not 1D.
  """

  if predictions.shape != labels.shape:
    raise ValueError(
        "Predictions and labels must have the same shape. Got"
        f" {predictions.shape} and {labels.shape} respectively."
    )

  if weights is not None and predictions.ndim != weights.ndim:
    if (
        weights.ndim > predictions.ndim
        or weights.shape != predictions.shape[: weights.ndim]
    ):
      raise ValueError(
          "Weights are not broadcastable to predictions shape. Got the"
          f" following shapes for predictions: {predictions.shape} and weights:"
          f" {weights.shape}."
      )
  elif weights is not None and predictions.shape != weights.shape:
    raise ValueError(
        "Predictions and weights must have the same shape. Got"
        f" {predictions.shape} and {weights.shape} respectively."
    )

  if predictions.ndim > 0 and (
      weights is None or weights.ndim < predictions.ndim
  ):
    weights_batch = (
        jnp.ones((1,), dtype=jnp.float32)
        if weights is None
        else jnp.expand_dims(weights, axis=0)
    )
    tp, tn, fp, fn = estimate_confusion_matrix_batched(
        predictions, labels, weights_batch, thresholds
    )
    return tp[0], tn[0], fp[0], fn[0]

  thresholds_arr = _as_1d_thresholds(thresholds)
  weights = (
      jnp.ones_like(predictions, dtype=jnp.float32)
      if weights is None
      else jnp.asarray(weights, dtype=jnp.float32)
  )

  y_true_pos = jnp.asarray(labels, dtype=jnp.bool_)
  y_true_neg = jnp.logical_not(y_true_pos)

  def _estimate_confusion_matrix(threshold: jt.Scalar) -> tuple[
      jt.Float[jt.Array, "* C"],
      jt.Float[jt.Array, "* C"],
      jt.Float[jt.Array, "* C"],
      jt.Float[jt.Array, "* C"],
  ]:
    y_pred_pos = predictions > threshold
    y_pred_neg = jnp.logical_not(y_pred_pos)

    tp = jnp.logical_and(y_pred_pos, y_true_pos)
    tn = jnp.logical_and(y_pred_neg, y_true_neg)
    fp = jnp.logical_and(y_pred_pos, y_true_neg)
    fn = jnp.logical_and(y_pred_neg, y_true_pos)

    tp = tp * weights
    tn = tn * weights
    fp = fp * weights
    fn = fn * weights

    return jnp.sum(tp), jnp.sum(tn), jnp.sum(fp), jnp.sum(fn)

  return jax.vmap(_estimate_confusion_matrix)(
      thresholds_arr  # pyrefly: ignore[bad-argument-type]
  )


def default_thresholds(num_thresholds: int) -> np.ndarray:
  """Returns the default thresholds for AUC computation."""
  return np.array(
      [-EPSILON]
      + [
          (i + 1) * 1.0 / (num_thresholds - 1)
          for i in range(num_thresholds - 2)
      ]
      + [1.0 + EPSILON]
  )


def _np_divide_no_nan(x: Any, y: Any) -> np.ndarray:
  """Safe division of numpy arrays."""
  return np.where(y == 0, 0.0, x / y)


def _maybe_squeeze(x: Any) -> np.ndarray:
  """Squeezes the array if it has a single element."""
  return x[0] if len(x) == 1 else x
