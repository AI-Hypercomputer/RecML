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

from collections.abc import Callable, Sequence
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


def _validate_optional_positive_int(value: int | None, name: str) -> None:
  """Validates that an optional parameter is a positive non-bool Python int."""
  if value is not None and (
      isinstance(value, bool) or not isinstance(value, int) or value <= 0
  ):
    raise ValueError(
        f"{name} must be a positive integer when provided. Got {value!r}."
    )


def _contract_confusion_rows(
    preds_2d: jax.Array,
    target: jax.Array,
    weights: jax.Array,
    thresholds_arr: jax.Array,
    *,
    is_sparse: bool,
    predictions_size: int,
    sparse_size: int,
    scan_unroll: Callable[[int], int | None],
    eval_thresholds: Callable[
        [Callable[[jax.Array], jax.Array], int], jax.Array
    ],
) -> jax.Array:
  """Computes and contracts confusion-matrix counts for a batch of rows.

  Args:
    preds_2d: Predictions reshaped to `[num_rows, num_classes_per_sample]`.
    target: Dense labels reshapable to `preds_2d.shape` when `is_sparse` is
      `False`, or integer positive-class indices of shape `[..., L]` whose
      leading axes multiply to `num_rows` when `is_sparse` is `True`.
    weights: Sample weights with leading slice axis `K` and `num_rows` trailing
      elements.
    thresholds_arr: 1D float32 array of thresholds of shape `[num_thresholds]`.
    is_sparse: Whether `target` contains sparse positive class indices.
    predictions_size: Full-tensor prediction element count for scan sizing.
    sparse_size: Full-tensor sparse-index element count for scan sizing.
    scan_unroll: Callback returning scan unroll factor or `None` for `jax.vmap`.
    eval_thresholds: Callback evaluating a per-threshold function across
      `thresholds_arr`.

  Returns:
    Float32 array of shape `[K, 4, num_thresholds]` ordered `(tp, tn, fp, fn)`
    along axis 1.
  """
  num_rows, num_classes_per_sample = preds_2d.shape
  k_slices = weights.shape[0]
  num_thresholds = thresholds_arr.shape[0]
  # Keep per-sample counts exact in int32 below ~2^31 - 1 (float32 loses
  # integer precision above 2^24); fall back to float32 to avoid int32 overflow.
  count_dtype = (
      jnp.int32
      if num_classes_per_sample < _MAX_INT32_COUNT_CLASSES
      else jnp.float32
  )

  def _pred_pos_for_threshold(threshold: jax.Array) -> jax.Array:
    return jnp.sum(preds_2d > threshold, axis=1, dtype=count_dtype)

  if is_sparse:
    num_classes = num_classes_per_sample
    idx_int = jnp.asarray(target).reshape(num_rows, target.shape[-1])
    # Widen narrow integer dtypes: JAX weak-int promotion lattice overflows
    # int8/int16 in `sorted_idx < num_classes` when num_classes > 127.
    if idx_int.dtype.itemsize < 4:
      idx_int = idx_int.astype(jnp.int32)
    sorted_idx = jnp.sort(idx_int, axis=1)
    is_new = jnp.concatenate(
        [
            jnp.ones_like(sorted_idx[:, :1], dtype=jnp.bool_),
            sorted_idx[:, 1:] != sorted_idx[:, :-1],
        ],
        axis=1,
    )
    valid_unique_2d = (sorted_idx >= 0) & (sorted_idx < num_classes) & is_new
    safe_idx = jnp.where(valid_unique_2d, sorted_idx, 0)
    pos_preds_2d = jnp.take_along_axis(preds_2d, safe_idx, axis=1)
    pos_counts = jnp.sum(valid_unique_2d, axis=1, dtype=count_dtype)

    def _tp_for_threshold(threshold: jax.Array) -> jax.Array:
      return jnp.sum(
          (pos_preds_2d > threshold) & valid_unique_2d,
          axis=1,
          dtype=count_dtype,
      )

    tp_t = eval_thresholds(_tp_for_threshold, sparse_size)
    pred_pos_t = eval_thresholds(_pred_pos_for_threshold, predictions_size)
  else:
    y_true_2d = jnp.asarray(target, dtype=jnp.bool_).reshape(preds_2d.shape)
    pos_counts = jnp.sum(y_true_2d, axis=1, dtype=count_dtype)

    if scan_unroll(predictions_size) is not None:

      def _dense_tp_for_threshold(threshold: jax.Array) -> jax.Array:
        return jnp.sum(
            (preds_2d > threshold) & y_true_2d, axis=1, dtype=count_dtype
        )

      # Split pred_pos and tp scans so boolean intermediates stay in registers
      # instead of spilling to HBM on large sample counts.
      pred_pos_t = eval_thresholds(_pred_pos_for_threshold, predictions_size)
      tp_t = eval_thresholds(_dense_tp_for_threshold, predictions_size)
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

  weights_2d = jnp.asarray(weights, dtype=jnp.float32).reshape(
      k_slices, num_rows
  )

  all_counts = (
      jnp.stack([tp_t, tn_t, fp_t, fn_t], axis=0)
      .astype(jnp.float32)
      .reshape(4 * num_thresholds, num_rows)
  )
  # Force exact float32 accumulation: TPU MXU default matmul precision uses
  # bfloat16, which truncates integer counts above 256 (2^8).
  return jnp.matmul(
      weights_2d, all_counts.T, precision=jax.lax.Precision.HIGHEST
  ).reshape(k_slices, 4, num_thresholds)


def _contract_compacted(
    preds_2d: jax.Array,
    target_2d: jax.Array,
    weights_flat: jax.Array,
    thresholds_arr: jax.Array,
    *,
    chunk_size: int,
    padded_num_samples: int,
    contract_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
) -> jax.Array:
  """Accumulates confusion-matrix counts over compacted non-zero-weight rows.

  Args:
    preds_2d: Predictions reshaped to `[num_samples, num_classes_per_sample]`.
    target_2d: Dense labels of shape `[num_samples, num_classes_per_sample]` or
      integer positive-class indices of shape `[num_samples, L]`.
    weights_flat: Float32 sample weights reshaped to `[K, num_samples]`, where
      `K` is the number of weight slices.
    thresholds_arr: 1D float32 array of thresholds of shape `[num_thresholds]`.
    chunk_size: Positive integer number of compacted rows per `while_loop`
      chunk.
    padded_num_samples: Sample count padded to a multiple of `chunk_size`
      (fitting in signed `int32`) for fixed-size `jnp.nonzero` gathering.
    contract_fn: Callback taking `(chunk_preds, chunk_target, chunk_weights)`
      for `chunk_size` rows and returning a float32 array of shape `[K, 4,
      num_thresholds]` ordered `(tp, tn, fp, fn)` along axis 1.

  Returns:
    Float32 array of shape `[K, 4, num_thresholds]` ordered `(tp, tn, fp, fn)`
    along axis 1, summed over all compacted chunks.
  """
  k_slices = weights_flat.shape[0]
  num_thresholds = thresholds_arr.shape[0]
  chunk_size_i32 = jnp.int32(chunk_size)
  has_nonzero_weight = jnp.any(weights_flat != 0, axis=0)
  num_nonzero_rows = jnp.sum(has_nonzero_weight, dtype=jnp.int32)
  nonzero_row_indices = jnp.nonzero(
      has_nonzero_weight, size=padded_num_samples, fill_value=0
  )[0].astype(jnp.int32)
  num_chunks = jnp.where(
      num_nonzero_rows > jnp.int32(0),
      (num_nonzero_rows - jnp.int32(1)) // chunk_size_i32 + jnp.int32(1),
      jnp.int32(0),
  )
  offsets = jnp.arange(chunk_size, dtype=jnp.int32)

  def _compact_step(
      carry: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array]:
    chunk_idx, acc = carry
    start = chunk_idx * chunk_size_i32
    chunk_row_indices = jax.lax.dynamic_slice(
        nonzero_row_indices, (start,), (chunk_size,)
    )
    in_range = offsets < num_nonzero_rows - start
    # Mask weights (not counts) via jnp.where so padded row-0 tails with inf or
    # NaN weights contribute exact 0.0 against finite counts.
    chunk_weights = jnp.where(
        in_range[None, :], weights_flat[:, chunk_row_indices], jnp.float32(0.0)
    )
    return chunk_idx + jnp.int32(1), acc + contract_fn(
        preds_2d[chunk_row_indices], target_2d[chunk_row_indices], chunk_weights
    )

  # Propagate varying manual-axis metadata for jax.shard_map(check_vma=True)
  # without reading input values (so NaN/inf entries cannot leak).
  zero = (
      jnp.zeros_like(preds_2d, shape=(), dtype=jnp.float32)
      + jnp.zeros_like(target_2d, shape=(), dtype=jnp.float32)
      + jnp.zeros_like(weights_flat, shape=(), dtype=jnp.float32)
      + jnp.zeros_like(thresholds_arr, shape=(), dtype=jnp.float32)
  )
  init_acc = jnp.broadcast_to(zero, (k_slices, 4, num_thresholds))
  _, contracted = jax.lax.while_loop(
      lambda carry: carry[0] < num_chunks,
      _compact_step,
      (jnp.int32(0), init_acc),
  )
  return contracted


def estimate_confusion_matrix_batched(
    predictions: jax.Array,
    labels: jax.Array | None,
    weights_batch: jax.Array,
    thresholds: Sequence[float] = (0.0,),
    *,
    sparse_positive_indices: jax.Array | None = None,
    threshold_batch_size: int | None = None,
    compact_chunk_size: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Estimates the confusion matrix of binary predictions across weight batches.

  A prediction is classified as positive when `predictions > threshold` (strict
  inequality).

  Args:
    predictions: The predictions of shape [*sample_dims, *class_dims].
    labels: The labels of shape [*sample_dims, *class_dims], where non-zero
      entries indicate positives. Ignored for positive detection when
      `sparse_positive_indices` is provided (only shape equality with
      `predictions` is checked when `labels` is not `None`). May be `None` only
      when `sparse_positive_indices` is provided.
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
      num_classes`) are ignored. When `None`, positives are read from `labels`
      (which must not be `None`).
    threshold_batch_size: Optional positive integer (`>= 1`) chunk size for
      threshold evaluation. Values `>= len(thresholds)` or empty inputs evaluate
      all thresholds in a single `jax.vmap`; smaller explicit values chunk scans
      via `jax.lax.scan` with `min(threshold_batch_size, 10)` thresholds
      unrolled per step. When `None`, scans auto-chunk in 10-way unrolled
      `jax.lax.scan` steps once `elements * len(thresholds) >= 16_000_000` and
      `len(thresholds) > 10` (checked against `predictions.size` for predictions
      scans and `sparse_positive_indices.size` for `tp` on the sparse path), and
      use a single `jax.vmap` otherwise.
    compact_chunk_size: Optional static Python `int` (`>= 1`, excluding `bool`
      and `np.integer`) giving the number of flattened sample rows per compacted
      chunk (`None` disables compaction; mark static under `jax.jit`).
      Compaction activates only when `compact_chunk_size < prod(sample_dims)`,
      the chunk-padded row count fits in signed `int32` (`<= 2**31 - 1`), and
      predictions threshold evaluation uses chunked `jax.lax.scan` (not a single
      `jax.vmap`). When active, the function packs every flattened sample row
      whose `float32` weight is non-zero in any of the `K` slices (keeping
      negative, `inf`, and `NaN` weights) into fixed-size `jax.lax.while_loop`
      chunks; all-zero weight batches inspect weights and execute zero chunks.
      Padded tail entries use row zero as their fill index, and their weights
      are masked to zero before `jax.lax.Precision.HIGHEST` contraction so
      non-finite weights on row zero cannot leak. Outputs match the uncompacted
      path bitwise whenever all per-sample counts and weighted partial sums fit
      exactly in `float32`'s 24-bit significand and exponent range (for example,
      integer weights and counts whose partial sums stay within `[-2**24,
      2**24]`); otherwise chunked summation order can introduce rounding
      differences (for example, decimal fractions, where drift can grow with
      chunk count, or cancellation and overflow with signed weights). When
      `sample_dims` are sharded under automatic SPMD (such as `DataParallel` or
      FSDP), wrap this call in `jax.shard_map` over the batch axes and sum `(tp,
      tn, fp, fn)` with `jax.lax.psum` so compaction stays per-shard; calling
      directly under GSPMD replicates compaction and all-reduces gathered chunks
      each step (or may replicate the operand on TPU). When active,
      differentiating returned counts with respect to `weights_batch` is
      unsupported (`jax.grad` and `jax.vjp` raise `ValueError` through
      `jax.lax.while_loop`, and `jax.jvp` drops tangents on all-zero-weight
      rows; keep counts in `aux` or leave `compact_chunk_size=None`). On TPU,
      prefer a multiple of 8 (such as 64 or 128) to match `T(8, 128)` tiling and
      balance gathered chunk size against at most `compact_chunk_size - 1`
      padded tail rows.

  Returns:
    A tuple of `(tp, tn, fp, fn)` arrays, each of shape `[K, len(thresholds)]`
    and dtype `float32`.

  Raises:
    ValueError: If `predictions.shape != labels.shape` when `labels` is not
      `None`, both `labels` and `sparse_positive_indices` are `None`,
      `weights_batch.ndim < 1` or `weights_batch.ndim > predictions.ndim`,
      `weights_batch.shape[1:]` does not match the leading dimensions of
      `predictions`, `thresholds` is not 1D, `threshold_batch_size` or
      `compact_chunk_size` is not a positive integer, or
      `sparse_positive_indices` is provided with `len(class_dims) != 1`, a
      rank/leading-shape mismatch against `predictions.shape[:-1]`, or a
      non-integer dtype.
  """
  if labels is not None and predictions.shape != labels.shape:
    raise ValueError(
        "Predictions and labels must have the same shape. Got"
        f" {predictions.shape} and {labels.shape} respectively."
    )
  raw_target = (
      sparse_positive_indices if sparse_positive_indices is not None else labels
  )
  if raw_target is None:
    raise ValueError(
        "labels must be provided when sparse_positive_indices is None."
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
  _validate_optional_positive_int(threshold_batch_size, "threshold_batch_size")
  _validate_optional_positive_int(compact_chunk_size, "compact_chunk_size")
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

  # Flatten to 2D (num_samples, num_classes_per_sample) to restore T(8, 128)
  # tiling when a leading sample dimension has size 1.
  preds_2d = predictions.reshape(num_samples, num_classes_per_sample)

  def _scan_unroll(num_elements: int) -> int | None:
    if threshold_batch_size is not None:
      batch_size = threshold_batch_size
    # 10 is the XLA:TPU v5e/v6e Multi-Output Reduction Fusion ceiling and evenly
    # divides 200 and 500.
    elif num_elements * num_thresholds >= _AUTO_CHUNK_MIN_ELEMENTS:
      batch_size = _MAX_SCAN_UNROLL
    else:
      return None
    if num_thresholds > batch_size and num_elements > 0:
      return min(batch_size, _MAX_SCAN_UNROLL)
    return None

  def _eval_thresholds(
      fn: Callable[[jax.Array], jax.Array], num_elements: int
  ) -> jax.Array:
    unroll = _scan_unroll(num_elements)
    if unroll is not None:
      _, counts = jax.lax.scan(
          lambda _, threshold: (None, fn(threshold)),
          None,
          thresholds_arr,
          unroll=unroll,
      )
      return counts
    return jax.vmap(fn)(thresholds_arr)

  is_sparse = sparse_positive_indices is not None
  sparse_size = (
      sparse_positive_indices.size if sparse_positive_indices is not None else 0
  )

  def _contract_rows(
      rows_preds: jax.Array, rows_target: jax.Array, rows_weights: jax.Array
  ) -> jax.Array:
    return _contract_confusion_rows(
        rows_preds,
        rows_target,
        rows_weights,
        thresholds_arr,
        is_sparse=is_sparse,
        predictions_size=predictions.size,
        sparse_size=sparse_size,
        scan_unroll=_scan_unroll,
        eval_thresholds=_eval_thresholds,
    )

  # Pad to a multiple of compact_chunk_size because jax.lax.dynamic_slice clamps
  # overrunning start indices backward instead of padding the trailing chunk.
  padded_num_samples = (
      ((num_samples - 1) // compact_chunk_size + 1) * compact_chunk_size
      if compact_chunk_size is not None and compact_chunk_size < num_samples
      else 0
  )
  if (
      compact_chunk_size is not None
      and compact_chunk_size < num_samples
      and padded_num_samples <= np.iinfo(np.int32).max
      and _scan_unroll(predictions.size) is not None
  ):
    weights_flat = jnp.asarray(weights_batch, dtype=jnp.float32).reshape(
        k_slices, num_samples
    )
    if is_sparse:
      target_2d = jnp.asarray(raw_target).reshape(
          num_samples, raw_target.shape[-1]
      )
    else:
      # Cast non-JAX labels to bool on the host so device conversion does not
      # zero 64-bit (when jax_enable_x64=False) or subnormal float32 positives,
      # while deferring jax.Array casts until active rows are gathered.
      label_dtype = None if isinstance(raw_target, jax.Array) else jnp.bool_
      target_2d = jnp.asarray(raw_target, dtype=label_dtype).reshape(
          num_samples, num_classes_per_sample
      )
    # Lift non-JAX inputs such as NumPy arrays before traced indexing.
    contracted = _contract_compacted(
        jnp.asarray(preds_2d),
        target_2d,
        weights_flat,
        thresholds_arr,
        chunk_size=compact_chunk_size,
        padded_num_samples=padded_num_samples,
        contract_fn=_contract_rows,
    )
  else:
    contracted = _contract_rows(preds_2d, raw_target, weights_batch)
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
