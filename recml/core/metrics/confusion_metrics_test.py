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
"""Tests for confusion metrics."""

from collections.abc import Callable, Sequence
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from recml.core.metrics import confusion_metrics


_JIT_ESTIMATE_BATCHED = jax.jit(
    confusion_metrics.estimate_confusion_matrix_batched,
    static_argnames=('threshold_batch_size', 'compact_chunk_size'),
)
_COMPACT_PREDS = np.array(
    [
        [
            [0.9, 0.6, 0.4, 0.1],
            [np.nan, np.inf, -np.inf, 0.9],
            [0.2, 0.8, 0.5, 0.9],
        ],
        [
            [0.7, 0.3, 0.1, 0.8],
            [0.4, 0.2, 0.9, 0.6],
            [0.8, 0.4, 0.7, 0.2],
        ],
    ],
    dtype=np.float32,
)
_COMPACT_LABELS = np.array(
    [
        [[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]],
        [[1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0]],
    ],
    dtype=np.float32,
)
_COMPACT_SPARSE_IDS = np.array(
    [
        [[0, 2, 0], [1, 9, -1], [1, 2, 2]],
        [[0, 3, -1], [-1, 4, -1], [0, 1, 2]],
    ],
    dtype=np.int32,
)
_COMPACT_THRESHOLDS = (0.15, 0.35, 0.55, 0.75, 0.95)
_COMPACT_ROW0_TAIL_WEIGHTS = (
    (1.0, 0.0, 0.0, 0.0, -0.5, 0.0),
    (2.0, 0.0, 1.0, 0.0, 0.0, 0.0),
)
_COMPACT_NAN_INF_WEIGHTS = (
    (np.inf, 0.0, 0.0, 0.0, 1.0, 0.0),
    (1.0, 0.0, np.nan, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 2.0, 0.0),
)
_COMPACT_WEIGHT_CASES = (
    ('row0_tail', _COMPACT_ROW0_TAIL_WEIGHTS, 2, 0.0),
    (
        'non_div_trailing',
        ((0.0, 0.0, 0.0, 0.0, 0.0, 1.5), (0.0, 0.0, 0.0, 0.0, 0.0, -0.5)),
        4,
        0.0,
    ),
    (
        'exact_multiple',
        ((0.0, 1.0, 0.0, 0.0, 0.0, 2.0), (0.0, 0.0, 0.0, 0.0, 0.0, -1.0)),
        2,
        0.0,
    ),
    ('all_valid', ((0.1, 0.3, 0.7) * 2, (0.2, 0.6, 0.9) * 2), 4, 1e-6),
    ('all_zero', ((-0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0,) * 6), 2, 0.0),
    ('nan_inf', _COMPACT_NAN_INF_WEIGHTS, 2, 0.0),
)
_COMPACT_TARGET_MODES = (
    dict(testcase_name='dense', labels=_COMPACT_LABELS, sparse_indices=None),
    dict(
        testcase_name='sparse',
        labels=np.zeros_like(_COMPACT_LABELS),
        sparse_indices=_COMPACT_SPARSE_IDS,
    ),
)


def _compact_parity_cases() -> list[dict[str, Any]]:
  cases = []
  for case_name, weights, chunk_size, rtol in _COMPACT_WEIGHT_CASES:
    for mode in _COMPACT_TARGET_MODES:
      cases.append(
          dict(
              testcase_name=f"{case_name}_{mode['testcase_name']}",
              weights=weights,
              chunk_size=chunk_size,
              rtol=rtol,
              labels=mode['labels'],
              sparse_indices=mode['sparse_indices'],
          )
      )
  return cases


class ConfusionMetricsTest(parameterized.TestCase):

  def test_estimate_confusion_matrix_batched(self) -> None:
    predictions = np.array(
        [
            [0.9, 0.2, 0.8, 0.1],
            [0.2, 0.9, 0.7, 0.6],
            [0.1, 0.2, 0.4, 0.3],
            [0.0, 1.0, 0.7, 0.3],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            [0, 1, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    weights_batch = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.5, 0.0, -1.0],
        ],
        dtype=np.float32,
    )

    thresholds = [0.15, 0.5, 0.85, 0.95, 1.0]

    tp_b, tn_b, fp_b, fn_b = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions,
            labels,
            weights_batch,
            thresholds,
            threshold_batch_size=2,
        )
    )

    # Hand-computed literal arrays for weights_batch[0] (all ones)
    expected_tp_0 = np.array([6.0, 3.0, 1.0, 1.0, 0.0])
    expected_tn_0 = np.array([2.0, 5.0, 7.0, 9.0, 9.0])
    expected_fp_0 = np.array([7.0, 4.0, 2.0, 0.0, 0.0])
    expected_fn_0 = np.array([1.0, 4.0, 6.0, 6.0, 7.0])

    np.testing.assert_allclose(tp_b[0], expected_tp_0, rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], expected_tn_0, rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], expected_fp_0, rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], expected_fn_0, rtol=1e-5)

    # Compare with estimate_confusion_matrix called with full-rank weights
    w_0_exp = np.broadcast_to(weights_batch[0][:, None], predictions.shape)
    tp_0_ind, tn_0_ind, fp_0_ind, fn_0_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_0_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[0], tp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], tn_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], fp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], fn_0_ind, rtol=1e-5)

    w_1_exp = np.broadcast_to(weights_batch[1][:, None], predictions.shape)
    tp_1_ind, tn_1_ind, fp_1_ind, fn_1_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_1_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[1], tp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b[1], tn_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b[1], fp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b[1], fn_1_ind, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_sparse(self) -> None:
    predictions = np.array(
        [
            [0.9, 0.2, 0.8, 0.1],
            [0.2, 0.9, 0.7, 0.6],
            [0.1, 0.2, 0.4, 0.3],
            [0.0, 1.0, 0.7, 0.3],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            [0, 1, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    weights_batch = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.5, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    thresholds = [0.15, 0.5, 0.85, 0.95, 1.0]
    sparse_positive_indices = np.array(
        [
            [1, 2, 2, 4],
            [0, -1, 99, -1],
            [-1, 4, -1, -1],
            [0, 1, 2, 3],
        ],
        dtype=np.int32,
    )
    predictions_bf16 = jnp.array(predictions, dtype=jnp.bfloat16)
    tp_b_sp, tn_b_sp, fp_b_sp, fn_b_sp = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions_bf16,
            np.zeros_like(labels),
            weights_batch,
            thresholds,
            sparse_positive_indices=sparse_positive_indices,
            threshold_batch_size=2,
        )
    )
    self.assertEqual(tp_b_sp.dtype, jnp.float32)
    self.assertEqual(tn_b_sp.dtype, jnp.float32)
    self.assertEqual(fp_b_sp.dtype, jnp.float32)
    self.assertEqual(fn_b_sp.dtype, jnp.float32)

    # Hand-computed literal arrays for weights_batch[0] (all ones).
    np.testing.assert_allclose(
        tp_b_sp[0], np.array([6.0, 3.0, 1.0, 1.0, 0.0]), rtol=1e-5
    )
    np.testing.assert_allclose(
        tn_b_sp[0], np.array([2.0, 5.0, 7.0, 9.0, 9.0]), rtol=1e-5
    )
    np.testing.assert_allclose(
        fp_b_sp[0], np.array([7.0, 4.0, 2.0, 0.0, 0.0]), rtol=1e-5
    )
    np.testing.assert_allclose(
        fn_b_sp[0], np.array([1.0, 4.0, 6.0, 6.0, 7.0]), rtol=1e-5
    )

    w_0_exp = np.broadcast_to(weights_batch[0][:, None], predictions_bf16.shape)
    tp_0_ind, tn_0_ind, fp_0_ind, fn_0_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions_bf16, labels, w_0_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b_sp[0], tp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b_sp[0], tn_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b_sp[0], fp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b_sp[0], fn_0_ind, rtol=1e-5)

    w_1_exp = np.broadcast_to(weights_batch[1][:, None], predictions_bf16.shape)
    tp_1_ind, tn_1_ind, fp_1_ind, fn_1_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions_bf16, labels, w_1_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b_sp[1], tp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b_sp[1], tn_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b_sp[1], fp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b_sp[1], fn_1_ind, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_auto_chunking(self) -> None:
    predictions = np.zeros((80_000, 1), dtype=np.float32)
    predictions[0, 0] = 0.9
    predictions[1, 0] = 0.2
    labels = np.zeros((80_000, 1), dtype=np.float32)
    labels[0, 0] = 1.0
    labels[2, 0] = 1.0
    weights_batch = np.ones((2, 80_000), dtype=np.float32)
    weights_batch[1, 1] = 2.5
    thresholds = np.linspace(0.0, 1.0, 200).tolist()
    tp_b, tn_b, fp_b, fn_b = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions,
            labels,
            weights_batch,
            thresholds,
            threshold_batch_size=None,
        )
    )
    w_0_exp = np.broadcast_to(weights_batch[0][:, None], predictions.shape)
    tp_0_ind, tn_0_ind, fp_0_ind, fn_0_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_0_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[0], tp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], tn_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], fp_0_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], fn_0_ind, rtol=1e-5)

    w_1_exp = np.broadcast_to(weights_batch[1][:, None], predictions.shape)
    tp_1_ind, tn_1_ind, fp_1_ind, fn_1_ind = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_1_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[1], tp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(tn_b[1], tn_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fp_b[1], fp_1_ind, rtol=1e-5)
    np.testing.assert_allclose(fn_b[1], fn_1_ind, rtol=1e-5)

    np.testing.assert_allclose(tp_b[1, 0], 1.0, rtol=1e-5)
    np.testing.assert_allclose(tn_b[1, 0], 79997.0, rtol=1e-5)
    np.testing.assert_allclose(fp_b[1, 0], 2.5, rtol=1e-5)
    np.testing.assert_allclose(fn_b[1, 0], 1.0, rtol=1e-5)

    np.testing.assert_allclose(tp_b[1, 100], 1.0, rtol=1e-5)
    np.testing.assert_allclose(tn_b[1, 100], 79999.5, rtol=1e-5)
    np.testing.assert_allclose(fp_b[1, 100], 0.0, rtol=1e-5)
    np.testing.assert_allclose(fn_b[1, 100], 1.0, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_auto_chunking_jaxpr(self) -> None:
    thresholds = tuple(np.linspace(0.0, 1.0, 200).tolist())

    def _trace(num_samples: int, t_tuple: tuple[float, ...]):
      def _fn(
          pred: jax.Array, lbl: jax.Array, weight: jax.Array
      ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return confusion_metrics.estimate_confusion_matrix_batched(
            pred, lbl, weight, t_tuple, threshold_batch_size=None
        )

      jaxpr = jax.make_jaxpr(_fn)(
          jax.ShapeDtypeStruct((num_samples, 1), jnp.float32),
          jax.ShapeDtypeStruct((num_samples, 1), jnp.float32),
          jax.ShapeDtypeStruct((2, num_samples), jnp.float32),
      )
      return {eqn.primitive.name for eqn in jaxpr.eqns}, jaxpr.eqns

    prims_ge, eqns_ge = _trace(80_000, thresholds)
    self.assertIn('scan', prims_ge)

    prims_lt, _ = _trace(79_999, thresholds)
    self.assertNotIn('scan', prims_lt)

    prims_t10, _ = _trace(2_000_000, thresholds[:10])
    self.assertNotIn('scan', prims_t10)

    dot_eqns = [eqn for eqn in eqns_ge if eqn.primitive.name == 'dot_general']
    self.assertNotEmpty(dot_eqns)
    for eqn in dot_eqns:
      self.assertEqual(
          eqn.params.get('precision'),
          (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
      )

  def test_estimate_confusion_matrix_batched_jit(self) -> None:
    predictions = np.array([[0.9, 0.2], [0.2, 0.9]], dtype=np.float32)
    labels = np.array([[0, 1], [1, 0]], dtype=np.float32)
    weights_batch = np.array([[1.0, 1.0]], dtype=np.float32)
    thresholds = (0.5,)

    @jax.jit
    def _jit_dense(
        pred: jax.Array, label: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred, label, weight, thresholds
      )

    tp_d, tn_d, fp_d, fn_d = _jit_dense(predictions, labels, weights_batch)

    np.testing.assert_allclose(tp_d, np.array([[0.0]]), rtol=1e-5)
    np.testing.assert_allclose(tn_d, np.array([[0.0]]), rtol=1e-5)
    np.testing.assert_allclose(fp_d, np.array([[2.0]]), rtol=1e-5)
    np.testing.assert_allclose(fn_d, np.array([[2.0]]), rtol=1e-5)

    tp_e, tn_e, fp_e, fn_e = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions, labels, weights_batch, thresholds
        )
    )
    np.testing.assert_allclose(tp_d, tp_e, rtol=1e-5)
    np.testing.assert_allclose(tn_d, tn_e, rtol=1e-5)
    np.testing.assert_allclose(fp_d, fp_e, rtol=1e-5)
    np.testing.assert_allclose(fn_d, fn_e, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_jit_sparse(self) -> None:
    predictions = np.array([[0.9, 0.2], [0.2, 0.9]], dtype=np.float32)
    labels = np.array([[0, 1], [1, 0]], dtype=np.float32)
    weights_batch = np.array([[1.0, 1.0]], dtype=np.float32)
    sparse_ids = np.array([[1, 2, -1], [0, 5, 0]], dtype=np.int32)
    thresholds = (0.5,)

    @jax.jit
    def _jit_sparse(
        preds: jax.Array,
        lbls: jax.Array,
        weights: jax.Array,
        sparse_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          preds,
          lbls,
          weights,
          thresholds,
          sparse_positive_indices=sparse_indices,
      )

    tp_s, tn_s, fp_s, fn_s = _jit_sparse(
        predictions, np.zeros_like(labels), weights_batch, sparse_ids
    )
    tp_d, tn_d, fp_d, fn_d = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions, labels, weights_batch, thresholds
        )
    )
    np.testing.assert_allclose(tp_s, tp_d, rtol=1e-5)
    np.testing.assert_allclose(tn_s, tn_d, rtol=1e-5)
    np.testing.assert_allclose(fp_s, fp_d, rtol=1e-5)
    np.testing.assert_allclose(fn_s, fn_d, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_jit_3d_chunked(self) -> None:
    # 3D [B, M, V] + [K, B, M] chunked under JIT with n_full=2 and rem=1 tail.
    rng = np.random.default_rng(0)
    preds_3d = rng.random((2, 3, 4), dtype=np.float32)
    labels_3d = rng.integers(0, 2, size=(2, 3, 4)).astype(np.float32)
    weights_3d = np.array(
        [
            [[1.0, 0.5, 2.0], [0.0, 1.5, 1.0]],
            [[0.25, 1.0, 0.0], [2.0, 0.5, 1.25]],
        ],
        dtype=np.float32,
    )
    thresholds_5 = (0.1, 0.3, 0.5, 0.7, 0.9)

    @jax.jit
    def _jit_chunked(
        pred: jax.Array, label: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred, label, weight, thresholds_5, threshold_batch_size=2
      )

    tp_c, tn_c, fp_c, fn_c = _jit_chunked(preds_3d, labels_3d, weights_3d)
    for weight_slice, tp_s, tn_s, fp_s, fn_s in zip(
        weights_3d, tp_c, tn_c, fp_c, fn_c, strict=True
    ):
      w_exp = np.broadcast_to(weight_slice[:, :, None], preds_3d.shape)
      tp_ref, tn_ref, fp_ref, fn_ref = (
          confusion_metrics.estimate_confusion_matrix(
              preds_3d, labels_3d, w_exp, thresholds_5
          )
      )
      np.testing.assert_allclose(tp_s, tp_ref, rtol=1e-5)
      np.testing.assert_allclose(tn_s, tn_ref, rtol=1e-5)
      np.testing.assert_allclose(fp_s, fp_ref, rtol=1e-5)
      np.testing.assert_allclose(fn_s, fn_ref, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_jit_3d_sparse_chunked(
      self,
  ) -> None:
    rng = np.random.default_rng(2)
    preds_3d = rng.random((2, 3, 4), dtype=np.float32)
    labels_3d = np.array(
        [
            [[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
            [[1, 1, 1, 1], [0, 0, 1, 1], [1, 0, 0, 1]],
        ],
        dtype=np.float32,
    )
    sparse_3d = np.array(
        [
            [[0, 2, -1, 0], [1, -1, 99, -1], [-1, -1, -1, -1]],
            [[0, 1, 2, 3], [2, 3, -1, 2], [0, 3, -1, -1]],
        ],
        dtype=np.int32,
    )
    weights_3d = np.array(
        [
            [[1.0, 0.5, 2.0], [0.0, 1.5, 1.0]],
            [[0.25, 1.0, 0.0], [2.0, 0.5, 1.25]],
        ],
        dtype=np.float32,
    )
    thresholds_5 = (0.1, 0.3, 0.5, 0.7, 0.9)

    @jax.jit
    def _jit_sparse_chunked(
        preds: jax.Array,
        lbls: jax.Array,
        weights: jax.Array,
        sparse_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          preds,
          lbls,
          weights,
          thresholds_5,
          sparse_positive_indices=sparse_indices,
          threshold_batch_size=2,
      )

    tp_sc, tn_sc, fp_sc, fn_sc = _jit_sparse_chunked(
        preds_3d, np.zeros_like(labels_3d), weights_3d, sparse_3d
    )
    tp_d, tn_d, fp_d, fn_d = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds_3d,
            labels_3d,
            weights_3d,
            thresholds_5,
            threshold_batch_size=2,
        )
    )
    np.testing.assert_allclose(tp_sc, tp_d, rtol=1e-5)
    np.testing.assert_allclose(tn_sc, tn_d, rtol=1e-5)
    np.testing.assert_allclose(fp_sc, fp_d, rtol=1e-5)
    np.testing.assert_allclose(fn_sc, fn_d, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_unroll_capped_at_10(self) -> None:
    rng = np.random.default_rng(1)
    predictions = rng.random((4, 6), dtype=np.float32)
    labels = rng.integers(0, 2, size=(4, 6)).astype(np.float32)
    weights_batch = np.array(
        [[1.0, 0.5, 2.0, 1.5], [0.0, 1.0, 0.25, 3.0]], dtype=np.float32
    )
    thresholds_30 = tuple(np.linspace(0.0, 1.0, 30).tolist())

    tp_b, tn_b, fp_b, fn_b = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions,
            labels,
            weights_batch,
            thresholds_30,
            threshold_batch_size=12,
        )
    )
    for weight_slice, tp_s, tn_s, fp_s, fn_s in zip(
        weights_batch, tp_b, tn_b, fp_b, fn_b, strict=True
    ):
      w_exp = np.broadcast_to(weight_slice[:, None], predictions.shape)
      tp_ref, tn_ref, fp_ref, fn_ref = (
          confusion_metrics.estimate_confusion_matrix(
              predictions, labels, w_exp, thresholds_30
          )
      )
      np.testing.assert_allclose(tp_s, tp_ref, rtol=1e-5)
      np.testing.assert_allclose(tn_s, tn_ref, rtol=1e-5)
      np.testing.assert_allclose(fp_s, fp_ref, rtol=1e-5)
      np.testing.assert_allclose(fn_s, fn_ref, rtol=1e-5)

    def _fn(
        pred: jax.Array, lbl: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred, lbl, weight, thresholds_30, threshold_batch_size=12
      )

    jaxpr = jax.make_jaxpr(_fn)(
        jax.ShapeDtypeStruct((4, 6), jnp.float32),
        jax.ShapeDtypeStruct((4, 6), jnp.float32),
        jax.ShapeDtypeStruct((2, 4), jnp.float32),
    )
    scan_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == 'scan']
    self.assertNotEmpty(scan_eqns)
    for eqn in scan_eqns:
      self.assertEqual(eqn.params['unroll'], 10)

  def test_estimate_confusion_matrix_batched_sparse_zero_slots(self) -> None:
    preds = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
    labels = np.zeros((2, 2), dtype=np.float32)
    weights = np.array([[1.0, 2.0]], dtype=np.float32)
    sparse_ids = np.zeros((2, 0), dtype=np.int32)
    thresholds = (0.15, 0.5, 0.85)
    tp_d, tn_d, fp_d, fn_d = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds, labels, weights, thresholds, threshold_batch_size=2
        )
    )
    tp_s, tn_s, fp_s, fn_s = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            labels,
            weights,
            thresholds,
            sparse_positive_indices=sparse_ids,
            threshold_batch_size=2,
        )
    )
    self.assertEqual(tp_s.shape, (1, 3))
    self.assertEqual(tp_s.dtype, jnp.float32)
    np.testing.assert_allclose(tp_s, tp_d, rtol=1e-5)
    np.testing.assert_allclose(tn_s, tn_d, rtol=1e-5)
    np.testing.assert_allclose(fp_s, fp_d, rtol=1e-5)
    np.testing.assert_allclose(fn_s, fn_d, rtol=1e-5)

    def _fn(
        pred: jax.Array,
        lbl: jax.Array,
        weight: jax.Array,
        sparse_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred,
          lbl,
          weight,
          thresholds,
          sparse_positive_indices=sparse_indices,
          threshold_batch_size=2,
      )

    jaxpr = jax.make_jaxpr(_fn)(
        jax.ShapeDtypeStruct((2, 2), jnp.float32),
        jax.ShapeDtypeStruct((2, 2), jnp.float32),
        jax.ShapeDtypeStruct((1, 2), jnp.float32),
        jax.ShapeDtypeStruct((2, 0), jnp.int32),
    )
    scan_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == 'scan']
    self.assertLen(scan_eqns, 1)

  def test_estimate_confusion_matrix_batched_sparse_empty_thresholds(
      self,
  ) -> None:
    preds = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
    labels = np.array([[1, 0], [0, 1]], dtype=np.float32)
    weights = np.array([[1.0, 2.0]], dtype=np.float32)
    sparse_ids = np.array([[0, -1], [1, 1]], dtype=np.int32)
    tp_s, tn_s, fp_s, fn_s = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            np.zeros_like(labels),
            weights,
            (),
            sparse_positive_indices=sparse_ids,
        )
    )
    self.assertEqual(tp_s.shape, (1, 0))
    self.assertEqual(tn_s.shape, (1, 0))
    self.assertEqual(fp_s.shape, (1, 0))
    self.assertEqual(fn_s.shape, (1, 0))
    self.assertEqual(tp_s.dtype, jnp.float32)

  def test_estimate_confusion_matrix_batched_sparse_empty_samples(self) -> None:
    preds = np.zeros((0, 4), dtype=np.float32)
    labels = np.zeros((0, 4), dtype=np.float32)
    weights = np.zeros((2, 0), dtype=np.float32)
    sparse_ids = np.zeros((0, 2), dtype=np.int32)
    thresholds = (0.15, 0.5, 0.85)

    def _fn(
        pred: jax.Array,
        lbl: jax.Array,
        weight: jax.Array,
        sparse_indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred,
          lbl,
          weight,
          thresholds,
          sparse_positive_indices=sparse_indices,
          threshold_batch_size=2,
      )

    zeros = np.zeros((2, 3), dtype=np.float32)
    tp_e, tn_e, fp_e, fn_e = _fn(preds, labels, weights, sparse_ids)
    tp_j, tn_j, fp_j, fn_j = jax.jit(_fn)(preds, labels, weights, sparse_ids)
    np.testing.assert_array_equal(tp_e, zeros)
    np.testing.assert_array_equal(tn_e, zeros)
    np.testing.assert_array_equal(fp_e, zeros)
    np.testing.assert_array_equal(fn_e, zeros)
    np.testing.assert_array_equal(tp_j, zeros)
    np.testing.assert_array_equal(tn_j, zeros)
    np.testing.assert_array_equal(fp_j, zeros)
    np.testing.assert_array_equal(fn_j, zeros)

  @parameterized.named_parameters(
      dict(testcase_name='zero_slots', num_slots=0),
      dict(testcase_name='nonzero_slots', num_slots=2),
  )
  def test_estimate_confusion_matrix_batched_sparse_empty_classes(
      self, num_slots: int
  ) -> None:
    preds = np.zeros((2, 0), dtype=np.float32)
    labels = np.zeros((2, 0), dtype=np.float32)
    weights = np.ones((2, 2), dtype=np.float32)
    sparse_ids = np.zeros((2, num_slots), dtype=np.int32)
    thresholds = (0.15, 0.5, 0.85)
    zeros = np.zeros((2, 3), dtype=np.float32)
    tp_s, tn_s, fp_s, fn_s = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            labels,
            weights,
            thresholds,
            sparse_positive_indices=sparse_ids,
            threshold_batch_size=2,
        )
    )
    self.assertEqual(tp_s.dtype, jnp.float32)
    np.testing.assert_array_equal(tp_s, zeros)
    np.testing.assert_array_equal(tn_s, zeros)
    np.testing.assert_array_equal(fp_s, zeros)
    np.testing.assert_array_equal(fn_s, zeros)

  def test_estimate_confusion_matrix_batched_sparse_1d_inputs(self) -> None:
    preds = np.array([0.9, 0.2, 0.8, 0.1], dtype=np.float32)
    labels = np.array([0, 1, 1, 0], dtype=np.float32)
    weights = np.array([1.0, 2.5], dtype=np.float32)
    sparse_ids = np.array([1, 2, -1], dtype=np.int32)
    thresholds = (0.15, 0.5, 0.85)
    tp_d, tn_d, fp_d, fn_d = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds, labels, weights, thresholds, threshold_batch_size=2
        )
    )
    tp_s, tn_s, fp_s, fn_s = (
        confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            np.zeros_like(labels),
            weights,
            thresholds,
            sparse_positive_indices=sparse_ids,
            threshold_batch_size=2,
        )
    )
    self.assertEqual(tp_s.shape, (2, 3))
    self.assertEqual(tp_s.dtype, jnp.float32)
    np.testing.assert_allclose(tp_s, tp_d, rtol=1e-5)
    np.testing.assert_allclose(tn_s, tn_d, rtol=1e-5)
    np.testing.assert_allclose(fp_s, fp_d, rtol=1e-5)
    np.testing.assert_allclose(fn_s, fn_d, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_sparse_auto_chunking_jaxpr(
      self,
  ) -> None:
    thresholds_500 = tuple(np.linspace(0.0, 1.0, 500).tolist())

    def _trace_sparse(
        pred_shape: tuple[int, ...],
        weight_shape: tuple[int, ...],
        sparse_shape: tuple[int, ...],
        thresholds: tuple[float, ...],
    ):
      def _fn(
          preds: jax.Array,
          lbls: jax.Array,
          weights: jax.Array,
          sparse_indices: jax.Array,
      ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            lbls,
            weights,
            thresholds,
            sparse_positive_indices=sparse_indices,
            threshold_batch_size=None,
        )

      jaxpr = jax.make_jaxpr(_fn)(
          jax.ShapeDtypeStruct(pred_shape, jnp.float32),
          jax.ShapeDtypeStruct(pred_shape, jnp.float32),
          jax.ShapeDtypeStruct(weight_shape, jnp.float32),
          jax.ShapeDtypeStruct(sparse_shape, jnp.int32),
      )
      scan_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == 'scan']
      return scan_eqns, jaxpr.eqns

    # 32 * 1 * 1000 * 500 = 16_000_000 -> pred_pos_t scans, small L=4 vmaps.
    scans_pred_ge, eqns_pred_ge = _trace_sparse(
        (32, 1, 1000), (2, 32, 1), (32, 1, 4), thresholds_500
    )
    self.assertLen(scans_pred_ge, 1)
    dot_eqns = [
        eqn for eqn in eqns_pred_ge if eqn.primitive.name == 'dot_general'
    ]
    self.assertNotEmpty(dot_eqns)
    for eqn in dot_eqns:
      self.assertEqual(
          eqn.params.get('precision'),
          (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
      )

    # 31 * 1 * 1000 * 500 = 15_500_000 < 16_000_000 -> vmap only (0 scans).
    scans_pred_lt, _ = _trace_sparse(
        (31, 1, 1000), (2, 31, 1), (31, 1, 4), thresholds_500
    )
    self.assertEmpty(scans_pred_lt)

    # Exact pos_preds_2d boundary: 32_000 * 1 * 500 = 16_000_000 -> 2 scans
    # (pred_pos_t scan + tp_t scan).
    scans_tp_ge, _ = _trace_sparse(
        (32_000, 2), (2, 32_000), (32_000, 1), thresholds_500
    )
    self.assertLen(scans_tp_ge, 2)
    for eqn in scans_tp_ge:
      self.assertEqual(eqn.params['unroll'], 10)

    # One element below boundary: 31_999 * 1 * 500 = 15_999_500 < 16_000_000
    # while predictions = 31_999 * 2 * 500 = 31_999_000 >= 16M -> 1 scan.
    scans_tp_lt, _ = _trace_sparse(
        (31_999, 2), (2, 31_999), (31_999, 1), thresholds_500
    )
    self.assertLen(scans_tp_lt, 1)

    # T=10 boundary with both predictions and sparse_indices >= 16M -> 0 scans.
    scans_t10, _ = _trace_sparse(
        (2000, 1, 1000), (2, 2000, 1), (2000, 1, 1000), thresholds_500[:10]
    )
    self.assertEmpty(scans_t10)

  def test_estimate_confusion_matrix_batched_empty_samples(self) -> None:
    predictions = np.zeros((0, 4), dtype=np.float32)
    labels = np.zeros((0, 4), dtype=np.float32)
    weights_batch = np.zeros((2, 0), dtype=np.float32)
    thresholds = (0.2, 0.5, 0.8)

    def _fn(
        pred: jax.Array, lbl: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          pred, lbl, weight, thresholds, threshold_batch_size=2
      )

    eager_out = _fn(predictions, labels, weights_batch)
    jit_out = jax.jit(_fn)(predictions, labels, weights_batch)
    jaxpr = jax.make_jaxpr(_fn)(
        jax.ShapeDtypeStruct((0, 4), jnp.float32),
        jax.ShapeDtypeStruct((0, 4), jnp.float32),
        jax.ShapeDtypeStruct((2, 0), jnp.float32),
    )
    self.assertNotIn('scan', {eqn.primitive.name for eqn in jaxpr.eqns})

    for outputs in (eager_out, jit_out):
      for arr in outputs:
        self.assertEqual(arr.shape, (2, 3))
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_array_equal(arr, np.zeros((2, 3), dtype=np.float32))

  def test_estimate_confusion_matrix_batched_empty_classes(self) -> None:
    predictions = np.zeros((2, 0), dtype=np.float32)
    labels = np.zeros((2, 0), dtype=np.float32)
    weights_batch = np.ones((2, 2), dtype=np.float32)
    thresholds = (0.2, 0.5, 0.8)

    outputs = confusion_metrics.estimate_confusion_matrix_batched(
        predictions, labels, weights_batch, thresholds, threshold_batch_size=2
    )
    for arr in outputs:
      self.assertEqual(arr.shape, (2, 3))
      self.assertEqual(arr.dtype, np.float32)
      np.testing.assert_array_equal(arr, np.zeros((2, 3), dtype=np.float32))

  def test_estimate_confusion_matrix_large_class_count_no_overflow(
      self,
  ) -> None:
    # 512 * 16 * 262_144 = 2^31; verifies no int32 OverflowError on scalar cast.
    shape_2p31 = (512, 16, 262_144)

    def _fn_single(
        pred: jax.Array, lbl: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix(
          pred, lbl, weights=None, thresholds=(0.2, 0.5, 0.8)
      )

    jaxpr = jax.make_jaxpr(_fn_single)(
        jax.ShapeDtypeStruct(shape_2p31, jnp.float32),
        jax.ShapeDtypeStruct(shape_2p31, jnp.float32),
    )
    for out_aval in jaxpr.out_avals:
      self.assertEqual(out_aval.shape, (3,))
      self.assertEqual(out_aval.dtype, jnp.float32)

    def _trace_batched(num_classes: int):
      def _fn(
          pred: jax.Array, lbl: jax.Array, weight: jax.Array
      ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return confusion_metrics.estimate_confusion_matrix_batched(
            pred, lbl, weight, (0.2, 0.5, 0.8)
        )

      return jax.make_jaxpr(_fn)(
          jax.ShapeDtypeStruct((1, num_classes), jnp.float32),
          jax.ShapeDtypeStruct((1, num_classes), jnp.float32),
          jax.ShapeDtypeStruct((1, 1), jnp.float32),
      )

    # Below 2_000_000_000: int32 reductions, no max clamp.
    jaxpr_lt = _trace_batched(1_999_999_999)
    prims_lt = {eqn.primitive.name for eqn in jaxpr_lt.eqns}
    self.assertNotIn('max', prims_lt)
    reduce_lt = [
        eqn for eqn in jaxpr_lt.eqns if eqn.primitive.name == 'reduce_sum'
    ]
    self.assertNotEmpty(reduce_lt)
    for eqn in reduce_lt:
      self.assertEqual(eqn.outvars[0].aval.dtype, jnp.int32)

    # At 2_000_000_000: float32 reductions + max clamp to keep tn_t >= 0.0.
    jaxpr_ge = _trace_batched(2_000_000_000)
    prims_ge = {eqn.primitive.name for eqn in jaxpr_ge.eqns}
    self.assertIn('max', prims_ge)
    reduce_ge = [
        eqn for eqn in jaxpr_ge.eqns if eqn.primitive.name == 'reduce_sum'
    ]
    self.assertNotEmpty(reduce_ge)
    for eqn in reduce_ge:
      self.assertEqual(eqn.outvars[0].aval.dtype, jnp.float32)
    for out_aval in jaxpr_ge.out_avals:
      self.assertEqual(out_aval.shape, (1, 3))
      self.assertEqual(out_aval.dtype, jnp.float32)

  def test_estimate_confusion_matrix_full_rank_bfloat16_exact_float32(
      self,
  ) -> None:
    # 301 ones with bfloat16 weights must accumulate in float32 (exact 301.0,
    # not 300.0 from bfloat16 rounding above 256).
    preds_301 = jnp.ones((301,), dtype=jnp.float32)
    labels_301 = jnp.ones((301,), dtype=jnp.float32)
    weights_bf16 = jnp.ones((301,), dtype=jnp.bfloat16)
    tp, tn, fp, fn = confusion_metrics.estimate_confusion_matrix(
        preds_301, labels_301, weights=weights_bf16, thresholds=(0.5,)
    )
    for arr in (tp, tn, fp, fn):
      self.assertEqual(arr.dtype, jnp.float32)
    np.testing.assert_array_equal(tp, np.array([301.0], dtype=np.float32))
    np.testing.assert_array_equal(tn, np.array([0.0], dtype=np.float32))
    np.testing.assert_array_equal(fp, np.array([0.0], dtype=np.float32))
    np.testing.assert_array_equal(fn, np.array([0.0], dtype=np.float32))

  def test_estimate_confusion_matrix_lax_cond_dtype_unification(self) -> None:
    preds = jnp.array([[0.9, 0.2], [0.1, 0.8]], dtype=jnp.float32)
    labels = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    weights_i32 = jnp.ones((2, 2), dtype=jnp.int32)

    def _branch_none() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix(
          preds, labels, weights=None, thresholds=(0.5,)
      )

    def _branch_int32() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix(
          preds, labels, weights=weights_i32, thresholds=(0.5,)
      )

    for pred_flag in (True, False):
      tp, tn, fp, fn = jax.lax.cond(pred_flag, _branch_none, _branch_int32)
      for arr in (tp, tn, fp, fn):
        self.assertEqual(arr.dtype, jnp.float32)
      np.testing.assert_array_equal(tp, np.array([2.0], dtype=np.float32))
      np.testing.assert_array_equal(tn, np.array([2.0], dtype=np.float32))
      np.testing.assert_array_equal(fp, np.array([0.0], dtype=np.float32))
      np.testing.assert_array_equal(fn, np.array([0.0], dtype=np.float32))

  def test_estimate_confusion_matrix_0d_scalar_weights_none(self) -> None:
    tp, tn, fp, fn = confusion_metrics.estimate_confusion_matrix(
        jnp.array(0.8, dtype=jnp.float32),
        jnp.array(1.0, dtype=jnp.float32),
        weights=None,
        thresholds=(0.5, 0.9),
    )
    for arr in (tp, tn, fp, fn):
      self.assertEqual(arr.dtype, jnp.float32)
    np.testing.assert_array_equal(tp, np.array([1.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(tn, np.array([0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(fp, np.array([0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(fn, np.array([0.0, 1.0], dtype=np.float32))

  @parameterized.named_parameters(
      dict(testcase_name='2d_thresholds', thresholds=[[0.5]]),
      dict(testcase_name='0d_thresholds', thresholds=0.5),
  )
  def test_estimate_confusion_matrix_invalid_thresholds_raises(
      self, thresholds: Any
  ) -> None:
    preds = jnp.array([[0.9, 0.2], [0.1, 0.8]], dtype=jnp.float32)
    labels = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    weights = jnp.ones((2, 2), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'thresholds must be 1D'):
      confusion_metrics.estimate_confusion_matrix(
          preds, labels, weights=weights, thresholds=thresholds
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='label_shape_mismatch',
          labels=np.zeros((3, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex='same shape',
      ),
      dict(
          testcase_name='weights_0d',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.array(1.0, dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex='at least 1 dimension',
      ),
      dict(
          testcase_name='weights_sample_shape_mismatch',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 2), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex='sample dimensions do not match',
      ),
      dict(
          testcase_name='weights_rank_too_high',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex='sample dimensions do not match',
      ),
      dict(
          testcase_name='thresholds_2d',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[[0.5]],
          threshold_batch_size=None,
          expected_regex='thresholds must be 1D',
      ),
      dict(
          testcase_name='thresholds_0d',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=0.5,
          threshold_batch_size=None,
          expected_regex='thresholds must be 1D',
      ),
      dict(
          testcase_name='batch_size_zero',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=0,
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='batch_size_negative',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=-1,
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='batch_size_bool',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=False,
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='batch_size_float',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=1.5,
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='batch_size_nan',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=float('nan'),
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='batch_size_inf',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=float('inf'),
          expected_regex='threshold_batch_size must be a positive integer',
      ),
      dict(
          testcase_name='sparse_weights_wrong_rank',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1,), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((4, 2), dtype=np.int32),
          expected_regex='requires weights_batch of shape',
      ),
      dict(
          testcase_name='sparse_leading_shape_mismatch',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((3, 2), dtype=np.int32),
          expected_regex='sparse_positive_indices shape mismatch',
      ),
      dict(
          testcase_name='sparse_0d_indices',
          predictions=np.zeros((4,), dtype=np.float32),
          labels=np.zeros((4,), dtype=np.float32),
          weights_batch=np.ones((1,), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.array(1, dtype=np.int32),
          expected_regex='sparse_positive_indices shape mismatch',
      ),
      dict(
          testcase_name='sparse_float_dtype',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((4, 2), dtype=np.float32),
          expected_regex='must have an integer dtype',
      ),
      dict(
          testcase_name='sparse_bool_dtype',
          labels=np.zeros((4, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((4, 2), dtype=np.bool_),
          expected_regex='must have an integer dtype',
      ),
      dict(
          testcase_name='labels_none_without_sparse',
          labels=None,
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex=(
              'labels must be provided when sparse_positive_indices is None'
          ),
      ),
      dict(
          testcase_name='labels_none_with_invalid_sparse',
          labels=None,
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((3, 2), dtype=np.int32),
          expected_regex='sparse_positive_indices shape mismatch',
      ),
      dict(
          testcase_name='labels_shape_mismatch_with_sparse',
          labels=np.zeros((3, 4), dtype=np.float32),
          weights_batch=np.ones((1, 4), dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((4, 2), dtype=np.int32),
          expected_regex='same shape',
      ),
      dict(
          testcase_name='labels_none_precedes_invalid_weights',
          labels=None,
          weights_batch=np.array(1.0, dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          expected_regex=(
              'labels must be provided when sparse_positive_indices is None'
          ),
      ),
      dict(
          testcase_name='labels_shape_mismatch_precedes_downstream',
          labels=np.zeros((3, 4), dtype=np.float32),
          weights_batch=np.array(1.0, dtype=np.float32),
          thresholds=[0.0],
          threshold_batch_size=None,
          sparse_positive_indices=np.zeros((3, 2), dtype=np.int32),
          expected_regex='same shape',
      ),
  )
  def test_estimate_confusion_matrix_batched_value_errors(
      self,
      labels: np.ndarray | None,
      weights_batch: np.ndarray,
      thresholds: Any,
      threshold_batch_size: Any,
      expected_regex: str,
      predictions: np.ndarray | None = None,
      sparse_positive_indices: np.ndarray | None = None,
  ) -> None:
    if predictions is None:
      predictions = np.zeros((4, 4), dtype=np.float32)
    with self.assertRaisesRegex(ValueError, expected_regex):
      confusion_metrics.estimate_confusion_matrix_batched(
          predictions,
          labels,
          weights_batch,
          thresholds,
          sparse_positive_indices=sparse_positive_indices,
          threshold_batch_size=threshold_batch_size,
      )

  def _assert_confusion_close(
      self,
      got: tuple[jax.Array, ...],
      want: tuple[jax.Array | np.ndarray, ...],
      rtol: float = 0.0,
  ) -> None:
    for got_arr, want_arr in zip(got, want, strict=True):
      self.assertEqual(got_arr.shape, want_arr.shape)
      self.assertEqual(got_arr.dtype, jnp.float32)
      np.testing.assert_allclose(got_arr, want_arr, rtol=rtol, equal_nan=True)

  def _run_compact(
      self,
      weights: Sequence[Sequence[float]] | np.ndarray,
      labels: np.ndarray | None = _COMPACT_LABELS,
      sparse_indices: np.ndarray | None = None,
      *,
      chunk_size: int | None,
      fn: Callable[..., tuple[jax.Array, ...]] = _JIT_ESTIMATE_BATCHED,
  ) -> tuple[jax.Array, ...]:
    """Calls `fn` on the shared (2, 3, 4) compact fixture (batch size 2)."""
    weights_batch = np.asarray(weights, dtype=np.float32).reshape(-1, 2, 3)
    return fn(
        _COMPACT_PREDS,
        labels,
        weights_batch,
        _COMPACT_THRESHOLDS,
        sparse_positive_indices=sparse_indices,
        threshold_batch_size=2,
        compact_chunk_size=chunk_size,
    )

  @parameterized.named_parameters(*_compact_parity_cases())
  def test_estimate_confusion_matrix_batched_compact_parity(
      self,
      weights: Sequence[Sequence[float]],
      chunk_size: int,
      rtol: float,
      labels: np.ndarray,
      sparse_indices: np.ndarray | None,
  ) -> None:
    got = self._run_compact(
        weights, labels, sparse_indices, chunk_size=chunk_size
    )
    expected = self._run_compact(
        weights, labels, sparse_indices, chunk_size=None
    )
    self._assert_confusion_close(got, expected, rtol=rtol)

  def test_estimate_confusion_matrix_batched_compact_literals(self) -> None:
    # row0_tail: slice 0 = row0 - 0.5 * row4; slice 1 = 2 * row0 + row2.
    row0_out = self._run_compact(_COMPACT_ROW0_TAIL_WEIGHTS, chunk_size=2)
    self._assert_confusion_close(
        row0_out,
        (
            np.array(
                [[2.0, 2.0, 1.0, 1.0, 0.0], [6.0, 6.0, 3.0, 3.0, 0.0]],
                dtype=np.float32,
            ),
            np.array(
                [[1.0, 0.5, 0.0, 0.5, 0.0], [2.0, 3.0, 3.0, 5.0, 6.0]],
                dtype=np.float32,
            ),
            np.array(
                [[-1.0, -0.5, 0.0, -0.5, 0.0], [4.0, 3.0, 3.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            np.array(
                [[0.0, 0.0, 1.0, 1.0, 2.0], [0.0, 0.0, 3.0, 3.0, 6.0]],
                dtype=np.float32,
            ),
        ),
    )

    # nan_inf: slice 0 = inf * row0 + row4 (row0 counts are (2,1,1,0),
    # (2,1,1,0), (1,1,1,1), (1,2,0,1), (0,2,0,2)); slice 1 has nan weight on
    # row2; slice 2 = row0 + 2 * row4 stays finite.
    nan_inf_out = self._run_compact(_COMPACT_NAN_INF_WEIGHTS, chunk_size=2)
    expected_slice0 = (
        np.array([np.inf, np.inf, np.inf, np.inf, np.nan], dtype=np.float32),
        np.array([np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float32),
        np.array([np.inf, np.inf, np.inf, np.nan, np.nan], dtype=np.float32),
        np.array([np.nan, np.nan, np.inf, np.inf, np.inf], dtype=np.float32),
    )
    expected_slice2 = (
        np.array([2.0, 2.0, 1.0, 1.0, 0.0], dtype=np.float32),
        np.array([1.0, 3.0, 5.0, 8.0, 10.0], dtype=np.float32),
        np.array([9.0, 7.0, 5.0, 2.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 1.0, 2.0], dtype=np.float32),
    )
    self._assert_confusion_close(
        tuple(output[0] for output in nan_inf_out), expected_slice0
    )
    for output in nan_inf_out:
      self.assertTrue(
          bool(np.all(np.isnan(output[1]))), msg=f'slice 1={output[1]}'
      )
    self._assert_confusion_close(
        tuple(output[2] for output in nan_inf_out), expected_slice2
    )

  @parameterized.named_parameters(*_COMPACT_TARGET_MODES)
  def test_estimate_confusion_matrix_batched_compact_eager_and_disable_jit(
      self, labels: np.ndarray, sparse_indices: np.ndarray | None
  ) -> None:
    baseline = self._run_compact(
        _COMPACT_ROW0_TAIL_WEIGHTS, labels, sparse_indices, chunk_size=None
    )
    unwrapped = self._run_compact(
        _COMPACT_ROW0_TAIL_WEIGHTS,
        labels,
        sparse_indices,
        chunk_size=2,
        fn=confusion_metrics.estimate_confusion_matrix_batched,
    )
    with jax.disable_jit():
      disabled = self._run_compact(
          _COMPACT_ROW0_TAIL_WEIGHTS,
          labels,
          sparse_indices,
          chunk_size=2,
          fn=confusion_metrics.estimate_confusion_matrix_batched,
      )
    self._assert_confusion_close(unwrapped, baseline)
    self._assert_confusion_close(disabled, baseline)

  @parameterized.named_parameters(
      dict(testcase_name='dense_chunk_1', chunk_size=1),
      dict(testcase_name='dense_chunk_n_minus_1', chunk_size=5),
      dict(
          testcase_name='sparse',
          sparse_spec=jax.ShapeDtypeStruct((6, 3), jnp.int32),
      ),
      dict(
          testcase_name='sparse_zero_slots',
          sparse_spec=jax.ShapeDtypeStruct((6, 0), jnp.int32),
          expected_scan_count=1,
      ),
      dict(
          testcase_name='auto_chunk_ge_boundary',
          pred_shape=(80_000, 1),
          weight_shape=(2, 80_000),
          num_thresholds=200,
          threshold_batch_size=None,
          chunk_size=1000,
          expected_scan_unroll=10,
      ),
      dict(
          testcase_name='padded_samples_eq_int32_max',
          pred_shape=(2**31 - 1, 1),
          weight_shape=(2, 2**31 - 1),
          chunk_size=1,
      ),
      dict(
          testcase_name='sparse_auto_chunk_tp_ge',
          pred_shape=(32_000, 2),
          weight_shape=(2, 32_000),
          sparse_spec=jax.ShapeDtypeStruct((32_000, 1), jnp.int32),
          num_thresholds=500,
          threshold_batch_size=None,
          chunk_size=1000,
          expected_scan_unroll=10,
      ),
  )
  def test_estimate_confusion_matrix_batched_compact_active_jaxpr(
      self,
      pred_shape: tuple[int, ...] = (6, 4),
      weight_shape: tuple[int, ...] = (2, 6),
      sparse_spec: jax.ShapeDtypeStruct | None = None,
      num_thresholds: int = 5,
      threshold_batch_size: int | None = 2,
      chunk_size: int = 2,
      expected_scan_count: int = 2,
      expected_scan_unroll: int = 2,
  ) -> None:
    thresholds = tuple(np.linspace(0.0, 1.0, num_thresholds).tolist())

    def _fn(
        preds: jax.Array,
        labels: jax.Array,
        weights: jax.Array,
        sparse_indices: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          preds,
          labels,
          weights,
          thresholds,
          sparse_positive_indices=sparse_indices,
          threshold_batch_size=threshold_batch_size,
          compact_chunk_size=chunk_size,
      )

    jaxpr = jax.make_jaxpr(_fn)(
        jax.ShapeDtypeStruct(pred_shape, jnp.float32),
        jax.ShapeDtypeStruct(pred_shape, jnp.float32),
        jax.ShapeDtypeStruct(weight_shape, jnp.float32),
        sparse_spec,
    )
    while_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == 'while']
    self.assertLen(while_eqns, 1)
    self.assertEqual(while_eqns[0].params['cond_nconsts'], 1)
    body_jaxpr = while_eqns[0].params['body_jaxpr']
    jaxpr_type = type(body_jaxpr)
    pending = [body_jaxpr]
    body_eqns = []
    while pending:
      for eqn in pending.pop().eqns:
        body_eqns.append(eqn)
        for value in eqn.params.values():
          items = value if isinstance(value, tuple) else (value,)
          pending.extend(item for item in items if isinstance(item, jaxpr_type))
    scatter_names = [
        eqn.primitive.name
        for eqn in body_eqns
        if 'scatter' in eqn.primitive.name
    ]
    self.assertEmpty(scatter_names)
    dot_precisions = {
        eqn.params.get('precision')
        for eqn in body_eqns
        if eqn.primitive.name == 'dot_general'
    }
    self.assertEqual(
        dot_precisions,
        {(jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)},
    )
    scan_unrolls = [
        eqn.params['unroll']
        for eqn in body_eqns
        if eqn.primitive.name == 'scan'
    ]
    self.assertEqual(scan_unrolls, [expected_scan_unroll] * expected_scan_count)

  @parameterized.named_parameters(
      dict(testcase_name='chunk_eq_n', chunk_size=6),
      dict(testcase_name='chunk_gt_n', chunk_size=7),
      dict(testcase_name='batch_size_ge_thresholds', threshold_batch_size=5),
      dict(
          testcase_name='auto_chunk_below_elements',
          pred_shape=(79_999, 1),
          weight_shape=(2, 79_999),
          num_thresholds=200,
          threshold_batch_size=None,
          chunk_size=1000,
      ),
      dict(
          testcase_name='1d_single_sample',
          pred_shape=(4,),
          weight_shape=(2,),
          chunk_size=1,
      ),
      dict(
          testcase_name='empty_samples',
          pred_shape=(0, 4),
          weight_shape=(2, 0),
      ),
      dict(testcase_name='empty_classes', pred_shape=(6, 0)),
      dict(testcase_name='empty_thresholds', num_thresholds=0),
      dict(
          testcase_name='padded_samples_gt_int32_max',
          pred_shape=(2**31 - 1, 1),
          weight_shape=(2, 2**31 - 1),
          chunk_size=6,
      ),
  )
  def test_estimate_confusion_matrix_batched_compact_inactive_jaxpr(
      self,
      pred_shape: tuple[int, ...] = (6, 4),
      weight_shape: tuple[int, ...] = (2, 6),
      num_thresholds: int = 5,
      threshold_batch_size: int | None = 2,
      chunk_size: int = 2,
  ) -> None:
    thresholds = tuple(np.linspace(0.0, 1.0, num_thresholds).tolist())

    def _fn(
        preds: jax.Array, labels: jax.Array, weights: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      return confusion_metrics.estimate_confusion_matrix_batched(
          preds,
          labels,
          weights,
          thresholds,
          threshold_batch_size=threshold_batch_size,
          compact_chunk_size=chunk_size,
      )

    jaxpr = jax.make_jaxpr(_fn)(
        jax.ShapeDtypeStruct(pred_shape, jnp.float32),
        jax.ShapeDtypeStruct(pred_shape, jnp.float32),
        jax.ShapeDtypeStruct(weight_shape, jnp.float32),
    )
    self.assertNotIn('while', {eqn.primitive.name for eqn in jaxpr.eqns})
    self.assertEqual(
        [(aval.shape, aval.dtype) for aval in jaxpr.out_avals],
        [((2, num_thresholds), jnp.float32)] * 4,
    )

  @parameterized.named_parameters(
      dict(testcase_name='all_zero_0_iters', active_rows=(), expected_iters=0),
      dict(
          testcase_name='exact_mult_1_iter',
          active_rows=(1, 5),
          expected_iters=1,
      ),
      dict(
          testcase_name='partial_tail_2_iters',
          active_rows=(0, 2, 4),
          expected_iters=2,
      ),
  )
  def test_estimate_confusion_matrix_batched_compact_iteration_count(
      self, active_rows: Sequence[int], expected_iters: int
  ) -> None:
    weights_flat = np.zeros((1, 6), dtype=np.float32)
    weights_flat[0, list(active_rows)] = 1.0
    orig_while = jax.lax.while_loop
    counts = {'while_calls': 0, 'body_iters': 0}

    def _counting_while(cond_fun: Any, body_fun: Any, init_val: Any) -> Any:
      counts['while_calls'] += 1

      def _counted_body(carry: Any) -> Any:
        counts['body_iters'] += 1
        return body_fun(carry)

      return orig_while(cond_fun, _counted_body, init_val)

    with (
        jax.disable_jit(),
        mock.patch.object(jax.lax, 'while_loop', side_effect=_counting_while),
    ):
      self._run_compact(
          weights_flat,
          chunk_size=2,
          fn=confusion_metrics.estimate_confusion_matrix_batched,
      )
    self.assertEqual(counts, {'while_calls': 1, 'body_iters': expected_iters})

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_slices',
          weight_shape=(0, 6),
          expected_shape=(0, 3),
      ),
      dict(
          testcase_name='empty_sparse_slots',
          weight_shape=(1, 6),
          expected_shape=(1, 3),
          sparse_indices=np.zeros((6, 0), dtype=np.int32),
          expected_tn=24.0,
      ),
      dict(
          testcase_name='empty_samples',
          weight_shape=(2, 0),
          expected_shape=(2, 3),
          pred_shape=(0, 4),
      ),
  )
  def test_estimate_confusion_matrix_batched_compact_empty_inputs(
      self,
      weight_shape: tuple[int, ...],
      expected_shape: tuple[int, int],
      pred_shape: tuple[int, ...] = (6, 4),
      sparse_indices: np.ndarray | None = None,
      expected_tn: float = 0.0,
  ) -> None:
    preds = np.zeros(pred_shape, dtype=np.float32)
    labels = np.zeros(pred_shape, dtype=np.float32)
    weights = np.ones(weight_shape, dtype=np.float32)
    thresholds = (0.2, 0.5, 0.8)
    zeros = np.zeros(expected_shape, dtype=np.float32)
    expected = (
        zeros,
        np.full(expected_shape, expected_tn, dtype=np.float32),
        zeros,
        zeros,
    )
    eager = confusion_metrics.estimate_confusion_matrix_batched(
        preds,
        labels,
        weights,
        thresholds,
        sparse_positive_indices=sparse_indices,
        threshold_batch_size=2,
        compact_chunk_size=2,
    )
    jitted = _JIT_ESTIMATE_BATCHED(
        preds,
        labels,
        weights,
        thresholds,
        sparse_positive_indices=sparse_indices,
        threshold_batch_size=2,
        compact_chunk_size=2,
    )
    self._assert_confusion_close(eager, expected)
    self._assert_confusion_close(jitted, expected)

  def test_estimate_confusion_matrix_batched_compact_x64_carry_dtypes(
      self,
  ) -> None:
    with jax.enable_x64(True):
      preds = np.full((6, 4), 0.7, dtype=np.float64)
      labels = np.ones((6, 4), dtype=np.float64)
      weights = np.array([[1.0, 0.0, 0.0, 0.0, 2.0, 0.0]], dtype=np.float64)
      outputs = _JIT_ESTIMATE_BATCHED(
          preds,
          labels,
          weights,
          (0.2, 0.5, 0.8),
          threshold_batch_size=2,
          compact_chunk_size=2,
      )
    for output in outputs:
      self.assertEqual(output.dtype, jnp.float32)
    np.testing.assert_array_equal(
        outputs[0], np.array([[12.0, 12.0, 0.0]], dtype=np.float32)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='float64_underflow', positive_value=np.float64(1e-100)
      ),
      dict(testcase_name='int64_mod_2_32', positive_value=np.int64(1 << 32)),
      dict(testcase_name='float32_subnormal', positive_value=np.float32(1e-44)),
  )
  def test_estimate_confusion_matrix_batched_numpy_label_precision(
      self, positive_value: np.generic
  ) -> None:
    preds = np.zeros((4, 2), dtype=np.float32)
    preds[0, 0] = 0.5
    labels = np.zeros((4, 2), dtype=positive_value.dtype)
    labels[0, 0] = positive_value
    weights = np.ones((1, 4), dtype=np.float32)
    expected_tp = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    for chunk_size in (None, 1):
      with self.subTest(compact_chunk_size=chunk_size):
        tp_out = confusion_metrics.estimate_confusion_matrix_batched(
            preds,
            labels,
            weights,
            (0.2, 0.6, 0.8),
            threshold_batch_size=2,
            compact_chunk_size=chunk_size,
        )[0]
        np.testing.assert_array_equal(tp_out, expected_tp)

  @parameterized.named_parameters(
      {**_COMPACT_TARGET_MODES[0], 'sparse_in_spec': None},
      {
          **_COMPACT_TARGET_MODES[1],
          'sparse_in_spec': jax.sharding.PartitionSpec('batch', None, None),
      },
      dict(
          testcase_name='sparse_labels_none',
          labels=None,
          sparse_indices=_COMPACT_SPARSE_IDS,
          labels_in_spec=None,
          sparse_in_spec=jax.sharding.PartitionSpec('batch', None, None),
      ),
  )
  def test_estimate_confusion_matrix_batched_compact_shard_map_vma(
      self,
      labels: np.ndarray | None,
      sparse_indices: np.ndarray | None,
      sparse_in_spec: jax.sharding.PartitionSpec | None,
      labels_in_spec: jax.sharding.PartitionSpec | None = (
          jax.sharding.PartitionSpec('batch', None, None)
      ),
  ) -> None:
    batch_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('batch',))
    partition_spec = jax.sharding.PartitionSpec
    weights_batch = np.asarray(
        _COMPACT_ROW0_TAIL_WEIGHTS, dtype=np.float32
    ).reshape(2, 2, 3)

    @jax.shard_map(
        mesh=batch_mesh,
        in_specs=(
            partition_spec('batch', None, None),
            labels_in_spec,
            partition_spec(None, 'batch', None),
            sparse_in_spec,
        ),
        out_specs=(partition_spec(),) * 4,
        check_vma=True,
    )
    def _sharded_step(
        preds_shard: jax.Array,
        labels_shard: jax.Array | None,
        weights_shard: jax.Array,
        sparse_shard: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      counts = confusion_metrics.estimate_confusion_matrix_batched(
          preds_shard,
          labels_shard,
          weights_shard,
          _COMPACT_THRESHOLDS,
          sparse_positive_indices=sparse_shard,
          threshold_batch_size=2,
          compact_chunk_size=2,
      )
      return jax.lax.psum(counts, 'batch')

    got = _sharded_step(_COMPACT_PREDS, labels, weights_batch, sparse_indices)
    expected = self._run_compact(
        _COMPACT_ROW0_TAIL_WEIGHTS, labels, sparse_indices, chunk_size=None
    )
    self._assert_confusion_close(got, expected)

  @parameterized.named_parameters(
      dict(testcase_name='zero', invalid_chunk_size=0),
      dict(testcase_name='neg', invalid_chunk_size=-1),
      dict(testcase_name='true', invalid_chunk_size=True),
      dict(testcase_name='float', invalid_chunk_size=1.5),
      dict(testcase_name='nan', invalid_chunk_size=float('nan')),
      dict(testcase_name='pos_inf', invalid_chunk_size=float('inf')),
      dict(testcase_name='neg_inf', invalid_chunk_size=float('-inf')),
      dict(testcase_name='np_int32', invalid_chunk_size=np.int32(2)),
  )
  def test_estimate_confusion_matrix_batched_compact_invalid(
      self, invalid_chunk_size: Any
  ) -> None:
    zeros = np.zeros((4, 4), dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError, 'compact_chunk_size must be a positive integer'
    ):
      confusion_metrics.estimate_confusion_matrix_batched(
          zeros,
          zeros,
          np.ones((1, 4), dtype=np.float32),
          (0.5,),
          compact_chunk_size=invalid_chunk_size,
      )

  @parameterized.named_parameters(
      # (tp, tn, fp, fn): 1 * (1, 2, 0, 1) + 2 * (1, 2, 1, 0).
      dict(
          testcase_name='sparse_with_padding_eager',
          sparse_indices=np.array([[0, 2], [1, -1]], dtype=np.int32),
          fn=confusion_metrics.estimate_confusion_matrix_batched,
          expected_counts=(3.0, 6.0, 2.0, 1.0),
      ),
      dict(
          testcase_name='sparse_with_padding_jit',
          sparse_indices=np.array([[0, 2], [1, -1]], dtype=np.int32),
          fn=_JIT_ESTIMATE_BATCHED,
          expected_counts=(3.0, 6.0, 2.0, 1.0),
      ),
      # (tp, tn, fp, fn): 1 * (0, 3, 1, 0) + 2 * (0, 2, 2, 0).
      dict(
          testcase_name='empty_slots_eager',
          sparse_indices=np.zeros((2, 0), dtype=np.int32),
          fn=confusion_metrics.estimate_confusion_matrix_batched,
          expected_counts=(0.0, 7.0, 5.0, 0.0),
      ),
      dict(
          testcase_name='empty_slots_jit',
          sparse_indices=np.zeros((2, 0), dtype=np.int32),
          fn=_JIT_ESTIMATE_BATCHED,
          expected_counts=(0.0, 7.0, 5.0, 0.0),
      ),
  )
  def test_estimate_confusion_matrix_batched_sparse_labels_none_literals(
      self,
      sparse_indices: np.ndarray,
      fn: Callable[..., tuple[jax.Array, ...]],
      expected_counts: tuple[float, float, float, float],
  ) -> None:
    predictions = np.array(
        [[0.9, 0.2, 0.4, 0.1], [0.1, 0.9, 0.3, 0.7]], dtype=np.float32
    )
    weights_batch = np.array([[1.0, 2.0]], dtype=np.float32)
    expected = tuple(
        np.array([[count]], dtype=np.float32) for count in expected_counts
    )
    got = fn(
        predictions,
        None,
        weights_batch,
        (0.5,),
        sparse_positive_indices=sparse_indices,
    )
    self._assert_confusion_close(got, expected)

  @parameterized.named_parameters(
      dict(testcase_name='uncompacted_jit', chunk_size=None),
      dict(testcase_name='compacted_jit', chunk_size=2),
  )
  def test_estimate_confusion_matrix_batched_sparse_labels_none_parity(
      self, chunk_size: int | None
  ) -> None:
    got = self._run_compact(
        _COMPACT_ROW0_TAIL_WEIGHTS,
        None,
        _COMPACT_SPARSE_IDS,
        chunk_size=chunk_size,
    )
    expected = self._run_compact(
        _COMPACT_ROW0_TAIL_WEIGHTS,
        np.zeros_like(_COMPACT_LABELS),
        _COMPACT_SPARSE_IDS,
        chunk_size=chunk_size,
    )
    self._assert_confusion_close(got, expected)

  def test_estimate_confusion_matrix_batched_sparse_labels_none_compacts_jaxpr(
      self,
  ) -> None:
    traced = _JIT_ESTIMATE_BATCHED.trace(
        jax.ShapeDtypeStruct((6, 4), jnp.float32),
        None,
        jax.ShapeDtypeStruct((2, 6), jnp.float32),
        _COMPACT_THRESHOLDS,
        sparse_positive_indices=jax.ShapeDtypeStruct((6, 3), jnp.int32),
        threshold_batch_size=2,
        compact_chunk_size=2,
    )
    self.assertIn('while', {eqn.primitive.name for eqn in traced.jaxpr.eqns})

  @parameterized.named_parameters(
      dict(testcase_name='int8', idx_dtype=np.int8, num_classes=200),
      dict(testcase_name='int16', idx_dtype=np.int16, num_classes=40_000),
  )
  def test_estimate_confusion_matrix_batched_sparse_narrow_int_large_vocab(
      self, idx_dtype: Any, num_classes: int
  ) -> None:
    predictions = np.linspace(0.0, 1.0, 2 * num_classes, dtype=np.float32)
    predictions = predictions.reshape(2, num_classes)
    labels = np.zeros((2, num_classes), dtype=np.float32)
    max_idx = int(np.iinfo(idx_dtype).max)
    labels[0, [0, max_idx]] = 1.0
    labels[1, [5, 100]] = 1.0
    weights_batch = np.array([[1.0, 2.0]], dtype=np.float32)
    thresholds = [0.1, 0.5, 0.9]
    sparse_positive_indices = np.array(
        [[0, max_idx, -1], [5, 100, 5]], dtype=idx_dtype
    )

    tp_b, tn_b, fp_b, fn_b = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions,
            np.zeros_like(labels),
            weights_batch,
            thresholds,
            sparse_positive_indices=sparse_positive_indices,
        )
    )
    w_exp = np.broadcast_to(weights_batch[0][:, None], predictions.shape)
    tp_ref, tn_ref, fp_ref, fn_ref = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[0], tp_ref, rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], tn_ref, rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], fp_ref, rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], fn_ref, rtol=1e-5)

  def test_estimate_confusion_matrix_batched_empty_slices_and_thresholds(
      self,
  ) -> None:
    predictions = np.zeros((4, 4), dtype=np.float32)
    labels = np.zeros((4, 4), dtype=np.float32)

    empty_weights = np.zeros((0, 4), dtype=np.float32)
    tp_k0, tn_k0, fp_k0, fn_k0 = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions, labels, empty_weights, [0.2, 0.5, 0.8]
        )
    )
    for arr in (tp_k0, tn_k0, fp_k0, fn_k0):
      self.assertEqual(arr.shape, (0, 3))
      self.assertEqual(arr.dtype, np.float32)

    weights_batch = np.ones((2, 4), dtype=np.float32)
    tp_t0, tn_t0, fp_t0, fn_t0 = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions, labels, weights_batch, []
        )
    )
    for arr in (tp_t0, tn_t0, fp_t0, fn_t0):
      self.assertEqual(arr.shape, (2, 0))
      self.assertEqual(arr.dtype, np.float32)

  def test_estimate_confusion_matrix_batched_nan_and_inf_predictions(
      self,
  ) -> None:
    predictions = np.array(
        [
            [np.nan, np.inf, -np.inf, 0.5],
            [0.0, np.nan, 1.0, -np.inf],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            [1, 1, 0, 1],
            [0, 0, 1, 1],
        ],
        dtype=np.float32,
    )
    weights_batch = np.array([[1.0, 2.0]], dtype=np.float32)
    thresholds = [-1.0, 0.5, 1.0]

    tp_b, tn_b, fp_b, fn_b = (
        confusion_metrics.estimate_confusion_matrix_batched(
            predictions, labels, weights_batch, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[0], np.array([4.0, 3.0, 1.0]), rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], np.array([3.0, 5.0, 5.0]), rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], np.array([2.0, 0.0, 0.0]), rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], np.array([3.0, 4.0, 6.0]), rtol=1e-5)

    w_exp = np.broadcast_to(weights_batch[0][:, None], predictions.shape)
    tp_ref, tn_ref, fp_ref, fn_ref = (
        confusion_metrics.estimate_confusion_matrix(
            predictions, labels, w_exp, thresholds
        )
    )
    np.testing.assert_allclose(tp_b[0], tp_ref, rtol=1e-5)
    np.testing.assert_allclose(tn_b[0], tn_ref, rtol=1e-5)
    np.testing.assert_allclose(fp_b[0], fp_ref, rtol=1e-5)
    np.testing.assert_allclose(fn_b[0], fn_ref, rtol=1e-5)

  @parameterized.named_parameters(
      {
          'testcase_name': 'unweighted',
          'predictions': np.array([
              [0, 0, 1, 1, 0],
              [1, 1, 1, 1, 1],
              [0, 1, 0, 1, 0],
              [1, 1, 1, 1, 1],
          ]),
          'labels': np.array([
              [0, 1, 0, 1, 0],
              [0, 0, 1, 1, 1],
              [1, 1, 1, 1, 0],
              [0, 0, 0, 0, 1],
          ]),
          'weights': None,
          'thresholds': [0.5],
          'expected_tp': np.array([7.0]),
          'expected_tn': np.array([3.0]),
          'expected_fp': np.array([7.0]),
          'expected_fn': np.array([3.0]),
      },
      {
          'testcase_name': 'weighted',
          'predictions': np.array([
              [0, 0, 1, 1, 0],
              [1, 1, 1, 1, 1],
              [0, 1, 0, 1, 0],
              [1, 1, 1, 1, 1],
          ]),
          'labels': np.array([
              [0, 1, 0, 1, 0],
              [0, 0, 1, 1, 1],
              [1, 1, 1, 1, 0],
              [0, 0, 0, 0, 1],
          ]),
          'weights': np.array([1.0, 1.5, 2.0, 2.5]),
          'thresholds': [0.5],
          'expected_tp': np.array([12.0]),
          'expected_tn': np.array([4.0]),
          'expected_fp': np.array([14.0]),
          'expected_fn': np.array([5.0]),
      },
      {
          'testcase_name': 'unweighted_thresholds',
          'predictions': np.array([
              [0.9, 0.2, 0.8, 0.1],
              [0.2, 0.9, 0.7, 0.6],
              [0.1, 0.2, 0.4, 0.3],
              [0.0, 1.0, 0.7, 0.3],
          ]),
          'labels': np.array([
              [0, 1, 1, 0],
              [1, 0, 0, 0],
              [0, 0, 0, 0],
              [1, 1, 1, 1],
          ]),
          'weights': None,
          'thresholds': [0.15, 0.5, 0.85],
          'expected_tp': np.array([6.0, 3.0, 1.0]),
          'expected_tn': np.array([2.0, 5.0, 7.0]),
          'expected_fp': np.array([7.0, 4.0, 2.0]),
          'expected_fn': np.array([1.0, 4.0, 6.0]),
      },
      {
          'testcase_name': 'weighted_thresholds',
          'predictions': np.array([
              [0.9, 0.2, 0.8, 0.1],
              [0.2, 0.9, 0.7, 0.6],
              [0.1, 0.2, 0.4, 0.3],
              [0.0, 1.0, 0.7, 0.3],
          ]),
          'labels': np.array([
              [0, 1, 1, 0],
              [1, 0, 0, 0],
              [0, 0, 0, 0],
              [1, 1, 1, 1],
          ]),
          'weights': np.array([
              [1.0, 2.0, 3.0, 5.0],
              [7.0, 11.0, 13.0, 17.0],
              [19.0, 23.0, 29.0, 31.0],
              [5.0, 15.0, 10.0, 0],
          ]),
          'thresholds': [0.15, 0.5, 0.85],
          'expected_tp': np.array([37.0, 28.0, 15.0]),
          'expected_tn': np.array([24.0, 107.0, 137.0]),
          'expected_fp': np.array([125.0, 42.0, 12.0]),
          'expected_fn': np.array([5.0, 14.0, 27.0]),
      },
  )
  def test_estimate_confusion_matrix(
      self,
      predictions: jax.Array,
      labels: jax.Array,
      weights: jax.Array | None,
      thresholds: Sequence[float],
      expected_tp: jax.Array,
      expected_tn: jax.Array,
      expected_fp: jax.Array,
      expected_fn: jax.Array,
  ):
    tp, tn, fp, fn = confusion_metrics.estimate_confusion_matrix(
        predictions=predictions,
        labels=labels,
        weights=weights,
        thresholds=thresholds,
    )
    np.testing.assert_allclose(expected_tp, tp)
    np.testing.assert_allclose(expected_tn, tn)
    np.testing.assert_allclose(expected_fp, fp)
    np.testing.assert_allclose(expected_fn, fn)

  @parameterized.named_parameters(
      {
          'testcase_name': 'unweighted',
          'y_true': np.array([0, 1, 1, 0]),
          'y_pred': np.array([1, 0, 1, 0]),
          'weights': None,
          'thresholds': [0.5],
          'expected_outputs': 0.5,
      },
      {
          'testcase_name': 'weighted',
          'y_true': np.array([[0, 1, 1, 0], [1, 0, 0, 1]]),
          'y_pred': np.array([[1, 0, 1, 0], [1, 0, 1, 0]]),
          'weights': np.array([[1, 2, 3, 4], [4, 3, 2, 1]]),
          'thresholds': [0.5],
          'expected_outputs': (3.0 + 4.0) / ((1.0 + 3.0) + (4.0 + 2.0)),
      },
      {
          'testcase_name': 'div_by_zero',
          'y_true': np.array([0, 0, 0, 0]),
          'y_pred': np.array([0, 0, 0, 0]),
          'weights': None,
          'thresholds': [0.5],
          'expected_outputs': 0.0,
      },
      {
          'testcase_name': 'unweighted_thresholds',
          'y_true': np.array([0, 1, 1, 0]),
          'y_pred': np.array([1, 0, 0.6, 0]),
          'weights': None,
          'thresholds': [0.5, 0.7],
          'expected_outputs': [0.5, 0.0],
      },
      {
          'testcase_name': 'weighted_thresholds',
          'y_true': np.array([[0, 1], [1, 0]]),
          'y_pred': np.array([[1, 0], [0.6, 0]], dtype='float32'),
          'weights': np.array([[4, 0], [3, 1]], dtype='float32'),
          'thresholds': [0.5, 1.0],
          'expected_outputs': [(0 + 3.0) / ((0 + 3.0) + (4.0 + 0.0)), 0.0],
      },
  )
  def test_precision(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      thresholds: Sequence[float],
      expected_outputs: float | Sequence[float],
  ):
    precision = confusion_metrics.precision(
        y_true, y_pred, weights, threshold=thresholds
    )
    np.testing.assert_allclose(expected_outputs, precision.compute())
    np.testing.assert_allclose(expected_outputs, precision.localize().compute())

  @parameterized.named_parameters(
      {
          'testcase_name': 'unweighted',
          'y_true': np.array([0, 1, 1, 0]),
          'y_pred': np.array([1, 0, 1, 0]),
          'weights': None,
          'thresholds': [0.5],
          'expected_outputs': 0.5,
      },
      {
          'testcase_name': 'weighted',
          'y_true': np.array([[0, 1, 1, 0], [1, 0, 0, 1]]),
          'y_pred': np.array([[1, 0, 1, 0], [0, 1, 0, 1]]),
          'weights': np.array([[1, 2, 3, 4], [4, 3, 2, 1]]),
          'thresholds': [0.5],
          'expected_outputs': (3.0 + 1.0) / ((2.0 + 3.0) + (4.0 + 1.0)),
      },
      {
          'testcase_name': 'div_by_zero',
          'y_true': np.array([0, 0, 0, 0]),
          'y_pred': np.array([0, 0, 0, 0]),
          'weights': None,
          'thresholds': [0.5],
          'expected_outputs': 0.0,
      },
      {
          'testcase_name': 'unweighted_thresholds',
          'y_true': np.array([0, 1, 1, 0]),
          'y_pred': np.array([1, 0, 0.6, 0]),
          'weights': None,
          'thresholds': [0.5, 0.7],
          'expected_outputs': [0.5, 0.0],
      },
      {
          'testcase_name': 'weighted_thresholds',
          'y_true': np.array([[0, 1], [1, 0]]),
          'y_pred': np.array([[1, 0], [0.6, 0]], dtype='float32'),
          'weights': np.array([[1, 4], [3, 2]], dtype='float32'),
          'thresholds': [0.5, 1.0],
          'expected_outputs': [(0 + 3.0) / ((0 + 3.0) + (4.0 + 0.0)), 0.0],
      },
  )
  def test_recall(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      thresholds: Sequence[float],
      expected_outputs: float | Sequence[float],
  ):
    recall = confusion_metrics.recall(
        y_true, y_pred, weights, threshold=thresholds
    )
    np.testing.assert_allclose(expected_outputs, recall.compute())
    np.testing.assert_allclose(expected_outputs, recall.localize().compute())

  @parameterized.named_parameters({
      'testcase_name': 'unweighted',
      'y_true': np.array([
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 0],
          [1, 0, 0],
          [0, 0, 1],
      ]),
      'y_pred': np.array([
          [0.9, 0.1, 0],
          [0.2, 0.6, 0.2],
          [0, 0, 1],
          [0.4, 0.3, 0.3],
          [0, 0.9, 0.1],
          [0, 0, 1],
      ]),
      'weights': None,
      'thresholds': [0.5],
      'expected_outputs': 0.727,
  })
  def test_f1_score(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      thresholds: Sequence[float],
      expected_outputs: float,
  ):
    f1 = confusion_metrics.f1_score(
        y_true, y_pred, weights, threshold=thresholds
    )
    np.testing.assert_allclose(expected_outputs, f1.compute(), rtol=1e-3)
    np.testing.assert_allclose(
        expected_outputs, f1.localize().compute(), rtol=1e-3
    )

  @parameterized.named_parameters(
      {
          'testcase_name': 'weighted',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': np.array([0, 0.5, 0.3, 0.9], dtype='float32'),
          'weights': np.array([1, 2, 3, 4]),
          'num_thresholds': 3,
          'from_logits': False,
          # auc = (slope / Total Pos) * [dTP - intercept * log(Pb/Pa)]
          # tp = [7, 4, 0], fp = [3, 0, 0], fn = [0, 3, 7], tn = [0, 3, 3]
          # P = tp + fp = [10, 4, 0]
          # dTP = [7-4, 4-0] = [3, 4]
          # dP = [10-4, 4-0] = [6, 4]
          # slope = dTP/dP = [0.5, 1]
          # intercept = (TPa+(slope*Pa) = [(4 - 0.5*4), (0 - 1*0)] = [2, 0]
          # (Pb/Pa) = (Pb/Pa) if Pb > 0 AND Pa > 0 else 1 = [10/4,4/0] = [2.5,1]
          # auc * TotalPos = [(0.5 * (3 + 2 * log(2.5))), (1 * (4 + 0))]
          #                = [2.416, 4]
          # auc = [2.416, 4]/(tp[1:]+fn[1:])
          'expected_outputs': 2.416 / 7 + 4 / 7,
      },
      {
          'testcase_name': 'weighted_negative',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': np.array([0, 0.5, 0.3, 0.9], dtype='float32'),
          'weights': np.array([-1, -2, -3, -4]),
          'num_thresholds': 3,
          'from_logits': False,
          # Divisor in auc formula is max(tp[1:]+fn[1:], 0), which is all zeros
          # because the all values in tp and fn are negative, divide_no_nan will
          # produce all zeros.
          'expected_outputs': 0.0,
      },
  )
  def test_aucpr(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      num_thresholds: int,
      from_logits: bool,
      expected_outputs: float,
  ):
    aucpr = confusion_metrics.aucpr(
        y_true,
        y_pred,
        weights,
        from_logits=from_logits,
        num_thresholds=num_thresholds,
    )
    np.testing.assert_allclose(expected_outputs, aucpr.compute(), rtol=1e-3)
    np.testing.assert_allclose(
        expected_outputs, aucpr.localize().compute(), rtol=1e-3
    )

  @parameterized.named_parameters(
      {
          'testcase_name': 'unweighted_all_correct',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': np.array([0, 0, 1, 1]),
          'weights': None,
          'num_thresholds': 3,
          'from_logits': False,
          'expected_outputs': 1.0,
      },
      {
          'testcase_name': 'unweighted',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': np.array([0, 0.5, 0.3, 0.9]),
          'weights': None,
          'num_thresholds': 3,
          'from_logits': False,
          # tp = [2, 1, 0], fp = [2, 0, 0], fn = [0, 1, 2], tn = [0, 2, 2]
          # recall = [2/2, 1/(1+1), 0] = [1, 0.5, 0]
          # fp_rate = [2/2, 0, 0] = [1, 0, 0]
          # heights = [(1 + 0.5)/2, (0.5 + 0)/2] = [0.75, 0.25]
          # widths = [(1 - 0), (0 - 0)] = [1, 0]
          # aucroc = 0.75 * 1 + 0.25 * 0
          'expected_outputs': 0.75,
      },
      {
          'testcase_name': 'unweighted_from_logits',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': -np.log(1.0 / (np.array([0, 0.5, 0.3, 0.9]) + 1e-12) - 1.0),
          'weights': None,
          'num_thresholds': 3,
          'from_logits': True,
          'expected_outputs': 0.75,  # Same as unweighted case.
      },
      {
          'testcase_name': 'weighted',
          'y_true': np.array([0, 0, 1, 1]),
          'y_pred': np.array([0, 0.5, 0.3, 0.9]),
          'weights': np.array([1, 2, 3, 4]),
          'num_thresholds': 3,
          'from_logits': False,
          # tp = [7, 4, 0], fp = [3, 0, 0], fn = [0, 3, 7], tn = [0, 3, 3]
          # recall = [7/7, 4/(4+3), 0] = [1, 0.571, 0]
          # fp_rate = [3/3, 0, 0] = [1, 0, 0]
          # heights = [(1 + 0.571)/2, (0.571 + 0)/2] = [0.7855, 0.2855]
          # widths = [(1 - 0), (0 - 0)] = [1, 0]
          # aucroc = 0.7855 * 1 + 0.2855 * 0
          'expected_outputs': 0.7855,
      },
  )
  def test_aucroc(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      num_thresholds: int,
      from_logits: bool,
      expected_outputs: float,
  ):
    aucroc = confusion_metrics.aucroc(
        y_true,
        y_pred,
        weights,
        from_logits=from_logits,
        num_thresholds=num_thresholds,
    )
    print(aucroc)
    np.testing.assert_allclose(expected_outputs, aucroc.compute(), rtol=1e-3)
    np.testing.assert_allclose(
        expected_outputs, aucroc.localize().compute(), rtol=1e-3
    )

  @parameterized.named_parameters(
      {
          'testcase_name': 'unweighted_high_recall',
          'y_true': np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
          'y_pred': np.array(
              [0.0, 0.1, 0.2, 0.5, 0.6, 0.2, 0.5, 0.6, 0.8, 0.9]
          ),
          'weights': None,
          'recall': 0.8,
          'expected_outputs': 2.0 / 3,
      },
      {
          'testcase_name': 'unweighted_low_recall',
          'y_true': np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
          'y_pred': np.array(
              [0.0, 0.1, 0.2, 0.5, 0.6, 0.2, 0.5, 0.6, 0.8, 0.9]
          ),
          'weights': None,
          'recall': 0.6,
          'expected_outputs': 0.75,
      },
      {
          'testcase_name': 'weighted',
          'y_true': np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
          'y_pred': np.array(
              [0.0, 0.1, 0.2, 0.5, 0.6, 0.2, 0.5, 0.6, 0.8, 0.9]
          ),
          'weights': np.array([2, 1, 2, 1, 2, 1, 2, 2, 1, 2]),
          'recall': 7.0 / 8,
          'expected_outputs': 0.7,
      },
  )
  def test_prediction_at_recall(
      self,
      y_true: jax.Array,
      y_pred: jax.Array,
      weights: jax.Array | None,
      recall: float,
      expected_outputs: float | Sequence[float],
  ):
    precision_at_recall = confusion_metrics.precision_at_recall(
        y_true, y_pred, weights=weights, recall=recall
    )
    np.testing.assert_allclose(
        expected_outputs, precision_at_recall.compute(), rtol=1e-3
    )
    np.testing.assert_allclose(
        expected_outputs, precision_at_recall.localize().compute(), rtol=1e-3
    )


if __name__ == '__main__':
  absltest.main()
