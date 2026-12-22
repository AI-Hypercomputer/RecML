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
"""Mini benchmarks for binary_cross_entropy_ops.

These benchmarks run hundreds of steps on a large vocabulary, so they are
considerably slower than the correctness tests in
`binary_cross_entropy_ops_test.py`. The corresponding BUILD target is tagged
`manual` so that it does not slow down presubmit TAP and only runs in
post-submit.

Each test method times one loss implementation on one benchmark case, and the
BUILD target has one shard per test method. The implementations and the cases
therefore never share a process, so HBM fragmentation and run order cannot
carry over from one measurement to the next. Select the case with
`--test_arg=--benchmark_case=<case>`.
"""

from collections.abc import Callable
import dataclasses
import time
from typing import Any

from absl import flags
from absl import logging
from absl.testing import absltest
import jax
import jax.numpy as jnp
import keras
from recml.core.ops import binary_cross_entropy_ops

_NUM_STEPS = 500
_WARMUP_STEPS = 3
_BLOCK_V = 4096


@dataclasses.dataclass(frozen=True)
class _Case:
  """Shapes of one benchmark case."""

  batch: int
  seq_len: int
  vocab_size: int
  hidden_dim: int
  num_labels: int

  @property
  def num_tokens(self) -> int:
    return self.batch * self.seq_len


_CASES = {
    'case_1': _Case(32, 32, 100_000, 128, 8),
    'case_2': _Case(32, 32, 200_000, 128, 8),
    'case_3': _Case(128, 128, 100_000, 128, 8),
    'case_4': _Case(192, 128, 20_000, 128, 4),
    'case_5': _Case(8, 256, 876_939, 256, 8),
    'case_6': _Case(16, 256, 876_939, 256, 8),
    'case_7': _Case(16, 512, 876_939, 256, 8),
}

_BENCHMARK_CASE = flags.DEFINE_enum(
    'benchmark_case', 'case_1', sorted(_CASES), 'The benchmark case to run.'
)
_ACTIVE_FRACTION = flags.DEFINE_float(
    'benchmark_active_fraction',
    1.0,
    'Fraction of the rows that carry a loss weight. With 1.0 the losses are'
    ' computed without weights.',
    lower_bound=0.0,
    upper_bound=1.0,
)

_Inputs = tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]
_LossFn = Callable[[jax.Array, jax.Array], jax.Array]
_TimedFn = Callable[[jax.Array, jax.Array], Any]


def _make_inputs(case: _Case, active_fraction: float) -> _Inputs:
  """Returns random (activations, embeddings, targets, weights) inputs."""
  key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(42), 3)

  activations = jax.random.normal(
      key_act, (case.batch, case.seq_len, case.hidden_dim)
  )
  embeddings = jax.random.normal(key_emb, (case.vocab_size, case.hidden_dim))
  targets = jax.random.randint(
      key_tgt, (case.batch, case.seq_len, case.num_labels), 0, case.vocab_size
  )
  weights = None
  if active_fraction < 1.0:
    num_active = round(case.num_tokens * active_fraction)
    weights = jnp.reshape(
        (jnp.arange(case.num_tokens) < num_active).astype(jnp.float32),
        (case.batch, case.seq_len),
    )
  return activations, embeddings, targets, weights


def _matmul_flops(case: _Case, num_matmuls: int) -> float:
  """Returns the FLOPs of `num_matmuls` matmuls of activations and table.

  The loss needs three matmuls between the `[N, D]` activations `A` and the
  `[V, D]` table `E`: the logits `A @ E.T`, and, with `G` the `[N, V]`
  derivative of the loss by the logits, the gradients `G @ E` and `G.T @ A`.
  Each one multiplies and adds `N * V * D` pairs of numbers, which is
  `2 * N * V * D` FLOPs.

  The elementwise work on the logits (`O(N * V)`) and the positive-target
  terms (`O(N * L * D)`) are much smaller and are not counted. The count is
  over all `N` rows, also when an implementation skips rows without a loss
  weight.

  Args:
    case: The benchmark case.
    num_matmuls: How many of these matmuls the measured function runs.
      Value-and-grad runs 3 with the Keras loss, which keeps the logits for the
      backward pass, and 4 with Cut BCE and FlashBCE, whose backward pass
      computes the logits again instead of keeping them.
  """
  return 2.0 * num_matmuls * case.num_tokens * case.vocab_size * case.hidden_dim


def _benchmark(
    name: str,
    fn: _TimedFn,
    activations: jax.Array,
    embeddings: jax.Array,
    flops: float,
) -> float:
  """Compiles `fn` and returns its average step time in seconds."""
  logging.info('Compiling %s...', name)
  t0 = time.perf_counter()
  compiled = jax.jit(fn).lower(activations, embeddings).compile()
  compile_s = time.perf_counter() - t0
  memory = compiled.memory_analysis()
  temp_mb = -1.0 if memory is None else memory.temp_size_in_bytes / 1e6

  for _ in range(_WARMUP_STEPS):
    jax.block_until_ready(compiled(activations, embeddings))

  logging.info('Benchmarking %s (%d steps)...', name, _NUM_STEPS)
  t0 = time.perf_counter()
  for _ in range(_NUM_STEPS):
    jax.block_until_ready(compiled(activations, embeddings))
  step_time = (time.perf_counter() - t0) / _NUM_STEPS
  logging.info(
      'BENCH_RESULT | dev=%s | %s | ms=%.4f | tflops=%.2f | temp_mb=%.2f | '
      'compile_s=%.2f',
      jax.devices()[0].device_kind,
      name,
      step_time * 1000,
      flops / step_time / 1e12,
      temp_mb,
      compile_s,
  )
  return step_time


class BinaryCrossEntropyOpsBenchmarkTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU benchmark.')

  def _benchmark_loss_and_grad(
      self,
      loss_name: str,
      loss_fn: _LossFn,
      activations: jax.Array,
      embeddings: jax.Array,
      value_and_grad_matmuls: int,
  ):
    """Times value-and-grad of `loss_fn`."""
    case_name = _BENCHMARK_CASE.value
    case = _CASES[case_name]
    try:
      # val_grad_time via jax.value_and_grad captures the full forward +
      # backward compute time. Note that Table II in the CutBCE paper
      # (https://arxiv.org/abs/2610.05559) was measured with jax.grad (which
      # lets XLA drop unused forward work), so the speedup reported there is
      # underestimated and would be more salient under jax.value_and_grad due to
      # the higher HBM burden on the Keras BCE baseline.
      val_grad_time = _benchmark(
          f'{case_name}:{loss_name}:val_grad',
          jax.value_and_grad(loss_fn, argnums=(0, 1)),
          activations,
          embeddings,
          _matmul_flops(case, value_and_grad_matmuls),
      )
    except jax.errors.JaxRuntimeError as e:
      if 'RESOURCE_EXHAUSTED' not in str(e):
        raise
      logging.info(
          'BENCH_OOM | dev=%s | %s:%s',
          jax.devices()[0].device_kind,
          case_name,
          loss_name,
      )
      return
    self.assertGreater(val_grad_time, 0.0)

  def test_mini_benchmark_keras(self):
    case = _CASES[_BENCHMARK_CASE.value]
    try:
      activations, embeddings, targets, weights = _make_inputs(
          case, _ACTIVE_FRACTION.value
      )
      # Convert targets to multi-hot for Keras.
      rows = jnp.arange(case.num_tokens)[:, None]
      multi_hot = jnp.reshape(
          jnp.zeros((case.num_tokens, case.vocab_size), dtype=jnp.float32)
          .at[rows, jnp.reshape(targets, (case.num_tokens, -1))]
          .set(1.0),
          (case.batch, case.seq_len, case.vocab_size),
      )
      jax.block_until_ready(multi_hot)
    except jax.errors.JaxRuntimeError as e:
      if 'RESOURCE_EXHAUSTED' not in str(e):
        raise
      logging.info(
          'BENCH_OOM | dev=%s | %s:keras',
          jax.devices()[0].device_kind,
          _BENCHMARK_CASE.value,
      )
      return

    def run_keras(act, emb):
      logits = jnp.matmul(act, emb.T)  # (B, N, V)
      loss_per_token = keras.losses.binary_crossentropy(
          multi_hot, logits, from_logits=True
      )
      if weights is None:
        return jnp.mean(loss_per_token)
      return jnp.sum(loss_per_token * weights) / (
          jnp.sum(weights) + binary_cross_entropy_ops.EPS
      )

    self._benchmark_loss_and_grad(
        'keras', run_keras, activations, embeddings, value_and_grad_matmuls=3
    )

  def test_mini_benchmark_cut_bce(self):
    case = _CASES[_BENCHMARK_CASE.value]
    activations, embeddings, targets, weights = _make_inputs(
        case, _ACTIVE_FRACTION.value
    )

    def run_cut(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act,
          emb,
          targets,
          weights=weights,
          block_v=_BLOCK_V,
          optimize_large_l=True,
      )

    self._benchmark_loss_and_grad(
        'cutbce', run_cut, activations, embeddings, value_and_grad_matmuls=4
    )

  def test_mini_benchmark_flash_bce(self):
    case = _CASES[_BENCHMARK_CASE.value]
    activations, embeddings, targets, weights = _make_inputs(
        case, _ACTIVE_FRACTION.value
    )

    def run_flash(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act,
          emb,
          targets,
          weights=weights,
          block_v=_BLOCK_V,
          optimize_large_l=True,
          use_flash_bce=True,
      )

    self._benchmark_loss_and_grad(
        'flashbce', run_flash, activations, embeddings, value_and_grad_matmuls=4
    )


if __name__ == '__main__':
  absltest.main()
