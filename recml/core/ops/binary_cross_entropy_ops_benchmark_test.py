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
"""

from collections.abc import Callable
import time
from typing import Any

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import keras
from recml.core.ops import binary_cross_entropy_ops

_WARMUP_STEPS = 3


def _benchmark_callable(
    label: str,
    fn: Callable[[jax.Array, jax.Array], Any],
    activations: jax.Array,
    embeddings: jax.Array,
    num_steps: int,
    flops: float,
) -> float:
  """Compiles and times `fn`, logging latency, TFLOP/s, and temp HBM."""
  t0 = time.perf_counter()
  compiled = jax.jit(fn).lower(activations, embeddings).compile()
  mem = compiled.memory_analysis()
  temp_mb = -1.0 if mem is None else mem.temp_size_in_bytes / 1e6
  for _ in range(_WARMUP_STEPS):
    jax.block_until_ready(compiled(activations, embeddings))
  compile_s = time.perf_counter() - t0

  t0 = time.perf_counter()
  for _ in range(num_steps):
    jax.block_until_ready(compiled(activations, embeddings))
  step_ms = (time.perf_counter() - t0) * 1000.0 / num_steps
  tflops = (flops / (step_ms * 1e-3)) / 1e12
  logging.info(
      'BENCH_RESULT | dev=%s | %s | ms=%.4f | tflops=%.2f | temp_mb=%.2f | '
      'compile_s=%.2f',
      jax.devices()[0].device_kind,
      label,
      step_ms,
      tflops,
      temp_mb,
      compile_s,
  )
  return step_ms


class BinaryCrossEntropyOpsBenchmarkTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU benchmark.')

  @parameterized.named_parameters(
      ('paper_32x32_v100k', 32, 32, 100_000, 128, 8, 500, 4096, None, True),
      ('paper_32x32_v200k', 32, 32, 200_000, 128, 8, 500, 4096, None, True),
      (
          'paper_128x128_v100k',
          128,
          128,
          100_000,
          128,
          8,
          200,
          4096,
          None,
          False,
      ),
      ('design_192x128_v20k', 192, 128, 20_000, 128, 4, 200, 4096, None, False),
      ('yambda_8x256_v877k', 8, 256, 876_939, 256, 8, 100, 4096, None, False),
      ('yambda_16x256_v877k', 16, 256, 876_939, 256, 8, 80, 4096, None, False),
      ('yambda_16x512_v877k', 16, 512, 876_939, 256, 8, 50, 4096, None, False),
      ('gum_16x80_v121k', 16, 80, 121_088, 256, 64, 150, 5504, None, False),
  )
  def test_benchmark_shape(
      self,
      batch: int,
      seq_len: int,
      vocab_size: int,
      hidden_dim: int,
      num_labels: int,
      num_steps: int,
      block_v: int,
      block_n: int | None,
      run_keras: bool,
  ):
    case = self._testMethodName.removeprefix('test_benchmark_shape_')
    k_act, k_emb, k_tgt = jax.random.split(jax.random.PRNGKey(42), 3)
    activations = jax.random.normal(
        k_act, (batch, seq_len, hidden_dim), dtype=jnp.float32
    )
    embeddings = jax.random.normal(
        k_emb, (vocab_size, hidden_dim), dtype=jnp.float32
    )
    targets = jax.random.randint(
        k_tgt, (batch, seq_len, num_labels), 0, vocab_size, dtype=jnp.int32
    )
    jax.block_until_ready((activations, embeddings, targets))
    fwd_flops = 2.0 * batch * seq_len * vocab_size * hidden_dim
    bwd_flops = 3.0 * fwd_flops

    if run_keras:
      try:
        multi_hot = jnp.max(
            jax.nn.one_hot(targets, vocab_size, axis=-1), axis=-2
        )
        jax.block_until_ready(multi_hot)
        run_keras_fn = lambda a, e: jnp.mean(
            keras.losses.binary_crossentropy(
                multi_hot, jnp.matmul(a, e.T), from_logits=True
            )
        )
        _benchmark_callable(
            f'{case}:keras:fwd_bwd',
            jax.grad(run_keras_fn, argnums=(0, 1)),
            activations,
            embeddings,
            num_steps,
            bwd_flops,
        )
      except Exception as err:  # pylint: disable=broad-exception-caught
        logging.warning('Keras OOM/failed on %s: %s', case, err)

    bce_fn = binary_cross_entropy_ops.cut_binary_cross_entropy
    run_cut = lambda a, e: bce_fn(
        a, e, targets, block_v=block_v, block_n=block_n, optimize_large_l=True
    )
    ms_fwd = _benchmark_callable(
        f'{case}:flashbce:fwd',
        run_cut,
        activations,
        embeddings,
        num_steps,
        fwd_flops,
    )
    ms_bwd = _benchmark_callable(
        f'{case}:flashbce:grad',
        jax.grad(run_cut, argnums=(0, 1)),
        activations,
        embeddings,
        num_steps,
        bwd_flops,
    )
    ms_vg = _benchmark_callable(
        f'{case}:flashbce:val_grad',
        jax.value_and_grad(run_cut, argnums=(0, 1)),
        activations,
        embeddings,
        num_steps,
        bwd_flops,
    )
    self.assertGreater(min(ms_fwd, ms_bwd, ms_vg), 0.0)


if __name__ == '__main__':
  absltest.main()
