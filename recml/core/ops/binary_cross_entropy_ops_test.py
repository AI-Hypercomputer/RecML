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
"""Tests for binary_cross_entropy_ops."""

from collections.abc import Sequence
import types
from typing import Any
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import keras
import numpy as np
from recml.core.ops import binary_cross_entropy_ops

_BYTES_IN_MB = 1024 * 1024

P = jax.sharding.PartitionSpec


def _keras_bce(activations, embeddings, targets, weights=None):
  """Keras reference implementation that materializes the full logits matrix."""
  vocab_size = embeddings.shape[0]
  logits = jnp.matmul(activations, embeddings.T)  # (B, N, V)

  # targets: (B, N, L) -> multi_hot: (B, N, V)
  one_hot = jax.nn.one_hot(targets, vocab_size, axis=-1)  # (B, N, L, V)
  multi_hot = jnp.max(one_hot, axis=-2)  # (B, N, V)
  # Keras requires identical shapes, so broadcast targets over any leading dims
  # of the activations.
  multi_hot = jnp.broadcast_to(multi_hot, logits.shape)

  # Keras averages the per-class BCE over the last (vocab) axis.
  loss_per_target = keras.losses.binary_crossentropy(
      multi_hot, logits, from_logits=True
  )  # (B, N)

  if weights is not None:
    loss_per_target = loss_per_target * weights
    weight_sum = jnp.sum(weights)
  else:
    weight_sum = np.prod(activations.shape[:-1])

  loss = jnp.sum(loss_per_target) / (weight_sum + 1e-8)
  return loss, loss_per_target


class BinaryCrossEntropyOpsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform == 'tpu':

      vmem = pltpu.get_tpu_info().vmem_capacity_bytes
      logging.info(
          'VMEM capacity: %d bytes (%.2f MiB)',
          vmem,
          vmem / _BYTES_IN_MB,
      )

  def test_get_sharding(self):
    class ObjWithSharding:
      sharding = 'dummy_sharding_1'

    class ObjWithAvalSharding:

      class Aval:
        sharding = 'dummy_sharding_2'

      aval = Aval()

    class ObjWithAvalWithoutSharding:

      class Aval:
        pass

      aval = Aval()

    class ObjWithNoSharding:
      pass

    self.assertEqual(
        binary_cross_entropy_ops._get_sharding(ObjWithSharding()),
        'dummy_sharding_1',
    )
    self.assertEqual(
        binary_cross_entropy_ops._get_sharding(ObjWithAvalSharding()),
        'dummy_sharding_2',
    )
    self.assertIsNone(
        binary_cross_entropy_ops._get_sharding(ObjWithAvalWithoutSharding())
    )
    self.assertIsNone(
        binary_cross_entropy_ops._get_sharding(ObjWithNoSharding())
    )

  def test_get_mxu_size(self):
    """Fails on new TPU generations if _get_mxu_size is not explicitly extended."""
    if jax.devices()[0].platform != 'tpu':
      self.assertEqual(binary_cross_entropy_ops._get_mxu_size(), 128)
    else:
      mxu_size = binary_cross_entropy_ops._get_mxu_size()
      self.assertIn(mxu_size, (128, 256))

  # --- `block_v` selection: per-device token estimate. ---
  # These are direct unit tests on `_local_tokens` / `_auto_block_v`: the
  # quantity under test is just an integer, and `jax.sharding.AbstractMesh`
  # describes meshes bigger than the single chip a unit test is given, so the
  # multi-way sharding cases are deterministic on every platform.

  def test_local_tokens_falls_back_to_device_count(self):
    activations = jnp.ones((2, 64, 32))
    # A plain array only carries a `SingleDeviceSharding`, so the shard count
    # is unknowable and we fall back to the device count.
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(activations),
        max(2 * 64 // jax.device_count(), 1),
    )

  def test_local_tokens_only_divides_by_token_axis_sharding(self):
    # B*N is sharded over 'data' only. Dividing by 'model' as well (which
    # `jax.device_count()` does) would under-estimate the local token count by
    # `d_model`x and therefore over-estimate `block_v` by the same factor.
    mesh = jax.sharding.AbstractMesh((4, 2), ('data', 'model'))
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations, mesh, P('data', None, None)
        ),
        8 * 64 // 4,
    )

  def test_local_tokens_ignores_hidden_dim_sharding(self):
    # `_replicate_hidden_dim` gathers D back before the matmul, so the logits
    # tile is [local_tokens, block_v] however D was sharded.
    mesh = jax.sharding.AbstractMesh((4, 2), ('data', 'model'))
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations, mesh, P('data', None, 'model')
        ),
        8 * 64 // 4,
    )

  def test_local_tokens_with_multiple_axes_over_tokens(self):
    mesh = jax.sharding.AbstractMesh((4, 2), ('data', 'model'))
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations, mesh, P(('data', 'model'), None, None)
        ),
        8 * 64 // 8,
    )

  def test_local_tokens_replicated_activations(self):
    # Replicated on a non-empty mesh, e.g. an eval job: every device holds all
    # the tokens.
    mesh = jax.sharding.AbstractMesh((8,), ('data',))
    activations = jnp.ones((8, 64, 32))
    for spec in (P(), P(None, None, None)):
      self.assertEqual(
          binary_cross_entropy_ops._local_tokens(activations, mesh, spec),
          8 * 64,
      )

  def test_local_tokens_pure_data_parallel(self):
    # Regression guard: the already-correct DP case must stay correct.
    mesh = jax.sharding.AbstractMesh((8,), ('data',))
    activations = jnp.ones((16, 128, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations, mesh, P('data', None, None)
        ),
        16 * 128 // 8,
    )

  def test_local_tokens_counts_leading_axis_of_4d_activations(self):
    # For `[E, B, N, D]` the vmapped logits tile is `[E, local_tokens,
    # block_v]`, so E has to be counted rather than skipped.
    mesh = jax.sharding.AbstractMesh((4,), ('data',))
    activations = jnp.ones((2, 8, 64, 32))
    for spec in (
        P(None, 'data', None, None),
        P('data', None, None, None),
    ):
      self.assertEqual(
          binary_cross_entropy_ops._local_tokens(activations, mesh, spec),
          2 * 8 * 64 // 4,
      )

  def test_local_tokens_with_spec_shorter_than_rank(self):
    mesh = jax.sharding.AbstractMesh((4,), ('data',))
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(activations, mesh, P('data')),
        8 * 64 // 4,
    )

  def test_local_tokens_unconstrained_axis_falls_back_to_device_count(self):
    mesh = jax.sharding.AbstractMesh((4,), ('data',))
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations, mesh, P(P.UNCONSTRAINED, None, None)
        ),
        max(8 * 64 // jax.device_count(), 1),
    )

  def test_local_tokens_empty_mesh_falls_back_to_device_count(self):
    activations = jnp.ones((8, 64, 32))
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(
            activations,
            jax.sharding.AbstractMesh((), ()),
            P('data', None, None),
        ),
        max(8 * 64 // jax.device_count(), 1),
    )

  def test_token_shard_count_replicated_tracer_falls_back(self):
    # Under tracing a replicated spec is indistinguishable from "sharding not
    # decided yet" (GSPMD may still shard the array), so we report `None` and
    # let the caller fall back to the device count.
    mesh = jax.sharding.AbstractMesh((4,), ('data',))
    shard_counts = []

    def f(x):
      shard_counts.append(
          binary_cross_entropy_ops._token_shard_count(x, mesh, P())
      )
      return x

    jax.eval_shape(f, jax.ShapeDtypeStruct((8, 64, 32), jnp.float32))
    self.assertIsNone(shard_counts[0])

  def test_local_tokens_with_real_mesh(self):
    if jax.device_count() < 2:
      self.skipTest(
          f'Needs >= 2 devices to be meaningful; got {jax.device_count()}.'
      )
    # 'data' is 1-way here, so the estimate must stay at the global token count
    # even though `jax.device_count()` is 2+.
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(1, jax.device_count()),
        ('data', 'model'),
    )
    activations = jax.device_put(
        jnp.ones((8, 64, 32)),
        jax.sharding.NamedSharding(mesh, P('data', None, None)),
    )
    self.assertEqual(
        binary_cross_entropy_ops._local_tokens(activations), 8 * 64
    )

  def test_local_tokens_inside_shard_map(self):
    num_devices = jax.device_count()
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ('batch',))
    local_counts = []
    explicit_counts = []
    eager_counts = []

    def per_shard_eager(local_x):
      eager_counts.append(binary_cross_entropy_ops._local_tokens(local_x))
      return local_x

    jax.shard_map(
        per_shard_eager, mesh=mesh, in_specs=P('batch'), out_specs=P('batch')
    )(jnp.ones((2 * num_devices, 64, 32)))
    self.assertEqual(eager_counts[-1], 2 * 64)

    @jax.jit
    def f(x):
      def per_shard(local_x):
        local_counts.append(binary_cross_entropy_ops._local_tokens(local_x))
        explicit_counts.append(
            binary_cross_entropy_ops._local_tokens(
                local_x, mesh, P('batch', None, None)
            )
        )
        return local_x

      return jax.shard_map(
          per_shard, mesh=mesh, in_specs=P('batch'), out_specs=P('batch')
      )(x)

    x_sharded = jax.device_put(
        jnp.ones((2 * num_devices, 64, 32)),
        jax.sharding.NamedSharding(mesh, P('batch', None, None)),
    )
    f(x_sharded)
    self.assertEqual(local_counts[-1], 2 * 64)
    self.assertEqual(explicit_counts[-1], 2 * 64)

  # --- `block_v` selection: the memory budget itself. ------------------------

  def test_auto_block_v_is_clamped_to_vocab_size(self):
    self.assertEqual(binary_cross_entropy_ops._auto_block_v(1, 256), 256)
    # Vocabularies below one MXU tile are clamped too.
    self.assertEqual(binary_cross_entropy_ops._auto_block_v(1, 64), 64)

  def test_auto_block_v_is_mxu_aligned(self):
    mxu_size = binary_cross_entropy_ops._get_mxu_size()
    block_v = binary_cross_entropy_ops._auto_block_v(1000, 1 << 20)
    self.assertEqual(block_v % mxu_size, 0)
    self.assertGreaterEqual(block_v, mxu_size)

  def test_auto_block_v_floors_at_one_mxu_tile(self):
    self.assertEqual(
        binary_cross_entropy_ops._auto_block_v(1 << 30, 1 << 20),
        binary_cross_entropy_ops._get_mxu_size(),
    )

  def test_auto_block_v_scales_inversely_with_local_tokens(self):
    # The vocab is large enough that neither value is clamped, and both stay
    # well above one MXU tile on every chip.
    vocab_size = 1 << 20
    self.assertEqual(
        binary_cross_entropy_ops._auto_block_v(64, vocab_size),
        8 * binary_cross_entropy_ops._auto_block_v(512, vocab_size),
    )

  def test_auto_block_v_scales_with_dtype_itemsize(self):
    vocab_size = 1 << 20
    self.assertEqual(
        binary_cross_entropy_ops._auto_block_v(512, vocab_size, jnp.bfloat16),
        2 * binary_cross_entropy_ops._auto_block_v(512, vocab_size),
    )

  def test_auto_block_v_handles_zero_tokens(self):
    self.assertEqual(
        binary_cross_entropy_ops._auto_block_v(0, 1 << 20),
        binary_cross_entropy_ops._auto_block_v(1, 1 << 20),
    )

  def test_cut_bce_auto_block_v(self):
    """`block_v=None` must go through `_local_tokens` / `_auto_block_v`."""
    vocab_size = 512
    activations = jnp.ones((2, 64, 32))
    embeddings = jnp.ones((vocab_size, 32))
    targets = jnp.zeros((2, 64, 2), dtype=jnp.int32)

    with mock.patch.object(
        binary_cross_entropy_ops,
        '_cut_binary_cross_entropy',
        wraps=binary_cross_entropy_ops._cut_binary_cross_entropy,
    ) as mock_fn:
      binary_cross_entropy_ops.cut_binary_cross_entropy(
          activations, embeddings, targets
      )
      config = mock_fn.call_args[0][0]

    # 128 tokens leave room for the whole vocab in the logits budget of every
    # chip, so the auto-picked block size is the (clamped) vocab size.
    self.assertEqual(config.block_v, vocab_size)
    self.assertEqual(
        config.block_v,
        binary_cross_entropy_ops._auto_block_v(
            binary_cross_entropy_ops._local_tokens(activations), vocab_size
        ),
    )

  def test_cut_bce_auto_block_v_under_mesh(self):
    """`block_v=None` with an explicit mesh and activation spec."""
    vocab_size, local_tokens = 8192, 64 * 128
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(1, jax.device_count()),
        ('data', 'model'),
    )
    act_spec = P('data', None, None)
    activations = jax.device_put(
        jnp.ones((64, 128, 32)), jax.sharding.NamedSharding(mesh, act_spec)
    )
    embeddings = jnp.ones((vocab_size, 32))
    targets = jnp.zeros((64, 128, 2), dtype=jnp.int32)

    with mock.patch.object(
        binary_cross_entropy_ops,
        '_cut_binary_cross_entropy',
        wraps=binary_cross_entropy_ops._cut_binary_cross_entropy,
    ) as mock_fn:
      binary_cross_entropy_ops.cut_binary_cross_entropy(
          activations, embeddings, targets, mesh=mesh, act_spec=act_spec
      )
      config = mock_fn.call_args[0][0]

    # 8192 tokens keep the auto-picked block size strictly between one MXU tile
    # and the vocab size on every chip, so a `d_model`-way over-division would
    # change the answer.
    self.assertEqual(
        config.block_v,
        binary_cross_entropy_ops._auto_block_v(local_tokens, vocab_size),
    )
    if jax.device_count() > 1:
      # The tokens are sharded 1-way ('data'), not `jax.device_count()`-way.
      self.assertNotEqual(
          config.block_v,
          binary_cross_entropy_ops._auto_block_v(
              local_tokens // jax.device_count(), vocab_size
          ),
      )

  def test_replicate_hidden_dim(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(1, jax.device_count()),
        ('data', 'model'),
    )
    activations = jax.device_put(
        jnp.ones((8, 64, 128)),
        jax.sharding.NamedSharding(mesh, P('data', None, 'model')),
    )
    replicated = binary_cross_entropy_ops._replicate_hidden_dim(activations)
    # Only the hidden dim is gathered; the token axes keep their sharding.
    self.assertEqual(replicated.sharding.spec, P('data', None, None))

    # A short PartitionSpec that omits trailing Nones (e.g. P('data') for 3D
    # [B, N, D]) must preserve the leading batch sharding rather than zeroing
    # out its only explicit entry.
    short_spec_activations = jax.device_put(
        jnp.ones((8, 64, 128)),
        jax.sharding.NamedSharding(mesh, P('data')),
    )
    replicated_short = binary_cross_entropy_ops._replicate_hidden_dim(
        short_spec_activations
    )
    self.assertEqual(replicated_short.sharding.spec, P('data', None, None))

  def test_replicate_hidden_dim_is_a_no_op_without_named_sharding(self):
    activations = jnp.ones((8, 64, 128))
    self.assertIs(
        binary_cross_entropy_ops._replicate_hidden_dim(activations),
        activations,
    )

  # --- Target id edge cases. -------------------------------------------------

  def test_cut_bce_ignores_out_of_range_target_ids(self):
    """Ids outside `[0, V)` carry no label; that is how padding is spelled."""
    vocab_size, block_v = 128, 64
    key_act, key_emb = jax.random.split(jax.random.PRNGKey(7))
    activations = jax.random.normal(key_act, (2, 8, 16))
    embeddings = jax.random.normal(key_emb, (vocab_size, 16))

    # One real label, plus a padding slot spelled two different ways.
    real = jnp.full((2, 8, 1), 5, dtype=jnp.int32)
    negative_padded = jnp.concatenate([real, jnp.full_like(real, -1)], axis=-1)
    above_vocab_padded = jnp.concatenate(
        [real, jnp.full_like(real, vocab_size)], axis=-1
    )

    loss_reference, _ = _keras_bce(activations, embeddings, real)
    for targets in (negative_padded, above_vocab_padded):
      loss = binary_cross_entropy_ops.cut_binary_cross_entropy(
          activations, embeddings, targets, block_v=block_v
      )
      np.testing.assert_allclose(loss, loss_reference, atol=1e-5, rtol=1e-5)

  def test_cut_bce_duplicate_target_ids(self):
    """A label repeated across the L axis must not be counted twice."""
    vocab_size, block_v = 128, 64
    key_act, key_emb = jax.random.split(jax.random.PRNGKey(11))
    activations = jax.random.normal(key_act, (2, 8, 16))
    embeddings = jax.random.normal(key_emb, (vocab_size, 16))

    single = jnp.full((2, 8, 1), 5, dtype=jnp.int32)
    duplicated = jnp.full((2, 8, 3), 5, dtype=jnp.int32)

    loss_single = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations, embeddings, single, block_v=block_v
    )
    loss_duplicated = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations, embeddings, duplicated, block_v=block_v
    )
    loss_reference, _ = _keras_bce(activations, embeddings, duplicated)

    np.testing.assert_allclose(
        loss_duplicated, loss_single, atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        loss_duplicated, loss_reference, atol=1e-5, rtol=1e-5
    )

  def test_cut_bce_zero_logits(self):
    """Zero logits give log(2) per class, whatever the labels are."""
    vocab_size, block_v = 128, 64
    activations = jnp.zeros((2, 8, 16))
    embeddings = jnp.ones((vocab_size, 16))
    # A valid id, a duplicate, and both flavours of out-of-range padding.
    targets = jnp.tile(
        jnp.array([[5, 5, -1, vocab_size]], dtype=jnp.int32), (2, 8, 1)
    )

    loss = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations, embeddings, targets, block_v=block_v
    )
    np.testing.assert_allclose(loss, np.log(2.0), atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
      ('standard', 2, 256, 128, 1024, 4, 256),
      ('unaligned_seq_len', 2, 130, 128, 1024, 4, 256),
      ('unaligned_vocab', 2, 256, 128, 1000, 4, 256),
      ('single_label', 2, 256, 128, 1024, 1, 256),
      ('small_block_v', 2, 256, 128, 1024, 4, 128),
      ('small_hidden_dim', 2, 128, 64, 512, 4, 256),
  )
  def test_cut_bce_correctness(
      self, batch, seq_len, hidden_dim, vocab_size, num_labels, block_v
  ):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    key = jax.random.PRNGKey(0)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    # Keras BCE
    def run_keras(act, emb):
      loss, _ = _keras_bce(act, emb, targets)
      return loss

    grad_keras_fn = jax.jit(jax.grad(run_keras, argnums=(0, 1)))
    loss_keras = run_keras(activations, embeddings)
    g_act_keras, g_emb_keras = grad_keras_fn(activations, embeddings)

    # cut BCE
    def run_cut(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v
      )

    grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    loss_cut = run_cut(activations, embeddings)
    g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    # Compare
    np.testing.assert_allclose(loss_cut, loss_keras, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_cut, g_act_keras, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_keras, atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ('4d_act_4d_tgt_pallas', (2, 2, 128, 64), (2, 2, 128, 4), True),
      ('4d_act_3d_tgt_pallas', (3, 2, 128, 64), (2, 128, 4), True),
      ('4d_act_4d_tgt_pure_jax', (2, 2, 128, 64), (2, 2, 128, 4), False),
      ('4d_act_3d_tgt_pure_jax', (3, 2, 128, 64), (2, 128, 4), False),
  )
  def test_cut_bce_4d_correctness(self, act_shape, tgt_shape, use_pallas):
    vocab_size, block_v = 512, 256
    hidden_dim = act_shape[-1]

    key = jax.random.PRNGKey(42)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, act_shape)
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(key_tgt, tgt_shape, 0, vocab_size)

    def run_keras(act, emb):
      loss, _ = _keras_bce(act, emb, targets)
      return loss

    def run_cut(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=use_pallas
      )

    loss_keras = run_keras(activations, embeddings)
    loss_cut = run_cut(activations, embeddings)
    np.testing.assert_allclose(loss_cut, loss_keras, rtol=1e-3, atol=1e-3)

    # Test backward grad in 4D (exercises _bce_bwd_loop_fallback when
    # use_pallas=True and _bce_bwd_pure_jax's 4D scan branch when False).
    grad_keras_fn = jax.jit(jax.grad(run_keras, argnums=(0, 1)))
    grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))

    g_act_keras, g_emb_keras = grad_keras_fn(activations, embeddings)
    g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)
    np.testing.assert_allclose(g_act_cut, g_act_keras, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_keras, atol=1e-4, rtol=1e-4)

  def test_cut_bce_with_sharded_embeddings(self):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 128, 128, 512, 4
    key = jax.random.PRNGKey(0)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devices), ('devices',))
    act_sharding = jax.sharding.NamedSharding(mesh, P('devices', None, None))
    emb_sharding = jax.sharding.NamedSharding(mesh, P('devices', None))
    activations_sharded = jax.device_put(activations, act_sharding)
    embeddings_sharded = jax.device_put(embeddings, emb_sharding)

    # The embeddings must be replicated before the chunked matmul so that the
    # scan over vocab blocks does not trigger a collective per block. Assert on
    # the sharding the inner op actually receives rather than on how many
    # `with_sharding_constraint` calls were made. The activations' hidden dim
    # is replicated one level down, in `_replicate_hidden_dim`, which is
    # covered by `test_replicate_hidden_dim`.
    with mock.patch.object(
        binary_cross_entropy_ops,
        '_cut_binary_cross_entropy',
        wraps=binary_cross_entropy_ops._cut_binary_cross_entropy,
    ) as mock_fn:
      loss_cut = binary_cross_entropy_ops.cut_binary_cross_entropy(
          activations_sharded,
          embeddings_sharded,
          targets,
          block_v=256,
      )
      _, inner_activations, inner_embeddings, _ = mock_fn.call_args[0]

    self.assertEqual(inner_embeddings.sharding.spec, P())
    self.assertTrue(inner_embeddings.sharding.is_fully_replicated)
    # The token axes keep their sharding; only the vocab axis is gathered.
    self.assertEqual(inner_activations.sharding.spec, P('devices', None, None))

    # Sharding must not change the answer.
    loss_keras, _ = _keras_bce(activations, embeddings, targets)
    np.testing.assert_allclose(loss_cut, loss_keras, atol=1e-5, rtol=1e-5)

    def run_cut(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=256
      )

    # Same for the backward pass: assert the gradients, not that a sharding
    # constraint was called. Here the shardings are inferred from the input
    # arrays; the explicit mesh / act_spec / emb_spec path is covered by
    # `test_cut_bce_sharded_backward`.
    grad_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    g_act, g_emb = grad_fn(activations_sharded, embeddings_sharded)
    g_act_ref, g_emb_ref = grad_fn(activations, embeddings)

    np.testing.assert_allclose(g_act, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb, g_emb_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ('pure_jax', False),
      ('pallas', True),
  )
  def test_cut_bce_sharded_backward(self, use_pallas):
    """Covers the backward pass when embeddings are vocab-sharded.

    `block_v` is chosen against the *global* vocab, but under
    `_bce_bwd_sharded`'s shard_map each shard only holds `vocab_size /
    num_devices` rows, so the local `block_v` must be clamped and the loss
    normalization must still use the global vocab size.
    """
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')
    if jax.device_count() < 2:
      self.skipTest(
          'Needs >= 2 devices to make the local vocab smaller than block_v; '
          f'got {jax.device_count()}.'
      )

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 128, 128, 512, 4
    # Equal to the global vocab, so every shard is strictly smaller.
    block_v = vocab_size

    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(0), 3)
    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    # Separate mesh axes: reusing one axis for both batch and vocab sharding
    # makes `_bce_bwd_sharded`'s dp_axes/psum bookkeeping incoherent.
    num_vocab_shards = jax.device_count()
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(1, num_vocab_shards),
        ('data', 'model'),
    )
    act_spec = P('data', None, None)
    emb_spec = P('model', None)

    def run_cut(act, emb, **kwargs):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=use_pallas, **kwargs
      )

    # Passing mesh/act_spec/emb_spec is what forces `_bce_bwd_sharded` down the
    # shard_map branch, where each shard sees only `vocab_size / num_devices`
    # embedding rows.
    grad_sharded_fn = jax.jit(
        jax.grad(
            lambda a, e: run_cut(
                a, e, mesh=mesh, act_spec=act_spec, emb_spec=emb_spec
            ),
            argnums=(0, 1),
        )
    )
    grad_ref_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))

    g_act_sharded, g_emb_sharded = grad_sharded_fn(
        jax.device_put(activations, jax.sharding.NamedSharding(mesh, act_spec)),
        jax.device_put(embeddings, jax.sharding.NamedSharding(mesh, emb_spec)),
    )
    g_act_ref, g_emb_ref = grad_ref_fn(activations, embeddings)

    # Catches two vocab-sharding regressions: without the `block_v` clamp the
    # chunk slice asks for more rows than a shard holds, and without the
    # `global_vocab` normalization the gradients come back scaled by the number
    # of vocab shards.
    np.testing.assert_allclose(g_act_sharded, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_sharded, g_emb_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ('hidden_sharded_empty_emb_spec', P('data', None, 'model'), P()),
      ('short_act_spec_none_emb_spec', P('data'), None),
  )
  def test_cut_bce_sharded_backward_hidden_dim_and_short_specs(
      self, act_spec, emb_spec
  ):
    """Covers hidden-dim activation sharding, short act_spec, and None/P() emb_spec."""
    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 64, 128, 256, 4
    block_v = 128

    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(7), 3)
    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(jax.device_count(), 1),
        ('data', 'model'),
    )

    def run_cut(act, emb, **kwargs):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=False, **kwargs
      )

    grad_sharded_fn = jax.jit(
        jax.grad(
            lambda a, e: run_cut(
                a, e, mesh=mesh, act_spec=act_spec, emb_spec=emb_spec
            ),
            argnums=(0, 1),
        )
    )
    grad_ref_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))

    emb_put_spec = emb_spec if emb_spec is not None else P()
    g_act_sharded, g_emb_sharded = grad_sharded_fn(
        jax.device_put(activations, jax.sharding.NamedSharding(mesh, act_spec)),
        jax.device_put(
            embeddings, jax.sharding.NamedSharding(mesh, emb_put_spec)
        ),
    )
    g_act_ref, g_emb_ref = grad_ref_fn(activations, embeddings)

    np.testing.assert_allclose(g_act_sharded, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_sharded, g_emb_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ('exact_multiple_of_chunk_n', 128),
      ('unaligned_padded_to_chunk_n', 130),
  )
  def test_cut_bce_correctness_large_sequence(self, seq_len):
    # Force chunk_n=128 so `n = batch * seq_len` (256 or 260) exceeds `chunk_n`
    # on every platform and exercises both the exact-multiple (`padded_n == n`)
    # and padded (`padded_n > n`) branches of `_bce_bwd_pallas_chunked_n`.
    batch, hidden_dim, vocab_size, num_labels = 2, 128, 256, 4
    block_v = 128

    key = jax.random.PRNGKey(42)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    # Keras BCE
    def run_keras(act, emb):
      loss, _ = _keras_bce(act, emb, targets)
      return loss

    grad_keras_fn = jax.jit(jax.grad(run_keras, argnums=(0, 1)))
    loss_keras = run_keras(activations, embeddings)
    g_act_keras, g_emb_keras = grad_keras_fn(activations, embeddings)

    # cut BCE
    def run_cut(act, emb):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v
      )

    with mock.patch.object(
        binary_cross_entropy_ops, '_max_safe_chunk_n', return_value=128
    ):
      grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
      loss_cut = run_cut(activations, embeddings)
      g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    # Compare
    np.testing.assert_allclose(loss_cut, loss_keras, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_cut, g_act_keras, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_keras, atol=1e-4, rtol=1e-4)

  def test_cut_bce_use_pallas_vs_pure_jax_equivalence(self):
    """Verifies that pure JAX and Pallas branches yield identical forward and backward results."""
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 128, 128, 1024, 4
    block_v = 256

    key = jax.random.PRNGKey(123)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    # Mix valid target indices with negative padding tokens (-1)
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), -1, vocab_size
    )

    def run_cut(act, emb, use_pallas):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=use_pallas
      )

    # Forward comparison
    loss_pure_jax = run_cut(activations, embeddings, use_pallas=False)
    loss_pallas = run_cut(activations, embeddings, use_pallas=True)
    np.testing.assert_allclose(loss_pure_jax, loss_pallas, atol=1e-6, rtol=1e-6)

    # Backward comparison
    grad_pure_fn = jax.jit(
        jax.grad(lambda a, e: run_cut(a, e, False), argnums=(0, 1))
    )
    grad_pallas_fn = jax.jit(
        jax.grad(lambda a, e: run_cut(a, e, True), argnums=(0, 1))
    )

    g_act_pure, g_emb_pure = grad_pure_fn(activations, embeddings)
    g_act_pallas, g_emb_pallas = grad_pallas_fn(activations, embeddings)

    np.testing.assert_allclose(g_act_pure, g_act_pallas, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_pure, g_emb_pallas, atol=1e-5, rtol=1e-5)

  def test_cut_bce_metrics(self):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 64, 32, 128, 2
    key = jax.random.PRNGKey(1)
    activations = jax.random.normal(key, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key, (batch, seq_len, num_labels), 0, vocab_size
    )

    loss, tp, fp, fn, tn = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations,
        embeddings,
        targets,
        return_metrics=True,
    )
    self.assertIsNotNone(loss)
    self.assertIsNotNone(tp)
    self.assertIsNotNone(fp)
    self.assertIsNotNone(fn)
    self.assertIsNotNone(tn)

  @parameterized.named_parameters(
      ('unweighted_no_per_target_losses', False, False),
      ('weighted_no_per_target_losses', True, False),
      ('weighted_with_per_target_losses', True, True),
  )
  def test_cut_bce_per_target_metrics(
      self, use_weights: bool, return_per_target_losses: bool
  ):
    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 16, 32, 128, 2
    block_v = 64
    key_act, key_emb, key_tgt, key_w = jax.random.split(
        jax.random.PRNGKey(17), 4
    )
    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )
    weights = None
    if use_weights:
      weights = jax.random.bernoulli(key_w, 0.7, (batch, seq_len)).astype(
          jnp.float32
      )

    res = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations,
        embeddings,
        targets,
        weights,
        block_v=block_v,
        return_metrics=True,
        return_per_target_metrics=True,
        return_per_target_losses=return_per_target_losses,
        use_pallas=False,
    )
    if return_per_target_losses:
      loss, losses, tp, fp, fn, tn = res
    else:
      loss, tp, fp, fn, tn = res
      losses = None

    loss_ref, losses_ref = _keras_bce(
        activations, embeddings, targets, weights=weights
    )
    np.testing.assert_allclose(loss, loss_ref, atol=1e-5, rtol=1e-5)
    if losses is not None:
      np.testing.assert_allclose(losses, losses_ref, atol=1e-5, rtol=1e-5)

    logits = jnp.matmul(activations, embeddings.T)
    multi_hot = jnp.max(jax.nn.one_hot(targets, vocab_size), axis=-2) > 0
    preds = logits > 0.0
    tp_ref = jnp.sum(multi_hot & preds, axis=-1, dtype=jnp.float32)
    fp_ref = jnp.sum(~multi_hot & preds, axis=-1, dtype=jnp.float32)
    fn_ref = jnp.sum(multi_hot & ~preds, axis=-1, dtype=jnp.float32)
    tn_ref = jnp.sum(~multi_hot & ~preds, axis=-1, dtype=jnp.float32)
    if weights is not None:
      tp_ref = tp_ref * weights
      fp_ref = fp_ref * weights
      fn_ref = fn_ref * weights
      tn_ref = tn_ref * weights

    np.testing.assert_allclose(tp, tp_ref, rtol=1e-6)
    np.testing.assert_allclose(fp, fp_ref, rtol=1e-6)
    np.testing.assert_allclose(fn, fn_ref, rtol=1e-6)
    np.testing.assert_allclose(tn, tn_ref, rtol=1e-6)

  def test_cut_bce_block_v_capped_at_vocab(self):
    activations = jnp.ones((2, 64, 32))
    embeddings = jnp.ones((200, 32))
    targets = jnp.zeros((2, 64, 2), dtype=jnp.int32)

    with mock.patch.object(
        binary_cross_entropy_ops,
        '_cut_binary_cross_entropy',
        wraps=binary_cross_entropy_ops._cut_binary_cross_entropy,
    ) as mock_fn:
      binary_cross_entropy_ops.cut_binary_cross_entropy(
          activations, embeddings, targets, block_v=1000
      )
      config = mock_fn.call_args[0][0]
      self.assertEqual(config.block_v, 200)

  def test_pallas_vmem_budget(self):
    budget = binary_cross_entropy_ops._pallas_vmem_budget()
    if any(d.platform == 'tpu' for d in jax.devices()):
      expected = max(
          16 * _BYTES_IN_MB,
          pltpu.get_tpu_info().vmem_capacity_bytes - 16 * _BYTES_IN_MB,
      )
      self.assertEqual(budget, expected)
    else:
      self.assertEqual(budget, 16 * _BYTES_IN_MB)

  def test_pallas_sublane(self):
    sublane = binary_cross_entropy_ops._pallas_sublane()
    if any(d.platform == 'tpu' for d in jax.devices()):
      self.assertEqual(sublane, pltpu.get_tpu_info().num_sublanes)
    else:
      self.assertEqual(sublane, 8)

  def test_vocab_bytes_per_block_v_grows_with_hidden(self):
    small = binary_cross_entropy_ops._vocab_bytes_per_block_v(128, 128)
    large = binary_cross_entropy_ops._vocab_bytes_per_block_v(512, 128)
    self.assertGreater(large, small)

  def test_max_safe_block_v_is_mxu_aligned(self):
    mxu = binary_cross_entropy_ops._get_mxu_size()
    for vmem_mb in (16, 48, 112):
      val = binary_cross_entropy_ops._max_safe_block_v(
          vmem_mb * _BYTES_IN_MB, 256
      )
      self.assertEqual(val % mxu, 0)

  def test_max_safe_block_v_scales_with_vmem(self):
    small_vmem = binary_cross_entropy_ops._max_safe_block_v(
        32 * _BYTES_IN_MB, 256
    )
    medium_vmem = binary_cross_entropy_ops._max_safe_block_v(
        48 * _BYTES_IN_MB, 256
    )
    large_vmem = binary_cross_entropy_ops._max_safe_block_v(
        64 * _BYTES_IN_MB, 256
    )
    xlarge_vmem = binary_cross_entropy_ops._max_safe_block_v(
        128 * _BYTES_IN_MB, 256
    )
    # Crossing 32 MB steps the share up from _SMALL_VMEM_SHARE (0.3) to
    # _VOCAB_VMEM_SHARE (0.5), so a 1.5x VMEM increase (32 -> 48 MB) more than
    # doubles the safe block_v.
    self.assertGreater(medium_vmem, 2 * small_vmem)
    self.assertGreater(large_vmem, medium_vmem)
    self.assertGreater(xlarge_vmem, large_vmem)

  def test_max_safe_block_v_shrinks_as_hidden_grows(self):
    narrow = binary_cross_entropy_ops._max_safe_block_v(112 * _BYTES_IN_MB, 256)
    wide = binary_cross_entropy_ops._max_safe_block_v(112 * _BYTES_IN_MB, 2048)
    self.assertGreater(narrow, wide)

  def test_max_safe_block_v_floors_at_one_mxu_tile(self):
    mxu = binary_cross_entropy_ops._get_mxu_size()
    val = binary_cross_entropy_ops._max_safe_block_v(_BYTES_IN_MB, 8192)
    self.assertEqual(val, mxu)

  def test_max_safe_chunk_n_is_lane_aligned(self):
    lane = binary_cross_entropy_ops._pallas_lane()
    val = binary_cross_entropy_ops._max_safe_chunk_n(
        112 * _BYTES_IN_MB, 128, 4096
    )
    self.assertEqual(val % lane, 0)

  def test_max_safe_chunk_n_scales_with_vmem(self):
    small_vmem = binary_cross_entropy_ops._max_safe_chunk_n(
        32 * _BYTES_IN_MB, 128, 1024
    )
    medium_vmem = binary_cross_entropy_ops._max_safe_chunk_n(
        48 * _BYTES_IN_MB, 128, 1024
    )
    large_vmem = binary_cross_entropy_ops._max_safe_chunk_n(
        64 * _BYTES_IN_MB, 128, 1024
    )
    xlarge_vmem = binary_cross_entropy_ops._max_safe_chunk_n(
        128 * _BYTES_IN_MB, 128, 1024
    )
    # Crossing 32 MB steps the share up from _SMALL_VMEM_SHARE (0.3) to
    # _TARGET_RATIO (0.8), so a 1.5x VMEM increase (32 -> 48 MB) more than
    # doubles the safe chunk_n.
    self.assertGreater(medium_vmem, 2 * small_vmem)
    self.assertGreater(large_vmem, medium_vmem)
    self.assertGreater(xlarge_vmem, large_vmem)

  def test_max_safe_chunk_n_shrinks_as_block_v_grows(self):
    small_vocab = binary_cross_entropy_ops._max_safe_chunk_n(
        112 * _BYTES_IN_MB, 128, 1024
    )
    large_vocab = binary_cross_entropy_ops._max_safe_chunk_n(
        112 * _BYTES_IN_MB, 128, 8192
    )
    self.assertGreater(small_vocab, large_vocab)

  def test_max_safe_chunk_n_floors_at_min_chunk_tiles(self):
    lane = binary_cross_entropy_ops._pallas_lane()
    # A vocabulary block large enough to exhaust the budget on its own.
    val = binary_cross_entropy_ops._max_safe_chunk_n(_BYTES_IN_MB, 1024, 65536)
    self.assertEqual(val, binary_cross_entropy_ops._MIN_CHUNK_TILES * lane)

  def test_balanced_chunk_n_avoids_padding_waste(self):
    # The regression case: running at the 48768 ceiling would process 97536
    # rows for 65536 tokens. Balancing splits it into two exact halves.
    self.assertEqual(
        binary_cross_entropy_ops._balanced_chunk_n(65536, 48768), 32768
    )

  def test_balanced_chunk_n_never_exceeds_ceiling(self):
    for n in (1000, 65536, 100000, 524288):
      for ceiling in (4096, 32768, 48768):
        chunk = binary_cross_entropy_ops._balanced_chunk_n(n, ceiling)
        self.assertLessEqual(chunk, ceiling)

  def test_balanced_chunk_n_still_covers_all_tokens(self):
    for n in (1000, 65536, 100000, 524288):
      for ceiling in (4096, 32768, 48768):
        chunk = binary_cross_entropy_ops._balanced_chunk_n(n, ceiling)
        n_chunks = (n + chunk - 1) // chunk
        self.assertGreaterEqual(n_chunks * chunk, n)

  def test_balanced_chunk_n_uses_no_more_chunks_than_ceiling(self):
    # Balancing must not increase the number of kernel invocations.
    for n in (65536, 100000, 524288):
      for ceiling in (4096, 32768, 48768):
        chunk = binary_cross_entropy_ops._balanced_chunk_n(n, ceiling)
        self.assertEqual((n + chunk - 1) // chunk, (n + ceiling - 1) // ceiling)

  def test_balanced_chunk_n_is_lane_aligned(self):
    lane = binary_cross_entropy_ops._pallas_lane()
    chunk = binary_cross_entropy_ops._balanced_chunk_n(100000, 48768)
    self.assertEqual(chunk % lane, 0)

  def test_pallas_interpret(self):
    is_interpret = binary_cross_entropy_ops._pallas_interpret()
    has_tpu = any(d.platform == 'tpu' for d in jax.devices())
    self.assertEqual(is_interpret, not has_tpu)

  def test_pallas_lane(self):
    lane = binary_cross_entropy_ops._pallas_lane()
    if any(d.platform == 'tpu' for d in jax.devices()):
      self.assertEqual(lane, pltpu.get_tpu_info().num_lanes)
    else:
      self.assertEqual(lane, 128)

  def test_check_vocab_replicated_in_d(self):
    with self.assertRaises(NotImplementedError):
      binary_cross_entropy_ops._check_vocab_replicated_in_d(
          P('devices', 'devices')
      )
    binary_cross_entropy_ops._check_vocab_replicated_in_d(P('devices'))

  @parameterized.named_parameters(
      ('l8_pallas', 8, True),
      ('l16_pallas', 16, True),
      ('l32_pallas', 32, True),
      ('l32_pure_jax', 32, False),
      ('l64_pallas', 64, True),
      ('l64_pure_jax', 64, False),
  )
  def test_optimize_large_l_forward_backward_and_metrics(
      self, num_labels, use_pallas
  ):
    batch, seq_len, hidden_dim, vocab_size = 2, 32, 64, 512
    block_v = 128
    key_act, key_emb, key_tgt, key_pad = jax.random.split(
        jax.random.PRNGKey(42 + num_labels), 4
    )
    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    raw_targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, 64
    )
    pad_mask = jax.random.bernoulli(key_pad, 0.2, raw_targets.shape)
    targets = jnp.where(pad_mask, -1, raw_targets)

    res_ref = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations,
        embeddings,
        targets,
        block_v=block_v,
        return_metrics=True,
        use_pallas=use_pallas,
        optimize_large_l=False,
    )
    res_opt = binary_cross_entropy_ops.cut_binary_cross_entropy(
        activations,
        embeddings,
        targets,
        block_v=block_v,
        return_metrics=True,
        use_pallas=use_pallas,
        optimize_large_l=True,
    )
    for val_opt, val_ref in zip(res_opt, res_ref):
      np.testing.assert_allclose(val_opt, val_ref, atol=1e-5, rtol=1e-5)

    def loss_fn(act, emb, opt):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          use_pallas=use_pallas,
          optimize_large_l=opt,
      )

    g_act_ref, g_emb_ref = jax.jit(
        jax.grad(lambda a, e: loss_fn(a, e, False), argnums=(0, 1))
    )(activations, embeddings)
    g_act_opt, g_emb_opt = jax.jit(
        jax.grad(lambda a, e: loss_fn(a, e, True), argnums=(0, 1))
    )(activations, embeddings)
    np.testing.assert_allclose(g_act_opt, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_opt, g_emb_ref, atol=1e-5, rtol=1e-5)

  def test_cut_bce_optimize_large_l_int8_targets(self) -> None:
    key_act, key_emb = jax.random.split(jax.random.PRNGKey(0))
    activations = jax.random.normal(key_act, (1, 1, 4), jnp.float32)
    embeddings = jax.random.normal(key_emb, (300, 4), jnp.float32)
    targets_i8 = jnp.asarray([[[-1, 127, 127]]], jnp.int8)

    def loss_fn(act: jax.Array, emb: jax.Array, tgt: jax.Array) -> Any:
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act,
          emb,
          tgt,
          block_v=128,
          use_pallas=False,
          optimize_large_l=True,
      )

    val_and_grad = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))
    loss_i8, (g_act_i8, g_emb_i8) = val_and_grad(
        activations, embeddings, targets_i8
    )
    loss_i32, (g_act_i32, g_emb_i32) = val_and_grad(
        activations, embeddings, targets_i8.astype(jnp.int32)
    )
    np.testing.assert_allclose(loss_i8, loss_i32, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_i8, g_act_i32, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_i8, g_emb_i32, atol=1e-5, rtol=1e-5)

  def test_force_bwd_block_v(self):
    config_clamped = binary_cross_entropy_ops.BCEConfig(
        block_v=11008, block_n=256, force_bwd_block_v=False
    )
    config_forced = binary_cross_entropy_ops.BCEConfig(
        block_v=11008, block_n=256, force_bwd_block_v=True
    )
    _, bwd_v_clamped = binary_cross_entropy_ops._effective_block_v(
        config_clamped, hidden=256, vocab=16384
    )
    _, bwd_v_forced = binary_cross_entropy_ops._effective_block_v(
        config_forced, hidden=256, vocab=16384
    )
    self.assertLess(bwd_v_clamped, 11008)
    self.assertEqual(bwd_v_forced, 11008)

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 16, 128, 2048, 4
    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(99), 3)
    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    def loss_fn(act, emb, force_bwd):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          act,
          emb,
          targets,
          block_v=1024,
          block_n=128,
          force_bwd_block_v=force_bwd,
      )

    with mock.patch.object(
        binary_cross_entropy_ops, '_max_safe_block_v', return_value=512
    ):
      loss_clamped = loss_fn(activations, embeddings, False)
      loss_forced = loss_fn(activations, embeddings, True)
      np.testing.assert_allclose(
          loss_forced, loss_clamped, atol=1e-6, rtol=1e-6
      )

      g_act_clamped, g_emb_clamped = jax.jit(
          jax.grad(lambda a, e: loss_fn(a, e, False), argnums=(0, 1))
      )(activations, embeddings)
      g_act_forced, g_emb_forced = jax.jit(
          jax.grad(lambda a, e: loss_fn(a, e, True), argnums=(0, 1))
      )(activations, embeddings)
    np.testing.assert_allclose(
        g_act_forced, g_act_clamped, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        g_emb_forced, g_emb_clamped, atol=1e-5, rtol=1e-5
    )

  @parameterized.named_parameters(
      ('pure_jax_tiled', False, False),
      ('pallas_tiled', True, False),
      ('pure_jax_explicit_mesh', False, True),
      ('pallas_explicit_mesh', True, True),
  )
  def test_cut_bce_inside_shard_map_jit_grad(
      self, use_pallas, explicit_mesh_and_closed_emb
  ):
    num_devices = jax.device_count()
    batch, seq_len, hidden_dim = 2 * num_devices, 16, 128
    vocab_size, num_labels = 256, 3
    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(17), 3)
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ('batch',))
    batch_sharding = jax.sharding.NamedSharding(mesh, P('batch', None, None))
    replicated_sharding = jax.sharding.NamedSharding(mesh, P())
    activations = jax.device_put(
        jax.random.normal(key_act, (batch, seq_len, hidden_dim)),
        batch_sharding,
    )
    embeddings = jax.device_put(
        jax.random.normal(key_emb, (vocab_size, hidden_dim)),
        replicated_sharding,
    )
    targets = jax.device_put(
        jax.random.randint(
            key_tgt, (batch, seq_len, num_labels), 0, vocab_size
        ),
        batch_sharding,
    )

    def sharded_loss_and_metrics(act, emb):
      if explicit_mesh_and_closed_emb:

        def per_shard_closed(local_act, local_tgt):
          _, per_pos, tp, fp, fn, tn = (
              binary_cross_entropy_ops.cut_binary_cross_entropy(
                  local_act,
                  emb,
                  local_tgt,
                  block_v=None,
                  mesh=mesh,
                  act_spec=P('batch', None, None),
                  use_pallas=use_pallas,
                  return_per_target_losses=True,
                  return_metrics=True,
                  return_per_target_metrics=True,
              )
          )
          return per_pos, tp, fp, fn, tn

        losses, tp, fp, fn, tn = jax.shard_map(
            per_shard_closed,
            mesh=mesh,
            in_specs=(P('batch'), P('batch')),
            out_specs=(P('batch'),) * 5,
            check_vma=False,
        )(act, targets)
      else:
        tiled_emb = jnp.tile(emb, (num_devices, 1))

        def per_shard_tiled(local_act, local_emb, local_tgt):
          _, per_pos, tp, fp, fn, tn = (
              binary_cross_entropy_ops.cut_binary_cross_entropy(
                  local_act,
                  local_emb,
                  local_tgt,
                  block_v=None,
                  use_pallas=use_pallas,
                  return_per_target_losses=True,
                  return_metrics=True,
                  return_per_target_metrics=True,
              )
          )
          return per_pos, tp, fp, fn, tn

        losses, tp, fp, fn, tn = jax.shard_map(
            per_shard_tiled,
            mesh=mesh,
            in_specs=(P('batch'), P('batch'), P('batch')),
            out_specs=(P('batch'),) * 5,
            check_vma=False,
        )(act, tiled_emb, targets)

      metrics = (jnp.sum(tp), jnp.sum(fp), jnp.sum(fn), jnp.sum(tn))
      return jnp.mean(losses), metrics

    def ref_loss_and_metrics(act, emb):
      _, per_pos, tp, fp, fn, tn = (
          binary_cross_entropy_ops.cut_binary_cross_entropy(
              act,
              emb,
              targets,
              block_v=None,
              use_pallas=use_pallas,
              return_per_target_losses=True,
              return_metrics=True,
          )
      )
      return jnp.mean(per_pos), (tp, fp, fn, tn)

    (loss_got, metrics_got), (g_act_got, g_emb_got) = jax.jit(
        jax.value_and_grad(
            sharded_loss_and_metrics, argnums=(0, 1), has_aux=True
        )
    )(activations, embeddings)
    (loss_ref, metrics_ref), (g_act_ref, g_emb_ref) = jax.jit(
        jax.value_and_grad(ref_loss_and_metrics, argnums=(0, 1), has_aux=True)
    )(activations, embeddings)
    np.testing.assert_allclose(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
    for got_metric, ref_metric in zip(metrics_got, metrics_ref, strict=True):
      np.testing.assert_allclose(got_metric, ref_metric, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_got, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb_got, g_emb_ref, atol=1e-5, rtol=1e-5)

  def test_partially_manual_shard_map_raises(self):
    num_devices = jax.device_count()
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(num_devices, 1), ('dp', 'tp')
    )
    activations = jnp.ones((num_devices, 8, 128))
    embeddings = jnp.ones((128, 128))
    targets = jnp.zeros((num_devices, 8, 2), dtype=jnp.int32)

    def per_dp_shard(local_act, local_tgt):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          local_act,
          embeddings,
          local_tgt,
          use_pallas=False,
          return_per_target_losses=True,
      )[1]

    with self.assertRaisesRegex(NotImplementedError, 'Partially-manual'):
      jax.shard_map(
          per_dp_shard,
          mesh=mesh,
          axis_names={'dp'},
          in_specs=(P('dp'), P('dp')),
          out_specs=P('dp'),
          check_vma=False,
      )(activations, targets)

  def test_supports_pallas_sublane_gather(self):
    cpu_dev = types.SimpleNamespace(platform='cpu')
    tpu_dev = types.SimpleNamespace(platform='tpu')
    with mock.patch.object(
        jax, 'devices', autospec=True, return_value=[cpu_dev]
    ):
      self.assertFalse(
          binary_cross_entropy_ops._supports_pallas_sublane_gather()
      )
    for generation, expected in ((3, False), (4, False), (5, True), (6, True)):
      fake_info = types.SimpleNamespace(generation=generation)
      with (
          mock.patch.object(
              jax, 'devices', autospec=True, return_value=[tpu_dev]
          ),
          mock.patch.object(
              pltpu, 'get_tpu_info', autospec=True, return_value=fake_info
          ),
      ):
        self.assertEqual(
            binary_cross_entropy_ops._supports_pallas_sublane_gather(),
            expected,
        )

  def test_prefers_xla_pos_correction_chip_and_shape(self):
    cpu_dev = types.SimpleNamespace(platform='cpu')
    tpu_dev = types.SimpleNamespace(platform='tpu')
    with mock.patch.object(
        jax, 'devices', autospec=True, return_value=[cpu_dev]
    ):
      self.assertFalse(binary_cross_entropy_ops._prefers_xla_pos_correction())
      self.assertFalse(
          binary_cross_entropy_ops._prefers_xla_pos_correction(16_384, 100_000)
      )
    for chip_version, expected in (
        ('v5e', False),
        ('v6e', False),
        ('7x', True),
    ):
      fake_info = types.SimpleNamespace(chip_version=chip_version)
      with (
          mock.patch.object(
              jax, 'devices', autospec=True, return_value=[tpu_dev]
          ),
          mock.patch.object(
              pltpu, 'get_tpu_info', autospec=True, return_value=fake_info
          ),
      ):
        self.assertEqual(
            binary_cross_entropy_ops._prefers_xla_pos_correction(), expected
        )
        # Small vocab / large token count prefers XLA on all measured chips.
        self.assertTrue(
            binary_cross_entropy_ops._prefers_xla_pos_correction(
                16_384, 100_000
            )
        )
        # Large vocab relative to token count uses fused updates on v5e/v6e.
        self.assertEqual(
            binary_cross_entropy_ops._prefers_xla_pos_correction(
                1_280, 121_088
            ),
            expected,
        )

  def test_balanced_block_v(self):
    for vocab in (121_088, 99_072):
      self.assertEqual(
          binary_cross_entropy_ops._balanced_block_v(vocab, 6144, 128), 5504
      )

  def test_auto_block_n(self):
    with (
        mock.patch.object(
            binary_cross_entropy_ops, '_pallas_lane', return_value=128
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_pallas_vmem_budget',
            return_value=112 * 1024 * 1024,
        ),
        mock.patch.object(
            binary_cross_entropy_ops, '_get_mxu_size', return_value=128
        ),
    ):
      # 128x128 MXU chips (e.g. v5e) stay at lane width.
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(1280, 256), 128)
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(1024, 128), 128)

    with (
        mock.patch.object(
            binary_cross_entropy_ops, '_pallas_lane', return_value=128
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_pallas_vmem_budget',
            return_value=112 * 1024 * 1024,
        ),
        mock.patch.object(
            binary_cross_entropy_ops, '_get_mxu_size', return_value=256
        ),
    ):
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(1024, 128), 512)
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(1280, 256), 256)
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(640, 256), 128)

    with (
        mock.patch.object(
            binary_cross_entropy_ops, '_pallas_lane', return_value=128
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_pallas_vmem_budget',
            return_value=16 * 1024 * 1024,
        ),
        mock.patch.object(
            binary_cross_entropy_ops, '_get_mxu_size', return_value=256
        ),
    ):
      self.assertEqual(binary_cross_entropy_ops._auto_block_n(1024, 128), 128)

  def test_bce_config_fuse_pos_requires_vmem_d_act(self):
    with self.assertRaisesRegex(ValueError, 'accumulate_d_act_in_vmem'):
      binary_cross_entropy_ops.BCEConfig(
          block_v=256,
          accumulate_d_act_in_vmem=False,
          fuse_bwd_pos_correction=True,
      )

  def test_backward_block_n_fallback_keeps_config_block_v(self):
    """`_bce_bwd_pallas` must size `block_v` with the configured `block_n`."""
    seen_configs = []
    orig_eff = binary_cross_entropy_ops._effective_block_v

    def spy_eff(cfg, hidden, vocab):
      seen_configs.append(cfg.block_n)
      return orig_eff(cfg, hidden, vocab)

    k_act, k_emb, k_tgt = jax.random.split(jax.random.PRNGKey(7), 3)
    # n=640 with explicit block_n=256 triggers block_n fallback to 128 inside
    # `_bce_bwd_pallas`, while `_effective_block_v` must still see block_n=256.
    activations = jax.random.normal(k_act, (5, 128, 64))
    embeddings = jax.random.normal(k_emb, (512, 64))
    targets = jax.random.randint(k_tgt, (5, 128, 4), 0, 512)

    with (
        mock.patch.object(
            binary_cross_entropy_ops, '_effective_block_v', side_effect=spy_eff
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_select_block_n',
            wraps=binary_cross_entropy_ops._select_block_n,
        ) as mock_select_block_n,
    ):
      def loss_fn(a, e):
        return binary_cross_entropy_ops.cut_binary_cross_entropy(
            a,
            e,
            targets,
            block_v=256,
            block_n=256,
            use_pallas=True,
            use_flash_bce=True,
        )

      d_act, d_emb = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(
          activations, embeddings
      )

    self.assertTrue(all(bn == 256 for bn in seen_configs), seen_configs)
    # The backward kernel must re-tile the 640 tokens rather than pad them to
    # the next multiple of 256.
    mock_select_block_n.assert_any_call(
        640, 256, binary_cross_entropy_ops._pallas_lane()
    )
    def ref_fn(a, e):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          a, e, targets, block_v=256, block_n=256, use_pallas=False
      )

    ref_act, ref_emb = jax.jit(jax.grad(ref_fn, argnums=(0, 1)))(
        activations, embeddings
    )
    np.testing.assert_allclose(d_act, ref_act, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(d_emb, ref_emb, atol=1e-5, rtol=1e-5)

  def test_chunked_backward_keeps_chunk_block_v(self):
    """Each chunk's kernel must use the `block_v` the chunk size assumed."""
    config = binary_cross_entropy_ops.BCEConfig(
        block_v=11_008,
        block_n=256,
        global_vocab=121_088,
        accumulate_d_act_in_vmem=True,
    )
    block_vs = []
    effective_block_v = binary_cross_entropy_ops._effective_block_v

    def record(*args):
      out = effective_block_v(*args)
      block_vs.append(out[1])
      return out

    # Two chunks of 640 tokens: 640 is not a multiple of `block_n=256`, so each
    # chunk's kernel lowers `block_n` to 128.
    with (
        mock.patch.object(
            binary_cross_entropy_ops, '_max_safe_chunk_n', return_value=640
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_effective_block_v',
            autospec=True,
            side_effect=record,
        ),
    ):
      jax.jit(
          lambda *xs: binary_cross_entropy_ops._bce_bwd_pallas_chunked_n(
              config, *xs
          )
      ).lower(
          jax.ShapeDtypeStruct((2, 640), jnp.float32),
          jax.ShapeDtypeStruct((2, 640, 256), jnp.float32),
          jax.ShapeDtypeStruct((121_088, 256), jnp.float32),
          jax.ShapeDtypeStruct((2, 640, 4), jnp.int32),
      )

    self.assertGreater(len(block_vs), 1)
    self.assertLen(set(block_vs), 1, block_vs)

  def test_vmem_pos_fusion_and_pallas_fwd_parity(self):
    k_act, k_emb, k_tgt, k_mask = jax.random.split(jax.random.PRNGKey(2026), 4)
    activations = jax.random.normal(k_act, (24, 100, 96))
    embeddings = jax.random.normal(k_emb, (1003, 96))
    raw_targets = jax.random.randint(k_tgt, (24, 100, 16), 0, 1003)
    targets = jnp.where(
        jax.random.bernoulli(k_mask, 0.7, raw_targets.shape), raw_targets, -1
    )
    targets = targets.at[0, 0, :].set(-1).at[1, 2, :4].set(1002)

    def run_op(
        a: jax.Array,
        e: jax.Array,
        *,
        use_pallas: bool,
        opt_l: bool,
        metrics: bool = False,
        flash_flags: bool = False,
    ) -> jax.Array | tuple[jax.Array, ...]:
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          a,
          e,
          targets,
          block_v=256,
          block_n=128,
          return_metrics=metrics,
          use_pallas=use_pallas,
          optimize_large_l=opt_l,
          use_flash_bce=flash_flags,
      )

    ref_outs = jax.jit(
        lambda: run_op(
            activations, embeddings, use_pallas=False, opt_l=False, metrics=True
        )
    )()
    jax_opt = jax.jit(
        lambda: run_op(
            activations, embeddings, use_pallas=False, opt_l=True, metrics=True
        )
    )()
    pallas_noopt = jax.jit(
        lambda: run_op(
            activations,
            embeddings,
            use_pallas=True,
            opt_l=False,
            metrics=True,
            flash_flags=True,
        )
    )()
    pallas_opt_outs = jax.jit(
        lambda: run_op(
            activations,
            embeddings,
            use_pallas=True,
            opt_l=True,
            metrics=True,
            flash_flags=True,
        )
    )()
    for lhs, rhs in ((pallas_noopt, ref_outs), (pallas_opt_outs, jax_opt)):
      for got, exp in zip(lhs, rhs):
        np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        pallas_opt_outs[0], ref_outs[0], atol=1e-5, rtol=1e-5
    )
    # TP counts positive logits, which `optimize_large_l=True` computes with an
    # `einsum` and `optimize_large_l=False` with the tiled matmul. A logit near
    # zero can get a different sign from the two, so the counts may differ by a
    # couple of positions. This does not depend on the fused kernels.
    np.testing.assert_allclose(
        pallas_opt_outs[1], ref_outs[1], atol=2.0, rtol=1e-3
    )

    def grad_fn(pallas: bool, opt: bool, flash_flags: bool):
      def loss_fn(a, e):
        return run_op(
            a, e, use_pallas=pallas, opt_l=opt, flash_flags=flash_flags
        )

      return jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(activations, embeddings)

    ref_grads = grad_fn(False, False, False)
    base_pallas_grads = grad_fn(True, True, False)
    pallas_opt_grads = grad_fn(True, True, True)
    for got, exp in zip(base_pallas_grads, ref_grads):
      np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)
    for got, exp in zip(pallas_opt_grads, ref_grads):
      np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)

    # Explicitly exercise in-kernel SMEM-bucketed VMEM positive-target fusion
    # (`fuse_bwd_pos_correction=True`), which `_prefers_xla_pos_correction`
    # otherwise disables for this small vocab (1003 < 64 * 2400) and on TPU 7x.
    fused_pos_cfg = binary_cross_entropy_ops.BCEConfig(
        block_v=256,
        block_n=128,
        compute_metrics=False,
        use_pallas=True,
        global_vocab=1003,
        optimize_large_l=True,
        use_pallas_fwd=True,
        accumulate_d_act_in_vmem=True,
        fuse_bwd_pos_correction=True,
        use_balanced_block_v=True,
        use_sublane_vocab_alignment=True,
    )
    weight_sum = np.prod(activations.shape[:-1])
    fused_pos_grads = jax.jit(
        jax.grad(
            lambda a, e: jnp.sum(
                binary_cross_entropy_ops._cut_binary_cross_entropy(
                    fused_pos_cfg, a, e, targets
                )
            )
            / (weight_sum + binary_cross_entropy_ops.EPS),
            argnums=(0, 1),
        )
    )(activations, embeddings)
    for got, exp in zip(fused_pos_grads, ref_grads):
      np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)

  def test_max_safe_fwd_chunk_n_accounts_for_targets_and_outputs(self):
    vmem_budget = 112 * 1024 * 1024
    padded_d = 128
    block_v = 2048
    fwd_block_n = 512
    chunk_n_no_labels = binary_cross_entropy_ops._max_safe_fwd_chunk_n(
        vmem_budget, padded_d, block_v, fwd_block_n, labels=0, num_outs=1
    )
    chunk_n_with_labels = binary_cross_entropy_ops._max_safe_fwd_chunk_n(
        vmem_budget, padded_d, block_v, fwd_block_n, labels=64, num_outs=5
    )
    self.assertLess(chunk_n_with_labels, chunk_n_no_labels)
    num_sublanes = binary_cross_entropy_ops._pallas_sublane()
    vocab_bytes = (
        binary_cross_entropy_ops._fwd_vocab_bytes_per_block_v(
            padded_d, fwd_block_n
        )
        * block_v
    )
    live_bytes = vocab_bytes + chunk_n_with_labels * (
        padded_d * 4 + 64 * 4 + 2 * 5 * num_sublanes * 4
    )
    self.assertLessEqual(live_bytes, vmem_budget)

  def test_bce_fwd_sharded_bypasses_shard_map_when_use_pallas_fwd_false(self):
    config = binary_cross_entropy_ops.BCEConfig(
        block_v=16, use_pallas=True, use_pallas_fwd=False
    )
    activations = jnp.ones((2, 4, 8), dtype=jnp.float32)
    embeddings = jnp.ones((16, 8), dtype=jnp.float32)
    targets = jnp.zeros((2, 4, 2), dtype=jnp.int32)
    with (
        mock.patch.object(
            binary_cross_entropy_ops,
            '_supports_pallas_sublane_gather',
            return_value=True,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_run_fwd_unsharded',
            wraps=binary_cross_entropy_ops._run_fwd_unsharded,
        ) as mock_unsharded,
        mock.patch.object(
            jax, 'shard_map', side_effect=AssertionError('unexpected shard_map')
        ),
    ):
      out = binary_cross_entropy_ops._bce_fwd_sharded(
          config, activations, embeddings, targets
      )
      mock_unsharded.assert_called_once()
      self.assertEqual(out.shape, (2, 4))


class FlashBCEOpsTest(BinaryCrossEntropyOpsTest):
  """Runs every test above with `use_flash_bce=True` unless a test sets it."""

  def setUp(self):
    super().setUp()
    cut_bce = binary_cross_entropy_ops.cut_binary_cross_entropy

    def flash_bce(*args, **kwargs):
      kwargs.setdefault('use_flash_bce', True)
      return cut_bce(*args, **kwargs)

    self.enter_context(
        mock.patch.object(
            binary_cross_entropy_ops, 'cut_binary_cross_entropy', flash_bce
        )
    )


class UseFlashBCEFlagTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('default', {}, False, False),
      ('off', {'use_flash_bce': False}, False, False),
      ('on', {'use_flash_bce': True}, False, True),
      ('on_tpu_7x', {'use_flash_bce': True}, True, True),
  )
  def test_flag_selects_baseline_or_flash_kernels(
      self, flag_kwargs, on_tpu_7x, expected
  ):
    with (
        mock.patch.object(
            binary_cross_entropy_ops,
            '_prefers_xla_pos_correction',
            return_value=on_tpu_7x,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_prefers_uncompacted_rows',
            return_value=on_tpu_7x,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_cut_binary_cross_entropy',
            wraps=binary_cross_entropy_ops._cut_binary_cross_entropy,
        ) as mock_impl,
    ):
      binary_cross_entropy_ops.cut_binary_cross_entropy(
          jnp.ones((2, 4, 8), dtype=jnp.float32),
          jnp.ones((16, 8), dtype=jnp.float32),
          jnp.zeros((2, 4, 2), dtype=jnp.int32),
          use_pallas=False,
          optimize_large_l=True,
          **flag_kwargs,
      )

    config = mock_impl.call_args.args[0]
    expected_block_n = (
        binary_cross_entropy_ops._auto_block_n(
            binary_cross_entropy_ops._local_tokens(
                jnp.ones((2, 4, 8), dtype=jnp.float32)
            ),
            8,
        )
        if expected
        else binary_cross_entropy_ops._pallas_lane()
    )
    self.assertEqual(
        {
            'block_n': config.block_n,
            'use_pallas_fwd': config.use_pallas_fwd,
            'accumulate_d_act_in_vmem': config.accumulate_d_act_in_vmem,
            'fuse_bwd_pos_correction': config.fuse_bwd_pos_correction,
            'use_balanced_block_v': config.use_balanced_block_v,
            'use_sublane_vocab_alignment': config.use_sublane_vocab_alignment,
            'compact_active_rows': config.compact_active_rows,
        },
        {
            'block_n': expected_block_n,
            'use_pallas_fwd': expected,
            'accumulate_d_act_in_vmem': expected,
            'fuse_bwd_pos_correction': expected and not on_tpu_7x,
            'use_balanced_block_v': expected,
            'use_sublane_vocab_alignment': expected,
            'compact_active_rows': expected and not on_tpu_7x,
        },
    )

  def test_table_hbm_rows(self):
    flash = binary_cross_entropy_ops.BCEConfig(
        block_v=4096, use_sublane_vocab_alignment=True
    )
    baseline = binary_cross_entropy_ops.BCEConfig(block_v=4096)
    with mock.patch.object(
        binary_cross_entropy_ops, '_pallas_interpret', return_value=False
    ):
      # 876,939 is not a multiple of the 8 sublanes: no rows are added.
      self.assertEqual(
          binary_cross_entropy_ops._table_hbm_rows(flash, 876_939, 4096, 215),
          876_939,
      )
      # A table smaller than one tile is padded to the tile.
      self.assertEqual(
          binary_cross_entropy_ops._table_hbm_rows(flash, 1000, 4096, 1), 4096
      )
      self.assertEqual(
          binary_cross_entropy_ops._table_hbm_rows(
              baseline, 876_939, 4096, 215
          ),
          215 * 4096,
      )
    with mock.patch.object(
        binary_cross_entropy_ops, '_pallas_interpret', return_value=True
    ):
      self.assertEqual(
          binary_cross_entropy_ops._table_hbm_rows(flash, 876_939, 4096, 215),
          215 * 4096,
      )

  def test_flag_does_not_copy_a_table_with_unaligned_rows_on_tpu(self):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest('Temporary HBM was only measured on v5e, v6e and TPU 7x.')

    vocab_size, hidden = 100_003, 256  # Not a multiple of 8 rows.
    k_act, k_emb, k_tgt = jax.random.split(jax.random.PRNGKey(7), 3)
    activations = jax.random.normal(k_act, (8, 256, hidden), dtype=jnp.float32)
    embeddings = 0.05 * jax.random.normal(
        k_emb, (vocab_size, hidden), dtype=jnp.float32
    )
    targets = jax.random.randint(k_tgt, (8, 256, 8), 0, vocab_size)
    # The last rows of the table are positives, too.
    targets = targets.at[0, 0, :].set(vocab_size - 1 - jnp.arange(8))

    def make_fn(use_flash_bce: bool):
      def loss_fn(a, e):
        return jnp.sum(
            binary_cross_entropy_ops.cut_binary_cross_entropy(
                a,
                e,
                targets,
                block_v=4096,
                use_pallas=True,
                optimize_large_l=True,
                use_flash_bce=use_flash_bce,
            )
        )

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))

    compiled = make_fn(True).lower(activations, embeddings).compile()
    memory = compiled.memory_analysis()
    self.assertIsNotNone(memory)
    table_bytes = vocab_size * hidden * 4
    # Measured: 5 MB (v5e), 34 MB (v6e, TPU 7x). A copy of the table is 102 MB.
    self.assertLess(memory.temp_size_in_bytes, table_bytes // 2)

    loss, grads = compiled(activations, embeddings)
    expected_loss, expected_grads = make_fn(False)(activations, embeddings)
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-5)
    for got, exp in zip(grads, expected_grads):
      np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-7)


class FlashBCEActiveRowCompactionTest(parameterized.TestCase):

  def test_prefers_uncompacted_rows_only_on_tpu_7x(self):
    cpu_dev = types.SimpleNamespace(platform='cpu')
    tpu_dev = types.SimpleNamespace(platform='tpu')
    with mock.patch.object(
        jax, 'devices', autospec=True, return_value=[cpu_dev]
    ):
      self.assertFalse(binary_cross_entropy_ops._prefers_uncompacted_rows())
    for chip_version, expected in (
        ('v5e', False),
        ('v6e', False),
        ('7x', True),
    ):
      fake_info = types.SimpleNamespace(chip_version=chip_version)
      with (
          mock.patch.object(
              jax, 'devices', autospec=True, return_value=[tpu_dev]
          ),
          mock.patch.object(
              pltpu, 'get_tpu_info', autospec=True, return_value=fake_info
          ),
      ):
        self.assertEqual(
            binary_cross_entropy_ops._prefers_uncompacted_rows(), expected
        )

  def test_compact_n_buckets(self):
    with mock.patch.object(
        binary_cross_entropy_ops, '_get_mxu_size', return_value=128
    ):
      self.assertEqual(binary_cross_entropy_ops._compact_n_buckets(64), (64,))
      self.assertEqual(binary_cross_entropy_ops._compact_n_buckets(128), (128,))
      self.assertEqual(
          binary_cross_entropy_ops._compact_n_buckets(256), (128, 256)
      )
      self.assertEqual(
          binary_cross_entropy_ops._compact_n_buckets(768), (256, 384, 768)
      )
      self.assertEqual(
          binary_cross_entropy_ops._compact_n_buckets(1280),
          (384, 640, 1280),
      )

    with mock.patch.object(
        binary_cross_entropy_ops, '_get_mxu_size', return_value=256
    ):
      self.assertEqual(binary_cross_entropy_ops._compact_n_buckets(256), (256,))
      self.assertEqual(
          binary_cross_entropy_ops._compact_n_buckets(768), (256, 512, 768)
      )
      self.assertEqual(
          binary_cross_entropy_ops._compact_n_buckets(1280), (512, 768, 1280)
      )

  @parameterized.named_parameters(
      dict(testcase_name='weights', expected=True),
      dict(testcase_name='row_mask', use_row_mask=True, expected=True),
      dict(testcase_name='no_mask', use_weights=False, expected=False),
      dict(testcase_name='metrics', return_metrics=True, expected=False),
      dict(testcase_name='4d_activations', leading_axis=True, expected=False),
      dict(testcase_name='flag_off', use_flash_bce=False, expected=False),
      dict(
          testcase_name='tpu_7x', prefers_uncompacted_rows=True, expected=False
      ),
  )
  def test_flash_bce_compacts_rows_only_when_it_can(
      self,
      expected: bool,
      use_flash_bce: bool = True,
      use_weights: bool = True,
      use_row_mask: bool = False,
      return_metrics: bool = False,
      leading_axis: bool = False,
      prefers_uncompacted_rows: bool = False,
  ):
    shape = (1, 2, 4) if leading_axis else (2, 4)
    mask = jnp.broadcast_to(jnp.arange(4) % 2 == 0, shape)
    weights = mask.astype(jnp.float32) if use_weights else None

    with (
        mock.patch.object(
            binary_cross_entropy_ops,
            '_prefers_uncompacted_rows',
            return_value=prefers_uncompacted_rows,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_cut_binary_cross_entropy_compacted',
            wraps=binary_cross_entropy_ops._cut_binary_cross_entropy_compacted,
        ) as mock_compacted,
    ):
      binary_cross_entropy_ops.cut_binary_cross_entropy(
          jnp.ones(shape + (8,), dtype=jnp.float32),
          jnp.ones((16, 8), dtype=jnp.float32),
          jnp.zeros(shape + (2,), dtype=jnp.int32),
          weights=None if use_row_mask else weights,
          row_mask=mask if use_row_mask else None,
          return_metrics=return_metrics,
          use_pallas=False,
          optimize_large_l=True,
          use_flash_bce=use_flash_bce,
      )

    self.assertEqual(mock_compacted.called, expected)

  def test_compacted_respects_emb_spec(self):
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devices), ('data',))
    act_spec = jax.sharding.PartitionSpec('data', None, None)
    n_dev = len(devices)
    activations = jax.device_put(
        jnp.ones((n_dev * 2, 4, 8), dtype=jnp.float32),
        jax.sharding.NamedSharding(mesh, act_spec),
    )
    embeddings = jnp.ones((n_dev * 8, 8), dtype=jnp.float32)
    targets = jax.device_put(
        jnp.zeros((n_dev * 2, 4, 2), dtype=jnp.int32),
        jax.sharding.NamedSharding(mesh, act_spec),
    )
    weights = jax.device_put(
        jnp.broadcast_to(jnp.arange(4) % 2 == 0, (n_dev * 2, 4)).astype(
            jnp.float32
        ),
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec('data', None)
        ),
    )

    with mock.patch.object(
        binary_cross_entropy_ops,
        '_prefers_uncompacted_rows',
        return_value=False,
    ):
      with self.assertRaises(NotImplementedError):
        binary_cross_entropy_ops.cut_binary_cross_entropy(
            activations,
            embeddings,
            targets,
            weights=weights,
            mesh=mesh,
            act_spec=act_spec,
            emb_spec=jax.sharding.PartitionSpec(None, 'data'),
            use_pallas=False,
            optimize_large_l=True,
            use_flash_bce=True,
        )

      vocab_emb_spec = jax.sharding.PartitionSpec('data', None)
      sharded_embeddings = jax.device_put(
          embeddings, jax.sharding.NamedSharding(mesh, vocab_emb_spec)
      )

      def loss_fn(a, e, *, flash: bool):
        return binary_cross_entropy_ops.cut_binary_cross_entropy(
            a,
            e,
            targets,
            weights=weights,
            mesh=mesh,
            act_spec=act_spec,
            emb_spec=vocab_emb_spec,
            use_pallas=False,
            optimize_large_l=True,
            use_flash_bce=flash,
        )

      ref_da, ref_de = jax.jit(
          jax.grad(lambda a, e: loss_fn(a, e, flash=False), argnums=(0, 1))
      )(activations, sharded_embeddings)
      got_da, got_de = jax.jit(
          jax.grad(lambda a, e: loss_fn(a, e, flash=True), argnums=(0, 1))
      )(activations, sharded_embeddings)
      np.testing.assert_allclose(got_da, ref_da, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(got_de, ref_de, atol=1e-5, rtol=1e-5)
      # The gradient of the table is laid out as without the flag.
      self.assertEqual(got_de.sharding, ref_de.sharding)

  @parameterized.named_parameters(
      # With 1,280 rows, these rates cover every bucket of both MXU sizes.
      ('zero_active', 0.0, 1.0, False, False),
      ('sparse_25pct_weights', 0.25, 1.0, False, False),
      ('sparse_25pct_negative_weights', 0.25, -0.5, False, False),
      ('sparse_25pct_row_mask', 0.25, 1.0, True, False),
      ('sparse_35pct_weights', 0.35, 1.0, False, False),
      ('half_active', 0.5, 1.0, False, False),
      ('all_active', 1.0, 1.0, False, False),
      # Chips that compute every row instead (TPU 7x) give the same result.
      ('sparse_25pct_weights_uncompacted', 0.25, 1.0, False, True),
      ('sparse_25pct_row_mask_uncompacted', 0.25, 1.0, True, True),
  )
  def test_flash_bce_with_inactive_rows_matches_cut_bce_on_tpu(
      self,
      active_rate: float,
      active_weight: float,
      use_row_mask: bool,
      prefers_uncompacted_rows: bool,
  ):
    """FlashBCE (`use_pallas=True`) matches Cut BCE with inactive rows."""
    rng = np.random.default_rng(17)
    # 16x80 = 1280 rows exercises the multi-bucket lax.switch path.
    act = jnp.asarray(
        rng.standard_normal((16, 80, 128)) * 0.2, dtype=jnp.float32
    )
    emb = jnp.asarray(rng.standard_normal((1024, 128)) * 0.1, dtype=jnp.float32)
    weights_np = np.zeros((16, 80), dtype=np.float32)
    num_active = int(round(16 * 80 * active_rate))
    if num_active > 0:
      flat_idx = rng.choice(16 * 80, size=num_active, replace=False)
      weights_np.reshape(-1)[flat_idx] = active_weight
    weights = jnp.asarray(weights_np)
    tgt = jnp.asarray(
        rng.integers(0, 1024, size=(16, 80, 16)), dtype=jnp.int32
    )

    def loss_fn(a, e, use_flash_bce):
      kwargs = dict(
          block_v=256,
          block_n=128,
          use_pallas=True,
          optimize_large_l=True,
          use_flash_bce=use_flash_bce,
      )
      if not use_row_mask:
        return binary_cross_entropy_ops.cut_binary_cross_entropy(
            a, e, tgt, weights=weights, **kwargs
        )
      # The caller applies the weights, and marks the active rows for the op.
      _, per_pos = binary_cross_entropy_ops.cut_binary_cross_entropy(
          a,
          e,
          tgt,
          return_per_target_losses=True,
          row_mask=weights != 0,
          **kwargs,
      )
      return jnp.sum(per_pos * weights) / (
          jnp.sum(weights) + binary_cross_entropy_ops.EPS
      )

    def value_and_grads(use_flash_bce):
      def loss(a, e):
        return loss_fn(a, e, use_flash_bce)

      return jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(act, emb)

    l_ref, (da_ref, de_ref) = value_and_grads(use_flash_bce=False)
    # TPU 7x computes every row unless told otherwise here, so both ways of
    # handling inactive rows run on every chip.
    with (
        mock.patch.object(
            binary_cross_entropy_ops,
            '_prefers_uncompacted_rows',
            return_value=prefers_uncompacted_rows,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_cut_binary_cross_entropy_compacted',
            wraps=binary_cross_entropy_ops._cut_binary_cross_entropy_compacted,
        ) as mock_compacted,
    ):
      l_flash, (da_flash, de_flash) = value_and_grads(use_flash_bce=True)

    self.assertEqual(mock_compacted.called, not prefers_uncompacted_rows)
    np.testing.assert_allclose(l_flash, l_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(da_flash, da_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(de_flash, de_ref, rtol=1e-4, atol=1e-5)

  def test_compacted_bucket_configs_recompute_fuse_bwd_pos_correction(self):
    base_config = binary_cross_entropy_ops.BCEConfig(
        block_v=256,
        block_n=128,
        optimize_large_l=True,
        use_pallas_fwd=True,
        accumulate_d_act_in_vmem=True,
        fuse_bwd_pos_correction=False,
        use_balanced_block_v=True,
        use_sublane_vocab_alignment=True,
        compact_active_rows=True,
    )
    # V=32768 < 64 * 1024 (65536), so uncompacted disables fusion, while
    # smaller buckets cap_n=256 and 512 satisfy V >= 64 * cap_n.
    tpu_dev = types.SimpleNamespace(platform='tpu')
    with (
        mock.patch.object(
            jax, 'devices', autospec=True, return_value=[tpu_dev]
        ),
        mock.patch.object(
            pltpu,
            'get_tpu_info',
            autospec=True,
            return_value=types.SimpleNamespace(chip_version='v5e'),
        ),
    ):
      cfgs = binary_cross_entropy_ops._make_compacted_bucket_configs(
          base_config,
          (256, 512, 1024),
          vocab_size=32768,
          hidden=128,
          explicit_block_v=256,
          explicit_block_n=128,
      )
      self.assertTrue(cfgs[256].fuse_bwd_pos_correction)
      self.assertTrue(cfgs[512].fuse_bwd_pos_correction)
      self.assertFalse(cfgs[1024].fuse_bwd_pos_correction)

    with (
        mock.patch.object(
            jax, 'devices', autospec=True, return_value=[tpu_dev]
        ),
        mock.patch.object(
            pltpu,
            'get_tpu_info',
            autospec=True,
            return_value=types.SimpleNamespace(chip_version='7x'),
        ),
    ):
      cfgs_7x = binary_cross_entropy_ops._make_compacted_bucket_configs(
          base_config,
          (256, 512, 1024),
          vocab_size=32768,
          hidden=128,
          explicit_block_v=256,
          explicit_block_n=128,
      )
      self.assertFalse(cfgs_7x[256].fuse_bwd_pos_correction)

  def test_compacted_sharded_dp_saves_bkt_idx_without_retracing_fwd(self):
    devices = jax.devices()
    n_dev = len(devices)
    mesh = jax.sharding.Mesh(np.array(devices), ('data',))
    act_spec = jax.sharding.PartitionSpec('data', None, None)
    mask_spec = jax.sharding.PartitionSpec('data', None)
    rng = np.random.default_rng(29)
    # 16x16 = 256 rows per shard so shards can hit different capacity buckets.
    act = jax.device_put(
        jnp.asarray(rng.standard_normal((n_dev * 16, 16, 128)) * 0.2),
        jax.sharding.NamedSharding(mesh, act_spec),
    )
    emb = jnp.asarray(rng.standard_normal((512, 128)) * 0.1)
    tgt = jax.device_put(
        jnp.asarray(rng.integers(0, 512, size=(n_dev * 16, 16, 4)), jnp.int32),
        jax.sharding.NamedSharding(mesh, act_spec),
    )
    weights_np = np.zeros((n_dev, 16, 16), dtype=np.float32)
    for dev_idx in range(n_dev):
      active_rows = 32 if dev_idx % 2 == 0 else 200
      weights_np[dev_idx].reshape(-1)[:active_rows] = 1.0
    weights = jax.device_put(
        jnp.asarray(weights_np.reshape(n_dev * 16, 16)),
        jax.sharding.NamedSharding(mesh, mask_spec),
    )

    def loss_fn(a, e, *, flash: bool):
      return binary_cross_entropy_ops.cut_binary_cross_entropy(
          a,
          e,
          tgt,
          weights=weights,
          block_v=256,
          block_n=128,
          mesh=mesh,
          act_spec=act_spec,
          use_pallas=False,
          optimize_large_l=True,
          use_flash_bce=flash,
      )

    ref_val, (ref_da, ref_de) = jax.jit(
        jax.value_and_grad(lambda a, e: loss_fn(a, e, flash=False), (0, 1))
    )(act, emb)
    with (
        mock.patch.object(
            binary_cross_entropy_ops,
            '_prefers_uncompacted_rows',
            return_value=False,
        ),
        mock.patch.object(
            binary_cross_entropy_ops,
            '_compacted_local_fwd',
            wraps=binary_cross_entropy_ops._compacted_local_fwd,
        ) as mock_fwd,
    ):
      got_val, (got_da, got_de) = jax.jit(
          jax.value_and_grad(lambda a, e: loss_fn(a, e, flash=True), (0, 1))
      )(act, emb)

    # `_sharded_bwd` uses `_compacted_local_bwd` directly with saved `bkt_idx`,
    # so `_compacted_local_fwd` is traced once (for forward only).
    self.assertEqual(mock_fwd.call_count, 1)
    np.testing.assert_allclose(got_val, ref_val, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_da, ref_da, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_de, ref_de, rtol=1e-4, atol=1e-5)


class UniqueValidTargetsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='1d',
          targets=[-1, 3, 1, 3, 4, 7],
          vocab=4,
          exp_t=[0, 1, 3, 0, 0, 0],
          exp_valid=[0, 1, 1, 0, 0, 0],
      ),
      dict(
          testcase_name='3d',
          targets=[
              [[-1, 2, 2], [3, 0, 3], [1, 1, 4]],
              [[0, 4, 2], [2, 1, 0], [-1, 4, 5]],
          ],
          vocab=4,
          exp_t=[
              [[0, 2, 0], [0, 3, 0], [1, 0, 0]],
              [[0, 2, 0], [0, 1, 2], [0, 0, 0]],
          ],
          exp_valid=[
              [[0, 1, 0], [1, 1, 0], [1, 0, 0]],
              [[1, 1, 0], [1, 1, 1], [0, 0, 0]],
          ],
      ),
      dict(
          testcase_name='l0',
          targets=[[]],
          vocab=4,
          exp_t=[[]],
          exp_valid=[[]],
      ),
      dict(
          testcase_name='l1_valid',
          targets=[2],
          vocab=4,
          exp_t=[2],
          exp_valid=[1],
      ),
      dict(
          testcase_name='l1_invalid',
          targets=[4],
          vocab=4,
          exp_t=[0],
          exp_valid=[0],
      ),
      dict(
          testcase_name='int8',
          targets=[-1, 127, 127],
          vocab=300,
          exp_t=[0, 127, 0],
          exp_valid=[0, 1, 0],
          dtype=jnp.int8,
      ),
      dict(
          testcase_name='uint8',
          targets=[255, 0, 255],
          vocab=300,
          exp_t=[0, 255, 0],
          exp_valid=[1, 1, 0],
          dtype=jnp.uint8,
      ),
      dict(
          testcase_name='int16',
          targets=[-1, 32767, 32767],
          vocab=70000,
          exp_t=[0, 32767, 0],
          exp_valid=[0, 1, 0],
          dtype=jnp.int16,
      ),
      dict(
          testcase_name='uint16',
          targets=[65535, 1, 65535],
          vocab=70000,
          exp_t=[1, 65535, 0],
          exp_valid=[1, 1, 0],
          dtype=jnp.uint16,
      ),
      dict(
          testcase_name='uint32',
          targets=[2**32 - 1, 3, 0, 3, 4],
          vocab=4,
          exp_t=[0, 3, 0, 0, 0],
          exp_valid=[1, 1, 0, 0, 0],
          dtype=jnp.uint32,
          exp_dtype=jnp.uint32,
      ),
  )
  def test_unique_valid_targets(
      self,
      targets: Sequence[Any],
      vocab: int,
      exp_t: Sequence[Any],
      exp_valid: Sequence[Any],
      dtype: jax.typing.DTypeLike = jnp.int32,
      exp_dtype: jax.typing.DTypeLike = jnp.int32,
  ) -> None:
    safe_t, valid = binary_cross_entropy_ops.unique_valid_targets(
        jnp.asarray(targets, dtype), vocab
    )
    self.assertEqual((safe_t.dtype, valid.dtype), (exp_dtype, jnp.bool_))
    np.testing.assert_array_equal(safe_t, np.asarray(exp_t, exp_dtype))
    np.testing.assert_array_equal(valid, np.asarray(exp_valid, bool))

  @parameterized.named_parameters(
      ('vocab_zero', [0, 1], np.int32, 0, '`vocab` must be a positive integer'),
      ('vocab_neg', [0, 1], np.int32, -1, '`vocab` must be a positive integer'),
      ('vocab_bool', [0, 1], np.int32, True, '`vocab` must be a positive'),
      ('vocab_float', [0, 1], np.int32, 2.5, '`vocab` must be a positive'),
      ('float_targets', [0.0, 1.0], np.float32, 4, 'integer array.*float32'),
      ('bool_targets', [True, False], np.bool_, 4, 'integer array.*bool'),
      ('scalar_targets', 1, np.int32, 4, r'integer array.*shape=\(\)'),
  )
  def test_unique_valid_targets_raises(self, targets, dtype, vocab, msg):
    with self.assertRaisesRegex(ValueError, msg):
      binary_cross_entropy_ops.unique_valid_targets(
          jnp.asarray(targets, dtype), vocab
      )

  def test_build_bwd_pos_buckets_int8_targets(self) -> None:
    targets_i8 = jnp.asarray([[-1, 127, 127]], jnp.int8)
    build_buckets = jax.jit(
        binary_cross_entropy_ops._build_bwd_pos_buckets,
        static_argnums=(1, 2, 3),
    )
    off_i8, pk_i8 = build_buckets(targets_i8, 300, 128, 3)
    off_i32, pk_i32 = build_buckets(targets_i8.astype(jnp.int32), 300, 128, 3)
    np.testing.assert_array_equal(off_i8, np.asarray([0, 1, 1, 1], np.int32))
    np.testing.assert_array_equal(off_i8, off_i32)
    np.testing.assert_array_equal(pk_i8, pk_i32)


class SparseBinaryCrossEntropyFromLogitsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('asymmetric', [0.0, 2.0, -1.0, 1.0], [-1, 2, 1, 1, 4], 0.8616496),
      ('neg_inf_non_pos', [-np.inf, 0.0], [-1], float(np.log(2.0) / 2.0)),
  )
  def test_sparse_bce_from_logits_literal_oracle(
      self, logits, targets, expected
  ):
    loss = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits(
        jnp.asarray(logits, jnp.float32), jnp.asarray(targets, jnp.int32)
    )
    np.testing.assert_allclose(loss, expected, atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
      ('bf16', jnp.bfloat16, 500.0),
      ('f16', jnp.float16, 2048.0),
  )
  def test_sparse_bce_from_logits_accumulates_in_f32(
      self, dtype: jax.typing.DTypeLike, pos_logit: float
  ) -> None:
    fn = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits
    # 500 in bf16 and 2048 in f16 absorb log(2) unless accumulated in f32.
    loss = fn(jnp.asarray([pos_logit, 0.0], dtype), jnp.asarray([0], jnp.int32))
    self.assertEqual(loss.dtype, dtype)
    np.testing.assert_allclose(
        loss.astype(jnp.float32), float(np.log(2.0) / 2.0), rtol=1e-2
    )

  def test_sparse_bce_from_logits_bf16_precision_and_grad(self) -> None:
    fn = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits
    # Softplus in bf16 collapses z >= 5.0 to 0 loss and z >= 7.0 to 0 grad.
    logits = jnp.asarray([[5.0, -20.0], [7.0, -20.0]], jnp.bfloat16)
    tgt = jnp.asarray([[0], [0]], jnp.int32)
    loss = fn(logits, tgt)
    self.assertEqual(loss.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        loss.astype(jnp.float32), [3.357675e-3, 4.557343e-4], rtol=2e-2
    )
    grad = jax.grad(lambda z: jnp.sum(fn(z, tgt)))(logits)
    self.assertEqual(grad.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        grad[:, 0].astype(jnp.float32), [-3.346425e-3, -4.555256e-4], rtol=2e-2
    )

  def test_sparse_bce_from_logits_pos_inf_nan(self):
    loss = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits(
        jnp.asarray([np.inf, 0.0], jnp.float32), jnp.asarray([0], jnp.int32)
    )
    self.assertTrue(bool(jnp.isnan(loss)))

  @parameterized.named_parameters(
      dict(testcase_name='1d', shape=(8,), targets=[-1, 2, 2, 8, 9]),
      dict(
          testcase_name='3d',
          shape=(2, 3, 8),
          targets=[
              [[1, 1, -1], [8, -2, 9], [0, 3, 3]],
              [[0, 7, 3], [5, -1, 5], [4, 2, 8]],
          ],
      ),
      dict(testcase_name='l0', shape=(2, 4), targets=[[], []]),
      dict(
          testcase_name='int8',
          shape=(1, 300),
          targets=[[127, -1, 127]],
          tgt_dtype=jnp.int8,
      ),
      dict(
          testcase_name='pos20',
          shape=(1, 8),
          targets=[[0, 1, -1]],
          tol=(1e-6, 1e-4),
          offset=20.0,
      ),
      dict(
          testcase_name='bf16',
          shape=(1, 16),
          targets=[[0, 5, -1]],
          dtype=jnp.bfloat16,
          tol=(5e-3, 5e-3),
      ),
      dict(
          testcase_name='f16',
          shape=(1, 16),
          targets=[[0, 5, -1]],
          dtype=jnp.float16,
          tol=(1e-4, 1e-3),
      ),
  )
  def test_sparse_bce_from_logits_matches_keras(
      self,
      shape,
      targets,
      dtype=jnp.float32,
      tgt_dtype=jnp.int32,
      tol=(1e-6, 1e-5),
      offset=0.0,
  ):
    atol, rtol = tol
    logits = jax.random.normal(jax.random.PRNGKey(0), shape, dtype) + offset
    tgt = jnp.asarray(targets, tgt_dtype)
    fn = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits
    loss_eager, loss_jit = fn(logits, tgt), jax.jit(fn)(logits, tgt)
    hot = jax.nn.one_hot(tgt.astype(jnp.int32), shape[-1]) > 0
    multi_hot = jnp.any(hot, axis=-2).astype(jnp.float32)
    ref = keras.losses.binary_crossentropy(
        multi_hot, logits.astype(jnp.float32), from_logits=True
    )
    self.assertEqual((loss_eager.dtype, loss_jit.dtype), (dtype, dtype))
    np.testing.assert_allclose(loss_eager, ref, atol=atol, rtol=rtol)
    np.testing.assert_allclose(loss_jit, ref, atol=atol, rtol=rtol)

  def test_sparse_bce_from_logits_vmap(self) -> None:
    fn = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits
    logits = jax.random.normal(jax.random.PRNGKey(1), (3, 8), jnp.float32)
    targets = jnp.asarray(
        [[0, 2, 2, -1], [-1, 8, 1, 7], [-1, -1, -1, -1]], jnp.int32
    )
    out = jax.vmap(fn)(logits, targets)
    self.assertEqual((out.shape, out.dtype), ((3,), jnp.float32))
    np.testing.assert_allclose(out, fn(logits, targets), atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
      ('scalar_logits', (), jnp.float32, (1,), jnp.int32, 'floating-point'),
      ('int_logits', (2, 4), jnp.int32, (2, 2), jnp.int32, 'floating.*int32'),
      ('rank_3d_2d', (2, 3, 4), jnp.float32, (2, 3), jnp.int32, 'rank 3'),
      ('rank_1d_0d', (4,), jnp.float32, (), jnp.int32, 'rank 1'),
      ('shape_mismatch', (2, 3, 4), jnp.float32, (2, 4, 2), jnp.int32, 'lead'),
      ('empty_vocab', (2, 0), jnp.float32, (2, 2), jnp.int32, '`vocab`'),
      ('float_targets', (2, 4), jnp.float32, (2, 2), jnp.float32, 'float32'),
  )
  def test_sparse_bce_from_logits_raises(
      self, logits_shape, logits_dtype, targets_shape, targets_dtype, msg
  ):
    fn = binary_cross_entropy_ops.sparse_binary_cross_entropy_from_logits
    with self.assertRaisesRegex(ValueError, msg):
      fn(
          jnp.zeros(logits_shape, logits_dtype),
          jnp.zeros(targets_shape, targets_dtype),
      )


if __name__ == '__main__':
  absltest.main()
