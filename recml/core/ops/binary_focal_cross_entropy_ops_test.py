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
"""Tests for binary_focal_cross_entropy_ops."""

from collections.abc import Sequence
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import keras
import numpy as np
from recml.core.ops import binary_focal_cross_entropy_ops

_BYTES_IN_MB = 1024 * 1024

P = jax.sharding.PartitionSpec


def _naive_focal_bce(
    activations,
    embeddings,
    targets,
    weights=None,
    gamma=2.0,
    alpha=0.25,
    apply_class_balancing=False,
):
  """Naive implementation that materializes full logits matrix for focal loss.

  Ground truth for the correctness tests below. Do not replace with
  `keras.losses.binary_focal_crossentropy` which calls
  `keras.ops.binary_crossentropy(..., from_logits=False)`.

  Both compute `w * (1 - p_t) ** gamma * BCE(x, y)` with the same `w` and
  `p_t`. Only `BCE` differs, for a logit `x`, target `y`, `p = sigmoid(x)`:

      Keras: -y * log(p) - (1 - y) * log(1 - p)    # probability space
      Here:  max(x, 0) - x * y + log1p(exp(-|x|))  # logit space

  These are equal over the reals, but in float32 they diverge because
  `sigmoid(x)` saturates: above `x ~= 16.6` it rounds to exactly 1.0, so
  `log(1 - p)` loses all information about `x`, and Keras's clip to
  `[1e-7, 1 - 1e-7]` then caps the loss. The logit form never
  materializes `p` and stays exact, so the two disagree precisely on
  confidently wrong predictions, whose true loss exceeds that cap.

  Args:
    activations: The activations from the model.
    embeddings: The embeddings from the model.
    targets: The targets from the dataset.
    weights: The weights for each target.
    gamma: The gamma parameter for the focal loss.
    alpha: The alpha parameter for the focal loss.
    apply_class_balancing: Whether to apply class balancing.

  Returns:
    A tuple of (loss, loss_per_target).
  """
  vocab_size = embeddings.shape[0]
  logits = jnp.matmul(activations, embeddings.T)  # (B, N, V)

  # targets: (B, N, L) -> multi_hot: (B, N, V)
  one_hot = jax.nn.one_hot(targets, vocab_size, axis=-1)  # (B, N, L, V)
  multi_hot = jnp.max(one_hot, axis=-2)  # (B, N, V)

  # `1 - p_t = sigmoid(-s * x)` with `s = 2y - 1`, so the focal factor is
  # formed in log space. Differentiating `jnp.power(1 - p_t, gamma)` directly
  # gives `gamma * (1 - p_t) ** (gamma - 1) * 0 = inf * 0 = nan` for
  # `gamma < 1` (including `gamma == 0`) wherever float32 sigmoid saturates to
  # `1 - p_t == 0`.
  signs = 2.0 * multi_hot - 1.0
  focal_factor = jnp.exp(gamma * jax.nn.log_sigmoid(-signs * logits))

  # Compute stable BCE loss per class
  # Loss = max(x, 0) - x * y + log(1 + exp(-|x|))
  bce_losses = (
      jnp.maximum(logits, 0.0)
      - logits * multi_hot
      + jnp.log1p(jnp.exp(-jnp.abs(logits)))
  )
  losses = focal_factor * bce_losses
  if apply_class_balancing:
    weight = multi_hot * alpha + (1.0 - multi_hot) * (1.0 - alpha)
    losses = weight * losses

  loss_per_target = jnp.mean(losses, axis=-1)

  if weights is not None:
    loss_per_target = loss_per_target * weights
    weight_sum = jnp.sum(weights)
  else:
    weight_sum = np.prod(activations.shape[:-1])

  loss = jnp.sum(loss_per_target) / (weight_sum + 1e-7)
  return loss, loss_per_target


_sparse_focal = (
    binary_focal_cross_entropy_ops.sparse_binary_focal_cross_entropy_from_logits
)


class BinaryFocalCrossEntropyOpsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform == 'tpu':
      vmem = pltpu.get_tpu_info().vmem_capacity_bytes
      logging.info(
          'VMEM capacity: %d bytes (%.2f MB)',
          vmem,
          vmem / _BYTES_IN_MB,
      )

  @parameterized.named_parameters(
      ('standard_gamma2', 2, 256, 128, 1024, 4, 256, 2.0, 0.25, True),
      ('no_balancing', 2, 256, 128, 1024, 4, 256, 2.0, 0.25, False),
      ('gamma0', 2, 256, 128, 1024, 4, 256, 0.0, 0.25, True),
      ('unaligned_vocab', 2, 256, 128, 1000, 4, 256, 2.0, 0.25, True),
      ('unaligned_seq_len', 2, 130, 128, 1024, 4, 256, 1.5, 0.25, True),
      ('single_label', 2, 256, 128, 1024, 1, 256, 2.0, 0.25, True),
  )
  def test_cut_focal_bce_correctness(
      self,
      batch,
      seq_len,
      hidden_dim,
      vocab_size,
      num_labels,
      block_v,
      gamma,
      alpha,
      apply_class_balancing,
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

    # naive Focal BCE
    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(
          act,
          emb,
          targets,
          gamma=gamma,
          alpha=alpha,
          apply_class_balancing=apply_class_balancing,
      )
      return loss

    grad_naive_fn = jax.jit(jax.grad(run_naive, argnums=(0, 1)))
    loss_naive = run_naive(activations, embeddings)
    g_act_naive, g_emb_naive = grad_naive_fn(activations, embeddings)

    # cut Focal BCE
    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          gamma=gamma,
          alpha=alpha,
          apply_class_balancing=apply_class_balancing,
      )

    grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    loss_cut = run_cut(activations, embeddings)
    g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    # Compare
    np.testing.assert_allclose(loss_cut, loss_naive, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_cut, g_act_naive, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_naive, atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ('4d_act_4d_tgt_pallas', (2, 2, 64, 32), (2, 2, 64, 2), True),
      ('4d_act_3d_tgt_pallas', (3, 2, 64, 32), (2, 64, 2), True),
      ('4d_act_4d_tgt_pure_jax', (2, 2, 64, 32), (2, 2, 64, 2), False),
      ('4d_act_3d_tgt_pure_jax', (3, 2, 64, 32), (2, 64, 2), False),
  )
  def test_cut_focal_bce_4d(self, act_shape, tgt_shape, use_pallas):
    vocab_size, block_v = 256, 128
    hidden_dim = act_shape[-1]
    key = jax.random.PRNGKey(42)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, act_shape)
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(key_tgt, tgt_shape, 0, vocab_size)

    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(act, emb, targets)
      return loss

    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=use_pallas
      )

    grad_naive_fn = jax.jit(jax.grad(run_naive, argnums=(0, 1)))
    loss_naive = run_naive(activations, embeddings)
    g_act_naive, g_emb_naive = grad_naive_fn(activations, embeddings)

    grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    loss_cut = run_cut(activations, embeddings)
    g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    np.testing.assert_allclose(loss_cut, loss_naive, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(g_act_cut, g_act_naive, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(g_emb_cut, g_emb_naive, atol=1e-3, rtol=1e-3)

  def test_focal_bce_v_blocks_exact(self):
    activations = jnp.ones((2, 64, 32))
    embeddings = jnp.ones((250, 32))
    targets = jnp.zeros((2, 64, 2), dtype=jnp.int32)
    block_v = 100

    # vocab = 250, block_v = 100 -> v_blocks = 3 (ceil(250/100) = 3)
    with mock.patch.object(jax.lax, 'scan', wraps=jax.lax.scan) as mock_scan:
      binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          activations, embeddings, targets, block_v=block_v
      )
      self.assertEqual(mock_scan.call_args[0][2].shape[0], 3)

  # --- `block_v` plumbing. ---
  # `_auto_block_v` / `_local_tokens` are re-exported from
  # `binary_cross_entropy_ops` and unit-tested there; these two tests only
  # cover this op's own call site and clamp.

  def test_cut_focal_bce_auto_block_v(self):
    """`block_v=None` must go through `_local_tokens` / `_auto_block_v`."""
    vocab_size = 512
    activations = jnp.ones((2, 64, 32))
    embeddings = jnp.ones((vocab_size, 32))
    targets = jnp.zeros((2, 64, 2), dtype=jnp.int32)

    with mock.patch.object(
        binary_focal_cross_entropy_ops,
        '_cut_binary_focal_cross_entropy',
        wraps=binary_focal_cross_entropy_ops._cut_binary_focal_cross_entropy,
    ) as mock_fn:
      binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          activations, embeddings, targets
      )
      config = mock_fn.call_args[0][0]

    # 128 tokens leave room for the whole vocab in the logits budget of every
    # chip, so the auto-picked block size is the (clamped) vocab size.
    self.assertEqual(config.block_v, vocab_size)
    self.assertEqual(
        config.block_v,
        binary_focal_cross_entropy_ops._auto_block_v(
            binary_focal_cross_entropy_ops._local_tokens(activations),
            vocab_size,
        ),
    )

  def test_cut_focal_bce_block_v_capped_at_vocab(self):
    vocab_size = 200
    activations = jnp.ones((2, 64, 32))
    embeddings = jnp.ones((vocab_size, 32))
    targets = jnp.zeros((2, 64, 2), dtype=jnp.int32)

    with mock.patch.object(
        binary_focal_cross_entropy_ops,
        '_cut_binary_focal_cross_entropy',
        wraps=binary_focal_cross_entropy_ops._cut_binary_focal_cross_entropy,
    ) as mock_fn:
      binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          activations, embeddings, targets, block_v=1000
      )
      config = mock_fn.call_args[0][0]

    self.assertEqual(config.block_v, vocab_size)

  # --- Target id edge cases. ---
  # The focal op matches target ids in its own `_focal_bce_fwd_chunk` and in
  # its own Pallas backward kernel, so these are not covered by the plain BCE
  # tests.

  def test_cut_focal_bce_ignores_out_of_range_target_ids(self):
    """Ids outside `[0, V)` carry no label; that is how padding is spelled."""
    vocab_size, block_v = 128, 64
    key_act, key_emb = jax.random.split(jax.random.PRNGKey(7))
    activations = jax.random.normal(key_act, (2, 64, 32))
    embeddings = jax.random.normal(key_emb, (vocab_size, 32))

    # One real label, plus a padding slot spelled two different ways.
    real = jnp.full((2, 64, 1), 5, dtype=jnp.int32)
    negative_padded = jnp.concatenate([real, jnp.full_like(real, -1)], axis=-1)
    above_vocab_padded = jnp.concatenate(
        [real, jnp.full_like(real, vocab_size)], axis=-1
    )

    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(act, emb, real)
      return loss

    loss_reference = run_naive(activations, embeddings)
    g_act_reference, g_emb_reference = jax.jit(
        jax.grad(run_naive, argnums=(0, 1))
    )(activations, embeddings)

    for targets in (negative_padded, above_vocab_padded):

      def run_cut(act, emb, targets=targets):
        return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
            act, emb, targets, block_v=block_v
        )

      loss = run_cut(activations, embeddings)
      g_act, g_emb = jax.jit(jax.grad(run_cut, argnums=(0, 1)))(
          activations, embeddings
      )

      np.testing.assert_allclose(loss, loss_reference, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(g_act, g_act_reference, atol=1e-4, rtol=1e-4)
      np.testing.assert_allclose(g_emb, g_emb_reference, atol=1e-4, rtol=1e-4)

  def test_cut_focal_bce_duplicate_target_ids(self):
    """A label repeated across the L axis must not be counted twice."""
    vocab_size, block_v = 128, 64
    key_act, key_emb = jax.random.split(jax.random.PRNGKey(11))
    activations = jax.random.normal(key_act, (2, 64, 32))
    embeddings = jax.random.normal(key_emb, (vocab_size, 32))

    single = jnp.full((2, 64, 1), 5, dtype=jnp.int32)
    duplicated = jnp.full((2, 64, 3), 5, dtype=jnp.int32)

    def run_cut(act, emb, targets):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=block_v
      )

    loss_single = run_cut(activations, embeddings, single)
    loss_duplicated = run_cut(activations, embeddings, duplicated)
    g_single = jax.jit(
        jax.grad(lambda a, e: run_cut(a, e, single), argnums=(0, 1))
    )(activations, embeddings)
    g_duplicated = jax.jit(
        jax.grad(lambda a, e: run_cut(a, e, duplicated), argnums=(0, 1))
    )(activations, embeddings)

    np.testing.assert_allclose(
        loss_duplicated, loss_single, atol=1e-6, rtol=1e-6
    )
    for g_dup, g_ref in zip(g_duplicated, g_single):
      np.testing.assert_allclose(g_dup, g_ref, atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
      ('gamma2', 2.0, 0.25, False),
      ('gamma0', 0.0, 0.25, False),
      ('gamma2_class_balanced', 2.0, 0.25, True),
  )
  def test_cut_focal_bce_zero_logits(self, gamma, alpha, apply_class_balancing):
    """Zero logits give an analytic loss of `0.5 ** gamma * log(2)` per class."""
    vocab_size, block_v = 128, 64
    activations = jnp.zeros((2, 8, 16))
    embeddings = jnp.ones((vocab_size, 16))
    # A valid id, a duplicate of it, and both flavours of out-of-range padding,
    # i.e. exactly one positive class per position.
    targets = jnp.tile(
        jnp.array([[5, 5, -1, vocab_size]], dtype=jnp.int32), (2, 8, 1)
    )

    loss = binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
        activations,
        embeddings,
        targets,
        block_v=block_v,
        gamma=gamma,
        alpha=alpha,
        apply_class_balancing=apply_class_balancing,
    )

    # At zero logits p_t = 0.5 for positives and negatives alike, so every
    # class contributes `(1 - 0.5) ** gamma * log(2)`.
    expected = 0.5**gamma * np.log(2.0)
    if apply_class_balancing:
      # The class weights only differ for the single positive class, and the
      # loss is averaged over the vocab.
      expected *= (alpha + (vocab_size - 1) * (1.0 - alpha)) / vocab_size
    np.testing.assert_allclose(loss, expected, atol=1e-6, rtol=1e-6)

  def test_cut_focal_bce_with_sharded_embeddings(self):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 64, 32, 256, 2
    key = jax.random.PRNGKey(0)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devices), ('devices',))
    act_sharding = jax.sharding.NamedSharding(
        mesh, P('devices', None, None)
    )
    emb_sharding = jax.sharding.NamedSharding(
        mesh, P('devices', None)
    )
    activations_sharded = jax.device_put(activations, act_sharding)
    embeddings_sharded = jax.device_put(embeddings, emb_sharding)

    # The embeddings must be replicated before the chunked matmul so that the
    # scan over vocab blocks does not trigger a collective per block. Assert on
    # the sharding the inner op actually receives rather than on how many
    # `with_sharding_constraint` calls were made. The activations' hidden dim
    # is replicated one level down, in the shared `_replicate_hidden_dim`,
    # which is covered in `binary_cross_entropy_ops_test`.
    with mock.patch.object(
        binary_focal_cross_entropy_ops,
        '_cut_binary_focal_cross_entropy',
        wraps=binary_focal_cross_entropy_ops._cut_binary_focal_cross_entropy,
    ) as mock_fn:
      loss_cut = binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          activations_sharded,
          embeddings_sharded,
          targets,
          block_v=128,
      )
      _, inner_activations, inner_embeddings, _ = mock_fn.call_args[0]

    self.assertEqual(
        inner_embeddings.sharding.spec, P()
    )
    self.assertTrue(inner_embeddings.sharding.is_fully_replicated)
    # The token axes keep their sharding; only the vocab axis is gathered.
    self.assertEqual(
        inner_activations.sharding.spec,
        P('devices', None, None),
    )

    # Sharding must not change the answer.
    loss_naive, _ = _naive_focal_bce(activations, embeddings, targets)
    np.testing.assert_allclose(loss_cut, loss_naive, atol=1e-5, rtol=1e-5)

    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=128
      )

    # Same for the backward pass: assert the gradients, not that a sharding
    # constraint was called. Here the shardings are inferred from the input
    # arrays; the explicit mesh / act_spec / emb_spec path is covered by
    # `test_cut_focal_bce_sharded_backward`.
    grad_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    g_act, g_emb = grad_fn(activations_sharded, embeddings_sharded)
    g_act_ref, g_emb_ref = grad_fn(activations, embeddings)

    np.testing.assert_allclose(g_act, g_act_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_emb, g_emb_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ('pure_jax', False),
      ('pallas', True),
  )
  def test_cut_focal_bce_sharded_backward(self, use_pallas):
    """Covers the backward pass when embeddings are vocab-sharded.

    `block_v` is chosen against the *global* vocab, but under
    `_focal_bce_bwd_sharded`'s shard_map each shard only holds `vocab_size /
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
    # makes `_focal_bce_bwd_sharded`'s dp_axes/psum bookkeeping incoherent.
    num_vocab_shards = jax.device_count()
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(1, num_vocab_shards),
        ('data', 'model'),
    )
    act_spec = P('data', None, None)
    emb_spec = P('model', None)

    def run_cut(act, emb, **kwargs):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=use_pallas, **kwargs
      )

    # Passing mesh/act_spec/emb_spec is what forces `_focal_bce_bwd_sharded`
    # down the shard_map branch, where each shard sees only `vocab_size /
    # num_devices` embedding rows.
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
  def test_cut_focal_bce_sharded_backward_hidden_dim_and_short_specs(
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
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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
  def test_cut_focal_bce_correctness_large_sequence(self, seq_len):
    # Force chunk_n=128 so `n = batch * seq_len` (256 or 260) exceeds `chunk_n`
    # on every platform and exercises both the exact-multiple (`padded_n == n`)
    # and padded (`padded_n > n`) branches of `_focal_bce_bwd_pallas_chunked_n`.
    batch, hidden_dim, vocab_size, num_labels = 2, 128, 256, 4
    block_v = 128

    key = jax.random.PRNGKey(42)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(act, emb, targets)
      return loss

    grad_naive_fn = jax.jit(jax.grad(run_naive, argnums=(0, 1)))
    loss_naive = run_naive(activations, embeddings)
    g_act_naive, g_emb_naive = grad_naive_fn(activations, embeddings)

    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=block_v
      )

    with mock.patch.object(
        binary_focal_cross_entropy_ops, '_max_safe_chunk_n', return_value=128
    ):
      grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
      loss_cut = run_cut(activations, embeddings)
      g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    np.testing.assert_allclose(loss_cut, loss_naive, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act_cut, g_act_naive, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_naive, atol=1e-4, rtol=1e-4)

  def test_cut_focal_bce_metrics(self):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 64, 32, 128, 2
    key = jax.random.PRNGKey(1)
    activations = jax.random.normal(key, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key, (batch, seq_len, num_labels), 0, vocab_size
    )

    loss, tp, fp, fn, tn = (
        binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
            activations,
            embeddings,
            targets,
            return_metrics=True,
            gamma=2.0,
            alpha=0.25,
            apply_class_balancing=True,
        )
    )
    self.assertIsNotNone(loss)
    self.assertIsNotNone(tp)
    self.assertIsNotNone(fp)
    self.assertIsNotNone(fn)
    self.assertIsNotNone(tn)

  @parameterized.named_parameters(
      ('gamma0p5_pallas', 0.5, True),
      ('gamma0p5_pure_jax', 0.5, False),
      ('gamma0p25_balanced_pallas', 0.25, True),
      ('gamma1_boundary_pallas', 1.0, True),
  )
  def test_cut_focal_bce_fractional_gamma(self, gamma, use_pallas):
    """Gradients must be exact for `0 < gamma < 1`.

    The derivative contains `(1 - p_t) ** (gamma - 1)`, a negative power for
    fractional `gamma`; clamping that exponent at 0 silently drops the second
    term of the gradient while leaving the forward loss correct.

    Args:
      gamma: Fractional focusing parameter.
      use_pallas: Whether to use the Pallas backward kernel.
    """
    vocab_size, block_v = 256, 128
    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(3), 3)
    activations = jax.random.normal(key_act, (2, 64, 32))
    embeddings = jax.random.normal(key_emb, (vocab_size, 32))
    targets = jax.random.randint(key_tgt, (2, 64, 2), 0, vocab_size)
    apply_class_balancing = gamma == 0.25

    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(
          act,
          emb,
          targets,
          gamma=gamma,
          apply_class_balancing=apply_class_balancing,
      )
      return loss

    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          gamma=gamma,
          apply_class_balancing=apply_class_balancing,
          use_pallas=use_pallas,
      )

    g_act_naive, g_emb_naive = jax.jit(jax.grad(run_naive, argnums=(0, 1)))(
        activations, embeddings
    )
    g_act_cut, g_emb_cut = jax.jit(jax.grad(run_cut, argnums=(0, 1)))(
        activations, embeddings
    )

    np.testing.assert_allclose(
        run_cut(activations, embeddings),
        run_naive(activations, embeddings),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(g_act_cut, g_act_naive, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_cut, g_emb_naive, atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ('pallas', True),
      ('pure_jax', False),
  )
  def test_cut_focal_bce_weighted_metrics_and_backward(self, use_pallas):
    """Covers `weights` with `return_metrics` and backprop through metrics."""
    vocab_size, block_v = 128, 64
    key_act, key_emb, key_tgt, key_w = jax.random.split(
        jax.random.PRNGKey(5), 4
    )
    activations = jax.random.normal(key_act, (2, 16, 32))
    embeddings = jax.random.normal(key_emb, (vocab_size, 32))
    targets = jax.random.randint(key_tgt, (2, 16, 2), 0, vocab_size)
    weights = jax.random.bernoulli(key_w, 0.7, (2, 16)).astype(jnp.float32)

    def run_cut(act, emb):
      loss, losses, tp, fp, fn, tn = (
          binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
              act,
              emb,
              targets,
              weights,
              block_v=block_v,
              return_per_target_losses=True,
              return_metrics=True,
              use_pallas=use_pallas,
          )
      )
      return loss, (losses, tp, fp, fn, tn)

    def run_naive(act, emb):
      return _naive_focal_bce(act, emb, targets, weights=weights)

    (loss, (losses, tp, fp, fn, tn)), (g_act, g_emb) = jax.jit(
        jax.value_and_grad(run_cut, argnums=(0, 1), has_aux=True)
    )(activations, embeddings)
    (loss_ref, losses_ref), (g_act_ref, g_emb_ref) = jax.jit(
        jax.value_and_grad(run_naive, argnums=(0, 1), has_aux=True)
    )(activations, embeddings)

    np.testing.assert_allclose(loss, loss_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(losses, losses_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_act, g_act_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb, g_emb_ref, atol=1e-4, rtol=1e-4)

    # Weighted confusion counts from the materialized logits.
    logits = jnp.matmul(activations, embeddings.T)
    multi_hot = jnp.max(jax.nn.one_hot(targets, vocab_size), axis=-2) > 0
    preds = logits > 0.0
    w = weights[..., None]
    np.testing.assert_allclose(tp, jnp.sum((multi_hot & preds) * w), rtol=1e-6)
    np.testing.assert_allclose(fp, jnp.sum((~multi_hot & preds) * w), rtol=1e-6)
    np.testing.assert_allclose(fn, jnp.sum((multi_hot & ~preds) * w), rtol=1e-6)
    np.testing.assert_allclose(
        tn, jnp.sum((~multi_hot & ~preds) * w), rtol=1e-6
    )

  @parameterized.named_parameters(
      ('unweighted_no_per_target_losses', False, False),
      ('weighted_no_per_target_losses', True, False),
      ('weighted_with_per_target_losses', True, True),
  )
  def test_cut_focal_bce_per_target_metrics(
      self, use_weights: bool, return_per_target_losses: bool
  ):
    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 16, 32, 128, 2
    block_v = 64
    key_act, key_emb, key_tgt, key_w = jax.random.split(
        jax.random.PRNGKey(19), 4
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

    res = binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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

    loss_ref, losses_ref = _naive_focal_bce(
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

  @parameterized.named_parameters(
      ('4d_tgt', True),
      ('3d_shared_tgt', False),
  )
  def test_cut_focal_bce_sharded_backward_4d_pallas(self, targets_4d):
    """Covers the Pallas group-loop fallback inside the shard_map backward."""
    num_devices = jax.device_count()
    groups, batch, seq_len, hidden_dim = 2, 2 * num_devices, 64, 32
    vocab_size, block_v = 256, 128

    key_act, key_emb, key_tgt = jax.random.split(jax.random.PRNGKey(9), 3)
    activations = jax.random.normal(
        key_act, (groups, batch, seq_len, hidden_dim)
    )
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    tgt_shape = (
        (groups, batch, seq_len, 2) if targets_4d else (batch, seq_len, 2)
    )
    targets = jax.random.randint(key_tgt, tgt_shape, 0, vocab_size)

    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(num_devices, 1), ('data', 'model')
    )
    act_spec = P(None, 'data')
    emb_spec = P()

    def run_cut(act, emb, **kwargs):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act, emb, targets, block_v=block_v, use_pallas=True, **kwargs
      )

    def run_naive(act, emb):
      loss, _ = _naive_focal_bce(act, emb, targets)
      return loss

    g_act_sharded, g_emb_sharded = jax.jit(
        jax.grad(
            lambda a, e: run_cut(
                a, e, mesh=mesh, act_spec=act_spec, emb_spec=emb_spec
            ),
            argnums=(0, 1),
        )
    )(
        jax.device_put(activations, jax.sharding.NamedSharding(mesh, act_spec)),
        jax.device_put(embeddings, jax.sharding.NamedSharding(mesh, emb_spec)),
    )
    g_act_ref, g_emb_ref = jax.jit(jax.grad(run_naive, argnums=(0, 1)))(
        activations, embeddings
    )

    np.testing.assert_allclose(g_act_sharded, g_act_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_sharded, g_emb_ref, atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ('standard_gamma2', 2, 64, 32, 128, 2, 64, 2.0, 0.25, True),
      ('no_balancing', 2, 64, 32, 128, 2, 64, 2.0, 0.25, False),
  )
  def test_cut_focal_bce_vs_keras(
      self,
      batch,
      seq_len,
      hidden_dim,
      vocab_size,
      num_labels,
      block_v,
      gamma,
      alpha,
      apply_class_balancing,
  ):
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    key = jax.random.PRNGKey(200)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), 0, vocab_size
    )

    def run_keras(act, emb):
      logits = jnp.matmul(act, emb.T)
      one_hot = jax.nn.one_hot(targets, vocab_size, axis=-1)
      multi_hot = jnp.max(one_hot, axis=-2)
      loss_fn = keras.losses.BinaryFocalCrossentropy(
          from_logits=True,
          gamma=gamma,
          alpha=alpha,
          apply_class_balancing=apply_class_balancing,
      )
      return jnp.mean(loss_fn(multi_hot, logits))

    grad_keras_fn = jax.jit(jax.grad(run_keras, argnums=(0, 1)))
    loss_keras = run_keras(activations, embeddings)
    g_act_keras, g_emb_keras = grad_keras_fn(activations, embeddings)

    def run_cut(act, emb):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          gamma=gamma,
          alpha=alpha,
          apply_class_balancing=apply_class_balancing,
      )

    grad_cut_fn = jax.jit(jax.grad(run_cut, argnums=(0, 1)))
    loss_cut = run_cut(activations, embeddings)
    g_act_cut, g_emb_cut = grad_cut_fn(activations, embeddings)

    # Keras computes BCE from `sigmoid(logits)` clipped to `[1e-7, 1 - 1e-7]`,
    # which caps the loss of confidently wrong logits (|x| >~ 16); see
    # `_naive_focal_bce`. With these inputs that shifts the loss by ~2e-3
    # relative, so a 1e-4 tolerance is not attainable against Keras.
    np.testing.assert_allclose(loss_cut, loss_keras, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(g_act_cut, g_act_keras, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(g_emb_cut, g_emb_keras, atol=1e-2, rtol=1e-2)

  def test_check_vocab_replicated_in_d(self):
    with self.assertRaises(NotImplementedError):
      binary_focal_cross_entropy_ops._check_vocab_replicated_in_d(
          P('devices', 'devices')
      )

  def test_cut_focal_bce_use_pallas_vs_pure_jax_equivalence(self):
    """Verifies that pure JAX and Pallas branches yield identical forward and backward results."""
    if jax.devices()[0].platform != 'tpu':
      self.skipTest('Skipping TPU test.')

    batch, seq_len, hidden_dim, vocab_size, num_labels = 2, 128, 128, 1024, 4
    block_v = 256

    key = jax.random.PRNGKey(456)
    key_act, key_emb, key_tgt = jax.random.split(key, 3)

    activations = jax.random.normal(key_act, (batch, seq_len, hidden_dim))
    embeddings = jax.random.normal(key_emb, (vocab_size, hidden_dim))
    # Mix valid target indices with negative padding tokens (-1)
    targets = jax.random.randint(
        key_tgt, (batch, seq_len, num_labels), -1, vocab_size
    )

    def run_cut(act, emb, use_pallas):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          gamma=2.0,
          alpha=0.25,
          apply_class_balancing=True,
          use_pallas=use_pallas,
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

  @parameterized.named_parameters(
      ('l8_pallas_gamma2', 8, True, 2.0, True),
      ('l16_pallas_gamma2', 16, True, 2.0, True),
      ('l32_pallas_gamma2', 32, True, 2.0, True),
      ('l32_pure_jax_gamma2', 32, False, 2.0, True),
      ('l32_pallas_gamma05', 32, True, 0.5, False),
      ('l64_pallas_gamma2', 64, True, 2.0, True),
      ('l64_pure_jax_gamma2', 64, False, 2.0, True),
  )
  def test_optimize_large_l_forward_backward_and_metrics(
      self, num_labels, use_pallas, gamma, apply_class_balancing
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

    res_ref = binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
        activations,
        embeddings,
        targets,
        block_v=block_v,
        gamma=gamma,
        alpha=0.25,
        apply_class_balancing=apply_class_balancing,
        return_metrics=True,
        use_pallas=use_pallas,
        optimize_large_l=False,
    )
    res_opt = binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
        activations,
        embeddings,
        targets,
        block_v=block_v,
        gamma=gamma,
        alpha=0.25,
        apply_class_balancing=apply_class_balancing,
        return_metrics=True,
        use_pallas=use_pallas,
        optimize_large_l=True,
    )
    for val_opt, val_ref in zip(res_opt, res_ref):
      np.testing.assert_allclose(val_opt, val_ref, atol=1e-5, rtol=1e-5)

    def loss_fn(act, emb, opt):
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=block_v,
          gamma=gamma,
          alpha=0.25,
          apply_class_balancing=apply_class_balancing,
          use_pallas=use_pallas,
          optimize_large_l=opt,
      )

    g_act_ref, g_emb_ref = jax.jit(
        jax.grad(lambda a, e: loss_fn(a, e, False), argnums=(0, 1))
    )(activations, embeddings)
    g_act_opt, g_emb_opt = jax.jit(
        jax.grad(lambda a, e: loss_fn(a, e, True), argnums=(0, 1))
    )(activations, embeddings)
    np.testing.assert_allclose(g_act_opt, g_act_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_emb_opt, g_emb_ref, atol=1e-4, rtol=1e-4)

  def test_force_bwd_block_v(self):
    config_clamped = binary_focal_cross_entropy_ops.FocalBCEConfig(
        block_v=11008, block_n=256, force_bwd_block_v=False
    )
    config_forced = binary_focal_cross_entropy_ops.FocalBCEConfig(
        block_v=11008, block_n=256, force_bwd_block_v=True
    )
    _, bwd_v_clamped = binary_focal_cross_entropy_ops._effective_block_v(
        config_clamped, hidden=256, vocab=16384
    )
    _, bwd_v_forced = binary_focal_cross_entropy_ops._effective_block_v(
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
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
          act,
          emb,
          targets,
          block_v=1024,
          block_n=128,
          force_bwd_block_v=force_bwd,
      )

    with mock.patch.object(
        binary_focal_cross_entropy_ops.bce_ops,
        '_max_safe_block_v',
        return_value=512,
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
        g_act_forced, g_act_clamped, atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        g_emb_forced, g_emb_clamped, atol=1e-4, rtol=1e-4
    )

  @parameterized.named_parameters(
      ('pure_jax_tiled', False, False),
      ('pallas_tiled', True, False),
      ('pure_jax_explicit_mesh', False, True),
      ('pallas_explicit_mesh', True, True),
  )
  def test_cut_focal_bce_inside_shard_map_jit_grad(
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
              binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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
              binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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
          binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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
      return binary_focal_cross_entropy_ops.cut_binary_focal_cross_entropy(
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

  @parameterized.named_parameters(
      dict(testcase_name='unbalanced', expected=0.3947067),
      dict(
          testcase_name='balanced',
          apply_class_balancing=True,
          expected=0.2080711,
      ),
      dict(testcase_name='alpha_ignored', alpha=-5.0, expected=0.3947067),
      dict(
          testcase_name='ext_neg',
          logits=[-20.0, 0.0],
          targets=[0, 0, -1],
          expected=8.145691,
      ),
      dict(
          testcase_name='ext_pos',
          logits=[20.0, 0.0],
          targets=[-1],
          expected=8.057836,
      ),
      dict(
          testcase_name='neg_inf',
          logits=[-np.inf, 0.0],
          targets=[-1],
          expected=0.0866434,
      ),
      dict(
          testcase_name='pos_inf',
          logits=[np.inf, 0.0],
          targets=[0],
          expected=0.0866434,
      ),
      dict(
          testcase_name='gamma0_sat_eps',
          logits=[-np.inf, 0.0],
          targets=[-1],
          gamma=0.0,
          epsilon=1e-2,
          expected=0.3515988,
      ),
  )
  def test_sparse_focal_bce_from_logits_literal_oracle(
      self,
      expected: float,
      logits: Sequence[float] = (0.0, 2.0, -1.0, 1.0),
      targets: Sequence[int] = (-1, 2, 1, 1, 4),
      apply_class_balancing: bool = False,
      alpha: float = 0.25,
      gamma: float = 2.0,
      epsilon: float = 1e-7,
  ) -> None:
    loss = _sparse_focal(
        jnp.asarray(logits, jnp.float32),
        jnp.asarray(targets, jnp.int32),
        gamma=gamma,
        alpha=alpha,
        apply_class_balancing=apply_class_balancing,
        epsilon=epsilon,
    )
    self.assertEqual(loss.dtype, jnp.float32)
    np.testing.assert_allclose(loss, expected, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='1d', shape=(8,), targets=[-1, 2, 2, 8, 9]),
      dict(
          testcase_name='3d',
          shape=(2, 3, 8),
          targets=(np.arange(18) % 10 - 1).reshape(2, 3, 3),
      ),
      dict(testcase_name='l0', shape=(2, 4), targets=[[], []]),
      dict(
          testcase_name='int8',
          shape=(1, 300),
          targets=[[127, -1, 127]],
          targets_dtype=jnp.int8,
      ),
      dict(testcase_name='g0', gamma=0.0),
      dict(testcase_name='g05', gamma=0.5),
      dict(
          testcase_name='bal',
          gamma=np.int32(2),
          apply_class_balancing=True,
          alpha=np.float32(0.75),
      ),
      dict(
          testcase_name='a0_g0',
          gamma=0.0,
          apply_class_balancing=True,
          alpha=0.0,
      ),
      dict(testcase_name='a1', apply_class_balancing=True, alpha=1.0),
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
  def test_sparse_focal_bce_from_logits_matches_keras(
      self,
      shape: tuple[int, ...] = (2, 4),
      targets: object = ((0, 2), (1, -1)),
      dtype: jax.typing.DTypeLike = jnp.float32,
      targets_dtype: jax.typing.DTypeLike = jnp.int32,
      gamma: float | np.integer = 2.0,
      alpha: float | np.floating = 0.25,
      apply_class_balancing: bool = False,
      tol: tuple[float, float] = (1e-6, 1e-5),
  ) -> None:
    atol, rtol = tol
    logits = jax.random.normal(jax.random.PRNGKey(0), shape, dtype)
    targets_arr = jnp.asarray(targets, targets_dtype)
    kwargs = dict(
        gamma=gamma, alpha=alpha, apply_class_balancing=apply_class_balancing
    )
    loss_eager = _sparse_focal(logits, targets_arr, **kwargs)
    loss_jit = jax.jit(lambda x, y: _sparse_focal(x, y, **kwargs))(
        logits, targets_arr
    )
    hot = jax.nn.one_hot(targets_arr.astype(jnp.int32), shape[-1]) > 0
    multi_hot = jnp.any(hot, axis=-2).astype(jnp.float32)
    ref = keras.losses.binary_focal_crossentropy(
        multi_hot, logits.astype(jnp.float32), from_logits=True, **kwargs
    )
    self.assertEqual((loss_eager.dtype, loss_jit.dtype), (dtype, dtype))
    np.testing.assert_allclose(loss_eager, ref, atol=atol, rtol=rtol)
    np.testing.assert_allclose(loss_jit, ref, atol=atol, rtol=rtol)

  def test_sparse_focal_bce_from_logits_vmap(self) -> None:
    logits = jax.random.normal(jax.random.PRNGKey(1), (3, 8), jnp.float32)
    targets = jnp.asarray(
        [[0, 2, 2, -1], [-1, 8, 1, 7], [-1, -1, -1, -1]], jnp.int32
    )
    out = jax.vmap(
        lambda x, y: _sparse_focal(x, y, apply_class_balancing=True, alpha=0.75)
    )(logits, targets)
    ref = _sparse_focal(logits, targets, apply_class_balancing=True, alpha=0.75)
    self.assertEqual((out.shape, out.dtype), ((3,), jnp.float32))
    np.testing.assert_allclose(out, ref, atol=1e-6, rtol=1e-6)

  def test_sparse_focal_bce_from_logits_extreme_matches_keras(self) -> None:
    logits = jnp.asarray(
        [-30.0, -20.0, 0.0, 20.0, 30.0, -np.inf, np.inf], jnp.float32
    )
    loss = _sparse_focal(logits, jnp.asarray([0, 1, 3, 6], jnp.int32))
    ref = keras.losses.binary_focal_crossentropy(
        jnp.asarray([1, 1, 0, 1, 0, 0, 1], jnp.float32),
        logits,
        from_logits=True,
    )
    self.assertEqual(loss.dtype, jnp.float32)
    np.testing.assert_allclose(loss, ref, atol=1e-5, rtol=1e-5)

  def test_sparse_focal_bce_from_logits_custom_epsilon(self) -> None:
    self.addCleanup(keras.config.set_epsilon, keras.config.epsilon())
    keras.config.set_epsilon(1e-2)
    logits = jnp.asarray([-20.0, 20.0, 20.0, 0.0], jnp.float32)
    targets = jnp.asarray([0, 2], jnp.int32)
    loss_custom = _sparse_focal(logits, targets, epsilon=1e-2)
    loss_default = _sparse_focal(logits, targets)
    ref = keras.losses.binary_focal_crossentropy(
        jnp.asarray([1.0, 0.0, 1.0, 0.0], jnp.float32), logits, from_logits=True
    )
    np.testing.assert_allclose(loss_default, 8.058441, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(loss_custom, ref, atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
      ('bf16', jnp.bfloat16),
      ('f16', jnp.float16),
  )
  def test_sparse_focal_bce_from_logits_low_precision_clipping(
      self, dtype: jax.typing.DTypeLike
  ) -> None:
    large_logits = jnp.asarray([10.0, 0.0], dtype)
    neg_loss = _sparse_focal(large_logits, jnp.asarray([-1], jnp.int32))
    pos_loss = _sparse_focal(large_logits, jnp.asarray([0], jnp.int32))
    self.assertEqual((neg_loss.dtype, pos_loss.dtype), (dtype, dtype))
    np.testing.assert_allclose(
        neg_loss.astype(jnp.float32), 5.085982, rtol=1e-2
    )
    np.testing.assert_allclose(
        pos_loss.astype(jnp.float32), 0.0866434, rtol=1e-2
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='gamma2',
          logits_vals=[1.0, -2.0],
          target_vals=[0],
          gamma=2.0,
          expected_loss=1.223081e-2,
          expected_grad=[-2.629057e-2, 2.435470e-3],
      ),
      dict(
          testcase_name='gamma0',
          logits_vals=[5.0, -20.0],
          target_vals=[0],
          gamma=0.0,
          expected_loss=3.357675e-3,
          expected_grad=[-3.346425e-3, 0.0],
      ),
  )
  def test_sparse_focal_bce_from_logits_bf16_grad(
      self,
      logits_vals: Sequence[float],
      target_vals: Sequence[int],
      gamma: float,
      expected_loss: float,
      expected_grad: Sequence[float],
  ) -> None:
    logits = jnp.asarray(logits_vals, jnp.bfloat16)
    targets = jnp.asarray(target_vals, jnp.int32)
    loss = _sparse_focal(logits, targets, gamma=gamma)
    grad = jax.grad(lambda z: _sparse_focal(z, targets, gamma=gamma))(logits)
    self.assertEqual((loss.dtype, grad.dtype), (jnp.bfloat16, jnp.bfloat16))
    np.testing.assert_allclose(
        loss.astype(jnp.float32), expected_loss, atol=1e-6, rtol=2e-2
    )
    np.testing.assert_allclose(
        grad.astype(jnp.float32), expected_grad, atol=1e-6, rtol=2e-2
    )

  @parameterized.named_parameters(
      dict(testcase_name='unbalanced', apply_class_balancing=False, alpha=0.25),
      dict(testcase_name='balanced', apply_class_balancing=True, alpha=0.75),
  )
  def test_sparse_focal_bce_from_logits_jit_grad_matches_keras(
      self, apply_class_balancing: bool, alpha: float
  ) -> None:
    logits = jnp.asarray(
        [[0.5, -1.2, 2.0, -0.3], [-2.0, 0.0, 1.5, 0.8]], jnp.float32
    )
    targets = jnp.asarray([[-1, 2, 1, 1, 4], [0, 0, -1, 3, 5]], jnp.int32)
    multi_hot = jnp.any(
        jax.nn.one_hot(targets, logits.shape[-1]) > 0, axis=-2
    ).astype(jnp.float32)
    kwargs = dict(apply_class_balancing=apply_class_balancing, alpha=alpha)
    grad_got = jax.jit(
        jax.grad(lambda z: jnp.sum(_sparse_focal(z, targets, **kwargs)))
    )(logits)
    loss_ref = keras.losses.binary_focal_crossentropy
    grad_ref = jax.jit(
        jax.grad(
            lambda z: jnp.sum(
                loss_ref(multi_hot, z, from_logits=True, **kwargs)
            )
        )
    )(logits)
    self.assertEqual(grad_got.dtype, jnp.float32)
    np.testing.assert_allclose(grad_got, grad_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='gamma0_pos',
          target_vals=[0],
          gamma=0.0,
          expected_grad=[0.0, 0.25],
      ),
      dict(
          testcase_name='gamma0_pad',
          target_vals=[-1],
          gamma=0.0,
          expected_grad=[0.0, 0.25],
      ),
      dict(
          testcase_name='gamma05_pos',
          target_vals=[0],
          expected_grad=[0.0, 0.2380428],
      ),
      dict(
          testcase_name='gamma05_pad',
          target_vals=[-1],
          expected_grad=[0.0, 0.2380428],
      ),
      dict(
          testcase_name='gamma05_neg',
          logits_vals=[-105.0, 0.0],
          target_vals=[1],
          expected_grad=[0.0, -0.2380428],
      ),
      dict(
          testcase_name='gamma0_neg',
          logits_vals=[-105.0, 0.0],
          target_vals=[1],
          gamma=0.0,
          expected_grad=[0.0, -0.25],
      ),
  )
  def test_sparse_focal_bce_from_logits_saturated_grad_finite(
      self,
      target_vals: Sequence[int],
      expected_grad: Sequence[float],
      logits_vals: Sequence[float] = (20.0, 0.0),
      gamma: float = 0.5,
  ) -> None:
    logits = jnp.asarray(logits_vals, jnp.float32)
    targets = jnp.asarray(target_vals, jnp.int32)
    grad = jax.jit(jax.grad(lambda x: _sparse_focal(x, targets, gamma=gamma)))(
        logits
    )
    self.assertEqual(grad.dtype, jnp.float32)
    np.testing.assert_allclose(grad, expected_grad, atol=1e-6, rtol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='eps_zero', key='epsilon', value=0.0),
      dict(testcase_name='eps_neg', key='epsilon', value=-0.1),
      dict(testcase_name='eps_half', key='epsilon', value=0.5),
      dict(testcase_name='eps_nan', key='epsilon', value=np.nan),
      dict(testcase_name='eps_inf', key='epsilon', value=np.inf),
      dict(testcase_name='eps_neg_inf', key='epsilon', value=-np.inf),
      dict(testcase_name='eps_bool', key='epsilon', value=True),
      dict(testcase_name='eps_np_bool', key='epsilon', value=np.bool_(True)),
      dict(testcase_name='eps_str', key='epsilon', value='1e-7'),
      dict(testcase_name='gamma_neg', key='gamma', value=-0.1),
      dict(testcase_name='gamma_nan', key='gamma', value=np.nan),
      dict(testcase_name='gamma_inf', key='gamma', value=np.inf),
      dict(testcase_name='gamma_neg_inf', key='gamma', value=-np.inf),
      dict(testcase_name='gamma_bool', key='gamma', value=False),
      dict(
          testcase_name='alpha_neg',
          key='alpha',
          value=-0.1,
          apply_class_balancing=True,
      ),
      dict(
          testcase_name='alpha_gt1',
          key='alpha',
          value=1.1,
          apply_class_balancing=True,
      ),
      dict(
          testcase_name='alpha_nan',
          key='alpha',
          value=np.nan,
          apply_class_balancing=True,
      ),
      dict(
          testcase_name='alpha_inf',
          key='alpha',
          value=np.inf,
          apply_class_balancing=True,
      ),
      dict(
          testcase_name='alpha_neg_inf',
          key='alpha',
          value=-np.inf,
          apply_class_balancing=True,
      ),
      dict(
          testcase_name='alpha_bool',
          key='alpha',
          value=True,
          apply_class_balancing=True,
      ),
  )
  def test_sparse_focal_bce_from_logits_hyperparam_raises(
      self, key: str, value: object, apply_class_balancing: bool = False
  ) -> None:
    with self.assertRaisesRegex(ValueError, f'`{key}`'):
      _sparse_focal(
          jnp.zeros((2, 4), jnp.float32),
          jnp.zeros((2, 2), jnp.int32),
          apply_class_balancing=apply_class_balancing,
          **{key: value},
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='int_logits',
          logits_dtype=jnp.int32,
          msg='floating-point',
      ),
      dict(
          testcase_name='rank',
          logits_shape=(2, 3, 4),
          targets_shape=(2, 3),
          msg='rank 3',
      ),
      dict(testcase_name='empty_vocab', logits_shape=(2, 0), msg='`vocab`'),
  )
  def test_sparse_focal_bce_from_logits_input_raises(
      self,
      msg: str,
      logits_shape: tuple[int, ...] = (2, 4),
      logits_dtype: jax.typing.DTypeLike = jnp.float32,
      targets_shape: tuple[int, ...] = (2, 2),
  ) -> None:
    with self.assertRaisesRegex(ValueError, msg):
      _sparse_focal(
          jnp.zeros(logits_shape, logits_dtype),
          jnp.zeros(targets_shape, jnp.int32),
      )


if __name__ == '__main__':
  absltest.main()
