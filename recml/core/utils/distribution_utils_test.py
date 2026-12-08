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
"""Tests mesh and batch-axis resolution in distribution_utils."""

import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import topologies
import jax.numpy as jnp
import keras
import numpy as np
from recml.core.utils import distribution_utils

# Virtual CPU devices for the test meshes. Must be even for the 2D meshes.
_NUM_DEVICES = 8
# Must run before JAX starts.
jax.config.update('jax_num_cpu_devices', _NUM_DEVICES)
_DEVICES = [f'cpu:{i}' for i in range(_NUM_DEVICES)]


class _StubDistribution:
  """Minimal stand-in for a Keras distribution.

  Real hybrid-FSDP distributions live outside this package, so the methods and
  attributes `distribution_utils` reads are stubbed here instead.
  """

  def __init__(self, device_mesh, batch_dim_name, variable_axes=None):
    self.device_mesh = device_mesh
    self.batch_dim_name = batch_dim_name
    self._variable_axes = variable_axes

  def get_variable_layout(self, variable):
    axes = self._variable_axes or (None,) * len(variable.shape)
    return keras.distribution.TensorLayout(axes, self.device_mesh)


def _abstract_mesh(
    axis_names: tuple[str, ...], axis_sizes: tuple[int, ...]
) -> jax.sharding.AbstractMesh:
  return jax.sharding.AbstractMesh(
      axis_sizes=axis_sizes,
      axis_names=axis_names,
      axis_types=tuple(jax.sharding.AxisType.Auto for _ in axis_names),
  )


def _all_reduced_elements(hlo_text: str, shape: str) -> int:
  """Counts all-reduced arrays of `shape` (e.g. 'f32[24,8]') in HLO text."""
  count = 0
  for line in hlo_text.splitlines():
    match = re.search(r'=\s*(.*?)\s+all-reduce(?:-start)?\(', line)
    if match:
      count += match.group(1).count(shape)
  return count


class DistributionUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # The active distribution is process-global state; make sure no test
    # leaks into another.
    keras.distribution.set_distribution(None)
    self.addCleanup(keras.distribution.set_distribution, None)

  @parameterized.named_parameters(
      ('none', None, None),
      ('bare_name', 'data', 'data'),
      ('empty_tuple', (), None),
      ('single_element_tuple', ('data',), 'data'),
      ('single_element_list', ['data'], 'data'),
      ('multi_element_tuple', ('replica', 'fsdp'), ('replica', 'fsdp')),
      ('multi_element_list', ['replica', 'fsdp'], ('replica', 'fsdp')),
  )
  def test_normalize_axis(self, axis, expected):
    self.assertEqual(distribution_utils.normalize_axis(axis), expected)

  @parameterized.named_parameters(
      ('single_axis', ('data',), (8,), 'data'),
      ('batch_and_model', ('batch', 'model'), (2, 4), 'batch'),
      ('hybrid_fsdp', ('replica', 'fsdp'), (2, 4), ('replica', 'fsdp')),
      # Regression: a mesh whose only axis is the model axis must still
      # resolve to something rather than an empty tuple.
      ('model_axis_only', ('model',), (8,), 'model'),
  )
  def test_resolve_batch_axis_from_mesh(self, axis_names, axis_sizes, expected):
    mesh = _abstract_mesh(axis_names, axis_sizes)
    self.assertEqual(distribution_utils.resolve_batch_axis(mesh), expected)

  def test_resolve_batch_axis_without_mesh_or_distribution(self):
    self.assertIsNone(distribution_utils.resolve_batch_axis(None))

  def test_resolve_batch_axis_prefers_distribution_over_mesh(self):
    device_mesh = keras.distribution.DeviceMesh(
        (2, _NUM_DEVICES // 2), ('replica', 'fsdp'), _DEVICES
    )
    keras.distribution.set_distribution(
        _StubDistribution(device_mesh, ('replica', 'fsdp'))
    )
    # The mesh alone would resolve to 'batch'; the distribution wins.
    mesh = _abstract_mesh(('batch', 'model'), (2, 4))
    self.assertEqual(
        distribution_utils.resolve_batch_axis(mesh), ('replica', 'fsdp')
    )

  def test_resolve_batch_axis_from_data_parallel_distribution(self):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(device_mesh=device_mesh)
    )
    self.assertEqual(distribution_utils.resolve_batch_axis(None), 'batch')

  def test_get_batch_dim_name_without_distribution(self):
    self.assertIsNone(distribution_utils.get_batch_dim_name())

  def test_get_abstract_mesh_without_distribution_or_mesh(self):
    self.assertIsNone(distribution_utils.get_abstract_mesh())

  def test_get_abstract_mesh_from_global_jax_mesh(self):
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=('data',))
    with jax.set_mesh(mesh):
      abstract_mesh = distribution_utils.get_abstract_mesh()
    self.assertIsNotNone(abstract_mesh)
    self.assertEqual(abstract_mesh.axis_names, ('data',))

  def test_get_abstract_mesh_from_distribution(self):
    device_mesh = keras.distribution.DeviceMesh(
        (2, _NUM_DEVICES // 2), ('replica', 'fsdp'), _DEVICES
    )
    keras.distribution.set_distribution(_StubDistribution(device_mesh, None))

    mesh = distribution_utils.get_abstract_mesh()

    self.assertIsNotNone(mesh)
    self.assertEqual(mesh.axis_names, ('replica', 'fsdp'))
    self.assertEqual(mesh.axis_sizes, (2, _NUM_DEVICES // 2))
    # Regression: `axis_types` must have one entry per axis. Passing a bare
    # `AxisType` raises `ValueError` on a mesh with more than one axis.
    self.assertEqual(
        mesh.axis_types,
        (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )


class FusedTableGradTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    keras.distribution.set_distribution(None)
    self.addCleanup(keras.distribution.set_distribution, None)

  def test_fuse_table_grads_disabled_without_distribution(self):
    self.assertFalse(distribution_utils.fuse_table_grads_enabled())

  def test_fused_table_grad_data_parallel_opts_in(self):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    self.assertTrue(distribution_utils.fuse_table_grads_enabled())

  def test_fused_table_grad_call_under_data_parallel(self):
    """Several reads of one replicated table, as in GUM."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    vocab, dim, batch, tokens = 16, 8, _NUM_DEVICES, 3
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    ids = [
        rng.integers(0, vocab, size=(batch, tokens), dtype=np.int32)
        for _ in range(3)
    ]
    h = rng.normal(size=(batch, dim)).astype(np.float32)
    out_weights = rng.normal(size=(batch, 3 * dim + vocab)).astype(np.float32)

    def lookup(full_table, ids):
      return jnp.take(full_table, ids, axis=0).sum(axis=1)

    def tied_logits(full_table, h):
      return h @ full_table.T

    def loss_fn(table_value, h, fuse_grads):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        outs = []
        for token_ids in ids:
          if fuse_grads:
            outs.append(
                distribution_utils.fused_table_grad_call(
                    lookup, table, token_ids
                )
            )
          else:
            outs.append(lookup(keras.ops.convert_to_tensor(table), token_ids))
        if fuse_grads:
          outs.append(
              distribution_utils.fused_table_grad_call(tied_logits, table, h)
          )
        else:
          outs.append(tied_logits(keras.ops.convert_to_tensor(table), h))
      return jnp.sum(jnp.concatenate(outs, axis=-1) * out_weights)

    grad_fn = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(0, 1)), static_argnums=2
    )
    expected_loss, expected_grads = grad_fn(table.value, h, False)
    loss, grads = grad_fn(table.value, h, True)

    np.testing.assert_allclose(loss, expected_loss, rtol=1e-5)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
      np.testing.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)

  def test_fused_table_grad_call_reduces_replicated_table_once(self):
    """All reads of a replicated table share one gradient all-reduce."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    vocab, dim, batch, tokens = 24, 8, _NUM_DEVICES, 3
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    ids = [
        rng.integers(0, vocab, size=(batch, tokens), dtype=np.int32)
        for _ in range(3)
    ]
    h = rng.normal(size=(batch, dim)).astype(np.float32)

    def lookup(full_table, ids):
      return jnp.take(full_table, ids, axis=0).sum(axis=1)

    def tied_logits(full_table, h):
      return h @ full_table.T

    def loss_fn(table_value, h):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        outs = [
            distribution_utils.fused_table_grad_call(lookup, table, token_ids)
            for token_ids in ids
        ]
        outs.append(
            distribution_utils.fused_table_grad_call(tied_logits, table, h)
        )
      return sum(jnp.sum(out) for out in outs)

    hlo = (
        jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
        .lower(table.value, h)
        .compile()
        .as_text()
    )

    # 4 calls read the table, but its gradient is all-reduced once.
    self.assertEqual(_all_reduced_elements(hlo, f'f32[{vocab},{dim}]'), 1)

  def test_fused_table_grad_call_in_separate_traces(self):
    """Each trace makes its own table copies."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    vocab, dim, batch = 16, 8, _NUM_DEVICES
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    h = rng.normal(size=(batch, dim)).astype(np.float32)

    def tied_logits(full_table, h):
      return h @ full_table.T

    def loss_fn(table_value, h):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        logits = distribution_utils.fused_table_grad_call(tied_logits, table, h)
      return jnp.sum(jnp.square(logits))

    # Reusing the first trace's copies would raise an escaped-tracer error.
    loss = jax.jit(loss_fn)(table.value, h)
    table_grad, _ = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(table.value, h)

    logits = h @ np.asarray(table.value).T
    np.testing.assert_allclose(loss, np.sum(np.square(logits)), rtol=1e-5)
    np.testing.assert_allclose(
        table_grad, 2 * logits.T @ h, rtol=1e-4, atol=1e-4
    )

  @parameterized.named_parameters(('off', False), ('on', True))
  def test_fuse_table_grads_reads_distribution(self, value):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    distribution = keras.distribution.DataParallel(device_mesh=device_mesh)
    distribution.fuse_table_grads = value
    keras.distribution.set_distribution(distribution)
    self.assertEqual(distribution_utils.fuse_table_grads_enabled(), value)

  def test_fused_table_grad_call_raises_without_distribution(self):
    table = keras.Variable(np.ones((4, 2), dtype=np.float32), name='table')
    inputs = jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'active Keras distribution'):
      distribution_utils.fused_table_grad_call(
          lambda full_table, local_inputs: local_inputs @ full_table.T,
          table,
          inputs,
      )

  def test_fused_table_grad_call_raises_without_batch_axis(self):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(_StubDistribution(device_mesh, ()))
    table = keras.Variable(np.ones((4, 2), dtype=np.float32), name='table')
    inputs = jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'Could not determine batch axis'):
      distribution_utils.fused_table_grad_call(
          lambda full_table, local_inputs: local_inputs @ full_table.T,
          table,
          inputs,
      )

  def test_fused_table_grad_call_eager_and_mixed_precision(self):
    """Covers eager calls and bf16 autocast with fp32 table gradients."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    vocab, dim = 8, 4
    rng = np.random.default_rng(1)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    batch_sharding = jax.sharding.NamedSharding(
        device_mesh.backend_mesh, jax.P('batch')
    )
    inputs = jax.device_put(
        rng.normal(size=(_NUM_DEVICES, dim)).astype(np.float32),
        batch_sharding,
    )

    eager_logits = distribution_utils.fused_table_grad_call(
        lambda full_table, local_inputs: local_inputs @ full_table.T,
        table,
        inputs,
    )
    np.testing.assert_allclose(
        eager_logits,
        np.asarray(inputs) @ np.asarray(table.value).T,
        rtol=1e-5,
    )

    seen_dtypes = []

    class _MixedPrecisionLayer(keras.Layer):

      def call(self, batch_inputs):
        def proj(full_table, local_inputs):
          seen_dtypes.append(full_table.dtype)
          return local_inputs.astype(full_table.dtype) @ full_table.T

        return distribution_utils.fused_table_grad_call(
            proj, table, batch_inputs
        )

    layer = _MixedPrecisionLayer(dtype='mixed_bfloat16')

    def loss_fn(table_value, batch_inputs):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        logits = layer(batch_inputs)
      return jnp.sum(logits.astype(jnp.float32))

    table_grad = jax.jit(jax.grad(loss_fn))(table.value, inputs)
    self.assertEqual(seen_dtypes, [jnp.bfloat16])
    self.assertEqual(table_grad.dtype, jnp.float32)

  def test_is_sharded_without_distribution(self):
    table = keras.Variable(np.ones((4, 2), dtype=np.float32), name='table')
    self.assertFalse(distribution_utils.is_sharded(table))

  def _assert_matches_global_view(self, table_axes):
    """Compares a lookup plus a tied projection with plain global-view code."""
    vocab, dim, batch, tokens = 16, 8, _NUM_DEVICES, 3
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    self.assertEqual(distribution_utils.is_sharded(table), any(table_axes))
    ids = rng.integers(0, vocab, size=(batch, tokens), dtype=np.int32)
    h = rng.normal(size=(batch, dim)).astype(np.float32)
    out_weights = rng.normal(size=(batch, dim + vocab)).astype(np.float32)

    def fn(full_table, ids, h):
      pooled = jnp.take(full_table, ids, axis=0).sum(axis=1)
      logits = h @ full_table.T
      return jnp.concatenate([pooled, logits], axis=-1)

    def loss_fn(table_value, h, fuse_grads):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        if fuse_grads:
          out = distribution_utils.fused_table_grad_call(fn, table, ids, h)
        else:
          out = fn(keras.ops.convert_to_tensor(table), ids, h)
      return jnp.sum(out * out_weights)

    grad_fn = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(0, 1)), static_argnums=2
    )
    expected_loss, expected_grads = grad_fn(table.value, h, False)
    loss, grads = grad_fn(table.value, h, True)

    np.testing.assert_allclose(loss, expected_loss, rtol=1e-5)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
      np.testing.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ('vocab_over_batch_axis', ('batch', None)),
      ('vocab_over_model_axis', ('model', None)),
      ('embedding_over_model_axis', (None, 'model')),
  )
  def test_fused_table_grad_call_with_sharded_table(self, table_axes):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES // 2, 2), ('batch', 'model'), _DEVICES
    )
    layout_map = keras.distribution.LayoutMap(device_mesh)
    layout_map['table'] = table_axes
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, batch_dim_name='batch'
        )
    )
    self._assert_matches_global_view(table_axes)

  @parameterized.named_parameters(
      ('vocab_sharded', ('fsdp', None)),
      ('replicated', (None, None)),
  )
  def test_fused_table_grad_call_on_hybrid_fsdp_mesh(self, table_axes):
    """The batch is sharded over both mesh axes, as in hybrid FSDP."""
    device_mesh = keras.distribution.DeviceMesh(
        (2, _NUM_DEVICES // 2), ('replica', 'fsdp'), _DEVICES
    )
    keras.distribution.set_distribution(
        _StubDistribution(
            device_mesh, ('replica', 'fsdp'), variable_axes=table_axes
        )
    )
    self._assert_matches_global_view(table_axes)

  def test_fused_table_grad_call_eager_with_sharded_table(self):
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES // 2, 2), ('batch', 'model'), _DEVICES
    )
    layout_map = keras.distribution.LayoutMap(device_mesh)
    layout_map['table'] = ('batch', None)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, batch_dim_name='batch'
        )
    )
    vocab, dim = 16, 8
    rng = np.random.default_rng(1)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    inputs = jax.device_put(
        rng.normal(size=(_NUM_DEVICES, dim)).astype(np.float32),
        jax.sharding.NamedSharding(device_mesh.backend_mesh, jax.P('batch')),
    )

    logits = distribution_utils.fused_table_grad_call(
        lambda full_table, local_inputs: local_inputs @ full_table.T,
        table,
        inputs,
    )

    np.testing.assert_allclose(
        logits,
        np.asarray(inputs) @ np.asarray(table.value).T,
        rtol=1e-5,
        atol=1e-5,
    )

  def test_fused_table_grad_call_moves_sharded_table_in_variable_dtype(self):
    """Under bf16 autocast, the table is gathered and reduced in fp32."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES // 2, 2), ('batch', 'model'), _DEVICES
    )
    layout_map = keras.distribution.LayoutMap(device_mesh)
    layout_map['table'] = ('batch', None)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, batch_dim_name='batch'
        )
    )
    vocab, dim = 16, 8
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    h = rng.normal(size=(_NUM_DEVICES, dim)).astype(np.float32)
    seen_dtypes = set()

    class _MixedPrecisionLayer(keras.Layer):

      def call(self, batch_inputs):
        def proj(full_table, local_inputs):
          seen_dtypes.add(str(full_table.dtype))
          return local_inputs.astype(full_table.dtype) @ full_table.T

        return distribution_utils.fused_table_grad_call(
            proj, table, batch_inputs
        )

    layer = _MixedPrecisionLayer(dtype='mixed_bfloat16')

    def loss_fn(table_value, batch_inputs):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        logits = layer(batch_inputs)
      return jnp.sum(logits.astype(jnp.float32))

    # Differentiate both inputs so CPU Shardy lowers without GlobalToLocalShape.
    grad_fn = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
    table_grad, _ = grad_fn(table.value, h)

    self.assertEqual(seen_dtypes, {'bfloat16'})
    self.assertEqual(table_grad.dtype, jnp.float32)
    hlo_lines = grad_fn.lower(table.value, h).as_text().splitlines()
    collective_signatures = []
    for start, line in enumerate(hlo_lines):
      if 'stablehlo.all_gather' in line or 'stablehlo.reduce_scatter' in line:
        # The operand and result types end the op, on this or a later line.
        collective_signatures.append(
            next(
                candidate
                for candidate in hlo_lines[start:]
                if ') -> tensor<' in candidate
            )
        )
    self.assertNotEmpty(collective_signatures)
    for signature in collective_signatures:
      self.assertIn('xf32>', signature)
      self.assertNotIn('bf16', signature)

  def test_bf16_table_allreduce_flag(self):
    keras.distribution.set_distribution(None)
    self.assertFalse(distribution_utils.bf16_table_allreduce_enabled())

    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(device_mesh=device_mesh)
    )
    self.assertFalse(distribution_utils.bf16_table_allreduce_enabled())

    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(device_mesh=device_mesh)
    )
    self.assertFalse(distribution_utils.bf16_table_allreduce_enabled())

    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(
            device_mesh=device_mesh, bf16_table_allreduce=True
        )
    )
    self.assertTrue(distribution_utils.bf16_table_allreduce_enabled())

  def test_fused_table_grad_call_bf16_allreduce_hlo(self):
    """bf16_table_allreduce emits one bf16 all-reduce and returns fp32 grad."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    keras.distribution.set_distribution(
        distribution_utils.FusedTableGradDataParallel(
            device_mesh=device_mesh, bf16_table_allreduce=True
        )
    )
    vocab, dim, batch, tokens = 24, 8, _NUM_DEVICES, 3
    rng = np.random.default_rng(0)
    table = keras.Variable(
        rng.normal(size=(vocab, dim)).astype(np.float32), name='table'
    )
    ids = [
        rng.integers(0, vocab, size=(batch, tokens), dtype=np.int32)
        for _ in range(3)
    ]
    h = rng.normal(size=(batch, dim)).astype(np.float32)

    def lookup(full_table, ids):
      return jnp.take(full_table, ids, axis=0).sum(axis=1)

    def tied_logits(full_table, h):
      return h @ full_table.T

    def loss_fn(table_value, h):
      with keras.StatelessScope(state_mapping=[(table, table_value)]):
        outs = [
            distribution_utils.fused_table_grad_call(lookup, table, token_ids)
            for token_ids in ids
        ]
        outs.append(
            distribution_utils.fused_table_grad_call(tied_logits, table, h)
        )
      return sum(jnp.sum(out) for out in outs)

    grad_fn = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
    table_grad, _ = grad_fn(table.value, h)
    self.assertEqual(table_grad.dtype, jnp.float32)

    # XLA:CPU upcasts bf16 all-reduces, so compile for TPU without a TPU.
    # Verify both 1D ("batch",) and 2D ("replica", "fsdp") TPU batch meshes.
    tpu_devices = topologies.get_topology_desc('v5e:2x4', platform='tpu').devices
    for mesh_shape, axis_names in (
        ((_NUM_DEVICES,), ('batch',)),
        ((2, 4), ('replica', 'fsdp')),
    ):
      tpu_mesh = jax.sharding.Mesh(
          np.asarray(tpu_devices).reshape(mesh_shape), axis_names
      )
      tpu_device_mesh = keras.distribution.DeviceMesh(
          mesh_shape, axis_names, list(tpu_mesh.devices.flat)
      )
      if len(mesh_shape) == 1:
        dist = distribution_utils.FusedTableGradDataParallel(
            device_mesh=tpu_device_mesh,
            bf16_table_allreduce=True,
        )
      else:
        dist = keras.distribution.ModelParallel(
            layout_map=keras.distribution.LayoutMap(tpu_device_mesh)
        )
        dist.fuse_table_grads = True
        dist.bf16_table_allreduce = True
      keras.distribution.set_distribution(dist)
      replicated = jax.sharding.NamedSharding(tpu_mesh, jax.P())
      hlo = (
          grad_fn.lower(
              jax.ShapeDtypeStruct(
                  (vocab, dim), jnp.float32, sharding=replicated
              ),
              jax.ShapeDtypeStruct(
                  (batch, dim), jnp.float32, sharding=replicated
              ),
          )
          .compile()
          .as_text()
      )
      # XLA:TPU lowers a single multi-axis all-reduce as one bf16 collective per
      # mesh axis (1 on 1D, 2 on 2D: 'fsdp' then 'replica'), with zero f32
      # table all-reduces and fp32 local scatter accumulation.
      self.assertEqual(
          _all_reduced_elements(hlo, f'bf16[{vocab},{dim}]'),
          len(mesh_shape),
      )
      self.assertEqual(_all_reduced_elements(hlo, f'f32[{vocab},{dim}]'), 0)
      # Local accumulation across reads stays in fp32.
      self.assertNotRegex(hlo, rf'bf16\[{vocab},{dim}\]\S*\s+scatter\(')

  def test_fused_table_grad_call_bf16_allreduce_8192_repeat_parity(self):
    """Local 8192-repeat accumulation stays in fp32 before bf16 all-reduce."""
    device_mesh = keras.distribution.DeviceMesh(
        (_NUM_DEVICES,), ('batch',), _DEVICES
    )
    vocab, dim = 64, 8
    repeats_per_dev = 8192
    batch = _NUM_DEVICES * repeats_per_dev
    rng = np.random.default_rng(42)
    table_init = rng.normal(size=(vocab, dim)).astype(np.float32) * 0.05
    idx_np = rng.integers(0, vocab, size=(batch,), dtype=np.int32)
    idx_np[::2] = 0
    coeff_np = np.full((batch, dim), 1e-4, dtype=np.float32)

    def run_with_bf16(bf16_allreduce: bool) -> jax.Array:
      keras.distribution.set_distribution(
          distribution_utils.FusedTableGradDataParallel(
              device_mesh=device_mesh,
              bf16_table_allreduce=bf16_allreduce,
          )
      )
      table = keras.Variable(table_init, name='table')
      batch_sharding = jax.sharding.NamedSharding(
          device_mesh.backend_mesh, jax.P('batch')
      )
      idx = jax.device_put(idx_np, batch_sharding)
      coeff = jax.device_put(coeff_np, batch_sharding)

      def loss_fn(table_value, i_in, c_in):
        with keras.StatelessScope(state_mapping=[(table, table_value)]):
          y1 = distribution_utils.fused_table_grad_call(
              lambda t, i, c: jnp.sum(t[i] * c, axis=-1), table, i_in, c_in
          )
          y2 = distribution_utils.fused_table_grad_call(
              lambda t, i, c: jnp.sum(t[i] * c, axis=-1), table, i_in, c_in
          )
        return jnp.sum(y1) + jnp.sum(y2)

      return jax.jit(jax.grad(loss_fn))(table.value, idx, coeff)

    g_f32 = run_with_bf16(False)
    g_bf16 = run_with_bf16(True)

    self.assertEqual(g_bf16.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_bf16))))
    hot_rel_err = float(
        np.max(
            np.abs(np.asarray(g_bf16)[0] - np.asarray(g_f32)[0])
            / np.maximum(np.abs(np.asarray(g_f32)[0]), 1e-6)
        )
    )
    self.assertLess(hot_rel_err, 0.02)
    np.testing.assert_allclose(g_bf16, g_f32, rtol=2e-2, atol=1e-4)

    # Exact bit-for-bit replica agreement across all devices.
    shards = [np.asarray(s.data) for s in g_bf16.addressable_shards]
    for dev_i in range(1, len(shards)):
      np.testing.assert_array_equal(shards[0], shards[dev_i])

if __name__ == '__main__':
  absltest.main()
