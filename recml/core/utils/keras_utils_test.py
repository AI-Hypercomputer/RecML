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
"""Tests or utilities."""

from collections.abc import Sequence
import getpass
import json
import os
import shutil
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import keras
import keras_hub
import numpy as np
import orbax.checkpoint as ocp
from recml.core.utils import keras_utils
import tensorflow as tf


def _create_dummy_inputs() -> dict[str, jax.Array]:
  k1, k2, k3, k4 = jax.random.split(jax.random.key(42), 4)
  return {
      "token_ids": jax.random.randint(k1, (64, 128), minval=0, maxval=2048),
      "segment_ids": jax.random.randint(k2, (64, 128), minval=0, maxval=8),
      "padding_mask": jax.random.uniform(k3, (64, 128)),
      "mask_positions": jax.random.randint(k4, (64, 20), minval=0, maxval=32),
  }


def _create_model(input_shapes: Sequence[int]) -> keras.Model:
  model = keras_hub.models.BertMaskedLM(
      backbone=keras_hub.models.BertBackbone(
          vocabulary_size=2048,
          num_layers=4,
          num_heads=8,
          hidden_dim=32,
          intermediate_dim=64,
          max_sequence_length=128,
          num_segments=8,
          dropout=0.1,
      )
  )
  optimizer = keras.optimizers.Adam(
      learning_rate=keras.optimizers.schedules.PolynomialDecay(
          initial_learning_rate=0.1,
          decay_steps=100,
          end_learning_rate=0.01,
          power=1.0,
      )
  )
  loss = keras.losses.SparseCategoricalCrossentropy()
  metrics = [keras.metrics.SparseCategoricalAccuracy()]
  model.compile(optimizer, loss, weighted_metrics=metrics)
  model.build(input_shapes)
  optimizer.build(model.trainable_variables)
  return model


@keras.saving.register_keras_serializable(package="Recml")
class MyNonTrainableLayer(keras.layers.Layer):

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.non_trainable_weight = self.add_weight(
        shape=(10,), initializer="ones", trainable=False, name="weight"
    )

  def call(self, x):
    return x


@keras.saving.register_keras_serializable(package="Recml")
class MyTestModel(keras.Model):

  def __init__(self, layer_name, **kwargs):
    super().__init__(**kwargs)
    self.layer_name = layer_name
    self.my_layer = MyNonTrainableLayer(name=layer_name)
    self.dense = keras.layers.Dense(5, name="my_trainable_dense")
    self.direct_non_trainable = self.add_weight(
        shape=(5,),
        initializer="ones",
        trainable=False,
        name="direct_non_trainable",
    )

  def call(self, x):
    x = self.my_layer(x)
    x = self.dense(x)
    return x

  def get_config(self):
    config = super().get_config()
    config.update({"layer_name": self.layer_name})
    return config


class KerasUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Workaround to make `create_tempdir` work with pytest.
    if not flags.FLAGS.is_parsed():
      flags.FLAGS.mark_as_parsed()

  @parameterized.named_parameters(
      {
          "testcase_name": "single_core",
          "data_parallel": False,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "restore_without_checkpointer_single_core",
          "data_parallel": False,
          "restore_with_checkpointer": False,
      },
      {
          "testcase_name": "restore_without_checkpointer_data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": False,
      },
  )
  def test_keras_orbax_checkpointer_v2(
      self, data_parallel: bool, restore_with_checkpointer: bool
  ):
    if data_parallel:
      keras.distribution.set_distribution(keras.distribution.DataParallel())
    else:
      keras.distribution.set_distribution(None)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir, max_to_keep=5
    )
    dummy_inputs = _create_dummy_inputs()

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, 0)
    checkpoint_manager.wait_until_finished()
    # Only models with SparseCore tables save their SparseCore topology.
    self.assertFalse(
        os.path.exists(
            os.path.join(
                checkpoint_dir, "0", keras_utils.SPARSECORE_TOPOLOGY_KEY
            )
        )
    )

    preds = bert_pretrainer(dummy_inputs)

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    if restore_with_checkpointer:
      checkpoint_manager.restore_model_variables(bert_pretrainer, 0)
    else:
      with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
        keras_utils.restore_keras_checkpoint(
            checkpoint_dir, model=bert_pretrainer, restore_optimizer_vars=True
        )

    checkpoint_manager.close()

    restored_state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    preds_after_restoration = bert_pretrainer(dummy_inputs)

    keras.tree.assert_same_structure(state, restored_state)
    for expected, observed in zip(
        jax.tree.flatten(state)[0], jax.tree.flatten(restored_state)[0]
    ):
      # Ensures the objects are different but the values are the same.
      self.assertNotEqual(id(expected), id(observed))
      self.assertEqual(expected.shape, observed.shape)
      self.assertEqual(expected.dtype, observed.dtype)
      self.assertEqual(expected.sharding, observed.sharding)
      np.testing.assert_allclose(observed, expected)

    # Ensures predictions are identical.
    np.testing.assert_allclose(preds, preds_after_restoration)

  @parameterized.named_parameters(
      {
          "testcase_name": "single_core",
          "data_parallel": False,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "restore_without_checkpointer_single_core",
          "data_parallel": False,
          "restore_with_checkpointer": False,
      },
      {
          "testcase_name": "restore_without_checkpointer_data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": False,
      },
  )
  def test_keras_orbax_checkpointer_v3(
      self, data_parallel: bool, restore_with_checkpointer: bool
  ):
    if data_parallel:
      keras.distribution.set_distribution(keras.distribution.DataParallel())
    else:
      keras.distribution.set_distribution(None)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir, max_to_keep=5
    )
    dummy_inputs = _create_dummy_inputs()

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, 0)
    checkpoint_manager.wait_until_finished()
    # Only models with SparseCore tables save their SparseCore topology.
    self.assertFalse(
        os.path.exists(
            os.path.join(
                checkpoint_dir, "0", keras_utils.SPARSECORE_TOPOLOGY_KEY
            )
        )
    )

    preds = bert_pretrainer(dummy_inputs)

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    if restore_with_checkpointer:
      checkpoint_manager.restore_model_variables(bert_pretrainer, 0)
    else:
      keras_utils.restore_keras_checkpoint(
          checkpoint_dir, model=bert_pretrainer, restore_optimizer_vars=True
      )

    checkpoint_manager.close()

    restored_state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    preds_after_restoration = bert_pretrainer(dummy_inputs)

    keras.tree.assert_same_structure(state, restored_state)
    for expected, observed in zip(
        jax.tree.flatten(state)[0], jax.tree.flatten(restored_state)[0]
    ):
      # Ensures the objects are different but the values are the same.
      self.assertNotEqual(id(expected), id(observed))
      self.assertEqual(expected.shape, observed.shape)
      self.assertEqual(expected.dtype, observed.dtype)
      self.assertEqual(expected.sharding, observed.sharding)
      np.testing.assert_allclose(observed, expected)

    # Ensures predictions are identical.
    np.testing.assert_allclose(preds, preds_after_restoration)

  def test_keras_orbax_checkpointer_v3_no_non_trainable_variables(self):
    model = keras.Sequential(
        [keras.layers.Dense(5, name="dense")], name="model"
    )
    model.build((2, 10))
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    model.optimizer.build(model.trainable_variables)
    self.assertEmpty(model.non_trainable_variables)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir, max_to_keep=None
    )
    checkpoint_manager.save_model_variables(model, 0)
    checkpoint_manager.wait_until_finished()

    new_model = keras.Sequential(
        [keras.layers.Dense(5, name="dense")], name="model"
    )
    new_model.build((2, 10))
    new_model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    new_model.optimizer.build(new_model.trainable_variables)

    checkpoint_manager.restore_model_variables(new_model, 0)
    checkpoint_manager.close()

    for expected, observed in zip(
        [v.value for v in model.trainable_variables],
        [v.value for v in new_model.trainable_variables],
    ):
      np.testing.assert_allclose(observed, expected)

  def test_restore_keras_checkpoint(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    preds = bert_pretrainer(dummy_inputs)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.close()
    # Only models with SparseCore tables save their SparseCore topology.
    self.assertFalse(
        os.path.exists(
            os.path.join(
                checkpoint_dir, "1", keras_utils.SPARSECORE_TOPOLOGY_KEY
            )
        )
    )

    with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
      restored_model = keras_utils.restore_keras_checkpoint(checkpoint_dir)
    preds_after_restoration = restored_model(dummy_inputs)

    for expected, observed in zip(
        [v.value for v in bert_pretrainer.variables],
        [v.value for v in restored_model.variables],
    ):
      # Ensures the objects are different but the values are the same.
      self.assertNotEqual(id(expected), id(observed))
      self.assertEqual(expected.shape, observed.shape)
      self.assertEqual(expected.dtype, observed.dtype)
      self.assertEqual(expected.sharding, observed.sharding)
      np.testing.assert_allclose(observed, expected)

    self.assertDictEqual(
        bert_pretrainer.get_config(), restored_model.get_config()
    )
    np.testing.assert_allclose(preds, preds_after_restoration)

  @parameterized.named_parameters(
      dict(
          testcase_name="v3",
          manager_class=keras_utils.KerasOrbaxCheckpointManagerV3,
          checkpoint_version=keras_utils.CheckpointVersion.V3,
          allow_legacy_v2_checkpoints=False,
      ),
      dict(
          testcase_name="legacy_v2",
          manager_class=keras_utils.KerasOrbaxCheckpointManagerV2,
          checkpoint_version=keras_utils.CheckpointVersion.V2,
          allow_legacy_v2_checkpoints=True,
      ),
  )
  def test_resume_training_launcher_keeps_new_variables_at_init(
      self, manager_class, checkpoint_version, allow_legacy_v2_checkpoints
  ):
    """Warm starts a model with a new head from a checkpoint without it."""

    def make_model(with_new_head: bool) -> keras.Model:
      layers = [keras.layers.Dense(3, name="body")]
      if with_new_head:
        # The norm layer adds new non-trainable variables (moving statistics).
        layers.append(
            keras.layers.Dense(2, kernel_initializer="ones", name="new_head")
        )
        layers.append(keras.layers.BatchNormalization(name="new_head_norm"))
      model = keras.Sequential(layers, name="model")
      model.build((2, 4))
      model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
      model.optimizer.build(model.trainable_variables)
      return model

    with flagsaver.flagsaver(
        allow_legacy_v2_checkpoints=allow_legacy_v2_checkpoints
    ):
      source = make_model(with_new_head=False)
      source.layers[0].kernel.assign(np.full((4, 3), 0.7, dtype=np.float32))
      checkpoint_dir = self.create_tempdir().full_path
      checkpoint_manager = manager_class(checkpoint_dir)
      checkpoint_manager.save_model_variables(source, epoch=1)
      checkpoint_manager.close()

      target = make_model(with_new_head=True)
      launcher = keras_utils.ResumeTrainingLauncher(
          model_dir=checkpoint_dir,
          restore_optimizer_vars=False,
          restore_steps=False,
          restore_iterations=False,
          checkpoint_version=checkpoint_version,
          new_variable_pattern="new_head",
      )
      launcher.resume_training(
          target, tf.data.Dataset.from_tensors(np.zeros((2, 4), np.float32))
      )

      body, new_head, new_head_norm = target.layers
      np.testing.assert_array_equal(
          body.kernel.value, np.full((4, 3), 0.7, dtype=np.float32)
      )
      np.testing.assert_array_equal(
          body.bias.value, source.layers[0].bias.value
      )
      np.testing.assert_array_equal(new_head.kernel.value, np.ones((3, 2)))
      np.testing.assert_array_equal(new_head.bias.value, np.zeros((2,)))
      np.testing.assert_array_equal(
          new_head_norm.moving_variance.value, np.ones((2,))
      )

      with self.assertRaisesRegex(ValueError, "matches no model variable"):
        keras_utils.restore_keras_checkpoint(
            checkpoint_dir, model=target, new_variable_pattern="no_such_layer"
        )
      with self.assertRaisesRegex(ValueError, "restore_optimizer_vars=False"):
        keras_utils.restore_keras_checkpoint(
            checkpoint_dir,
            model=target,
            restore_optimizer_vars=True,
            new_variable_pattern="new_head",
        )

  def test_restore_keras_checkpoint_v3(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    preds = bert_pretrainer(dummy_inputs)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.close()
    # Only models with SparseCore tables save their SparseCore topology.
    self.assertFalse(
        os.path.exists(
            os.path.join(
                checkpoint_dir, "1", keras_utils.SPARSECORE_TOPOLOGY_KEY
            )
        )
    )

    restored_model = keras_utils.restore_keras_checkpoint(checkpoint_dir)
    preds_after_restoration = restored_model(dummy_inputs)

    for expected, observed in zip(
        [v.value for v in bert_pretrainer.variables],
        [v.value for v in restored_model.variables],
    ):
      self.assertNotEqual(id(expected), id(observed))
      self.assertEqual(expected.shape, observed.shape)
      self.assertEqual(expected.dtype, observed.dtype)
      self.assertEqual(expected.sharding, observed.sharding)
      np.testing.assert_allclose(observed, expected)

    self.assertDictEqual(
        bert_pretrainer.get_config(), restored_model.get_config()
    )
    np.testing.assert_allclose(preds, preds_after_restoration)

  def test_restore_shape_mismatch_fails(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir, max_to_keep=5
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, 0)
    checkpoint_manager.wait_until_finished()

    # Create a model with a different intermediate_dim, causing shape mismatches
    different_pretrainer = keras_hub.models.BertMaskedLM(
        backbone=keras_hub.models.BertBackbone(
            vocabulary_size=2048,
            num_layers=4,
            num_heads=8,
            hidden_dim=32,
            intermediate_dim=128,  # Different shape!
            max_sequence_length=128,
            num_segments=8,
            dropout=0.1,
        )
    )
    optimizer = keras.optimizers.Adam()
    different_pretrainer.compile(optimizer=optimizer)
    different_pretrainer.build(jax.tree.map(jnp.shape, dummy_inputs))
    different_pretrainer.optimizer.build(
        different_pretrainer.trainable_variables
    )

    with self.assertRaises(ValueError):
      checkpoint_manager.restore_model_variables(different_pretrainer, 0)

    checkpoint_manager.close()

  def test_restore_renamed_non_trainable_and_optimizer_variables(self):
    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir, max_to_keep=5
    )

    # Save side: model with my_layer, optimizer named adam_save
    model_save = MyTestModel(layer_name="my_layer", name="my_test_model")
    model_save(np.zeros((1, 10)))
    optimizer_save = keras.optimizers.Adam(name="adam_save")
    model_save.compile(optimizer=optimizer_save)
    optimizer_save.build(model_save.trainable_variables)

    # Initialize non-trainable and optimizer slot values to distinct values
    for i, var in enumerate(model_save.non_trainable_variables):
      var.assign(np.ones(var.shape) * (i + 7.0))
    for i, var in enumerate(model_save.optimizer.variables):
      var.assign(np.ones(var.shape) * (i + 9.0))

    checkpoint_manager.save_model_variables(model_save, 0)
    checkpoint_manager.wait_until_finished()

    # Restore side: model with my_layer, optimizer named adam_restore
    model_restore = MyTestModel(layer_name="my_layer", name="my_test_model")
    model_restore(np.zeros((1, 10)))
    optimizer_restore = keras.optimizers.Adam(name="adam_restore")
    model_restore.compile(optimizer=optimizer_restore)
    optimizer_restore.build(model_restore.trainable_variables)

    # Initialize to zeros
    for var in model_restore.non_trainable_variables:
      var.assign(np.zeros(var.shape))
    for var in model_restore.optimizer.variables:
      var.assign(np.zeros(var.shape))

    # Restore should succeed and map optimizer variables by index ordering
    checkpoint_manager.restore_model_variables(model_restore, 0)
    checkpoint_manager.close()

    # Verify non-trainable variables were restored
    for i, var in enumerate(model_restore.non_trainable_variables):
      np.testing.assert_allclose(var.value, np.ones(var.shape) * (i + 7.0))

    # Verify optimizer variables were restored
    for i, var in enumerate(model_restore.optimizer.variables):
      np.testing.assert_allclose(var.value, np.ones(var.shape) * (i + 9.0))

  def test_load_keras_model_config(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    config = keras.utils.serialize_keras_object(bert_pretrainer)
    config = json.loads(json.dumps(config))  # Converts tuples to lists.

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.close()

    self.assertEqual(
        config, keras_utils.load_keras_model_config(checkpoint_dir, epoch=1)
    )

  def test_restore_keras_checkpoint_flat_path_matches_predictions(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    preds = bert_pretrainer(dummy_inputs)
    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.close()
    flat_checkpoint_dir = os.path.join(checkpoint_dir, "1")

    with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
      restored_model = keras_utils.restore_keras_checkpoint(flat_checkpoint_dir)
    preds_after_restoration = restored_model(dummy_inputs)

    np.testing.assert_allclose(preds, preds_after_restoration)

  def test_load_keras_model_config_flat_path_returns_same_config(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    config = keras.utils.serialize_keras_object(bert_pretrainer)
    config = json.loads(json.dumps(config))
    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.close()
    flat_checkpoint_dir = os.path.join(checkpoint_dir, "1")

    restored_config = keras_utils.load_keras_model_config(flat_checkpoint_dir)

    self.assertEqual(config, restored_config)

  @parameterized.named_parameters(
      {
          "testcase_name": "nested_with_epoch",
          "test_path_suffix": "",
          "input_epoch": 42,
          "expected_epoch": 42,
      },
      {
          "testcase_name": "nested_without_epoch",
          "test_path_suffix": "",
          "input_epoch": None,
          "expected_epoch": 42,
      },
      {
          "testcase_name": "flat_path",
          "test_path_suffix": "42",
          "input_epoch": None,
          "expected_epoch": None,
      },
  )
  def test_resolve_orbax_checkpoint_path_success(
      self,
      test_path_suffix,
      input_epoch,
      expected_epoch,
  ):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=42)
    checkpoint_manager.close()
    test_path = os.path.join(checkpoint_dir, test_path_suffix)

    resolved_path, resolved_epoch = keras_utils.resolve_orbax_checkpoint_path(
        test_path, epoch=input_epoch
    )

    self.assertEqual(resolved_epoch, expected_epoch)
    self.assertEqual(resolved_path, os.path.join(checkpoint_dir, "42"))

  def test_resolve_orbax_checkpoint_path_missing_step(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    test_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(test_dir)
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=42)
    checkpoint_manager.close()

    with self.assertRaisesRegex(ValueError, "Step 99 not found"):
      keras_utils.resolve_orbax_checkpoint_path(test_dir, epoch=99)

  def test_resolve_orbax_checkpoint_path_empty_dir(self):
    test_dir = self.create_tempdir().full_path

    with self.assertRaisesRegex(FileNotFoundError, "No checkpoints found"):
      keras_utils.resolve_orbax_checkpoint_path(test_dir, epoch=None)

  @parameterized.named_parameters(
      {
          "testcase_name": "single_core",
          "data_parallel": False,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "restore_without_checkpointer_data_parallel",
          "data_parallel": True,
          "restore_with_checkpointer": False,
      },
      {
          "testcase_name": "restore_without_checkpointer_single_core",
          "data_parallel": False,
          "restore_with_checkpointer": False,
      },
  )
  def test_keras_orbax_checkpointer(
      self, data_parallel: bool, restore_with_checkpointer: bool
  ):
    if data_parallel:
      keras.distribution.set_distribution(keras.distribution.DataParallel())
    else:
      keras.distribution.set_distribution(None)

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManager(
        checkpoint_dir, max_to_keep=5
    )
    dummy_inputs = _create_dummy_inputs()

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.wait_until_finished()
    preds = bert_pretrainer(dummy_inputs)

    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    if restore_with_checkpointer:
      checkpoint_manager.restore_model_variables(bert_pretrainer, epoch=1)
    else:
      keras_utils.restore_keras_model(bert_pretrainer, checkpoint_dir)

    checkpoint_manager.close()

    restored_state = (
        [v.value for v in bert_pretrainer.trainable_variables],
        [v.value for v in bert_pretrainer.non_trainable_variables],
        [v.value for v in bert_pretrainer.optimizer.variables],
    )
    preds_after_restoration = bert_pretrainer(dummy_inputs)

    # Ensures the objects are different but the values are the same.
    def _close(a: jax.Array, b: jax.Array):
      return bool(np.array(jnp.allclose(a, b))) and id(a) != id(b)

    for x in jax.tree.leaves(jax.tree.map(_close, state, restored_state)):
      self.assertTrue(x)

    # Ensures predictions are identical.
    self.assertTrue(_close(preds, preds_after_restoration))

  def test_restore_keras_model_error_cases(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    checkpoint_dir = self.create_tempdir().full_path
    checkpointer = keras_utils.KerasOrbaxCheckpointManager(checkpoint_dir)
    checkpointer.save_model_variables(bert_pretrainer, epoch=2)
    checkpointer.wait_until_finished()
    with self.assertRaises(ValueError):
      keras_utils.restore_keras_model(bert_pretrainer, checkpoint_dir, step=0)

    with self.assertRaises(FileNotFoundError):
      keras_utils.restore_keras_model(bert_pretrainer, "not_found_dir")

  def test_restore_keras_model_fails_on_v3_checkpoint(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.wait_until_finished()

    with self.assertRaisesRegex(
        ValueError, "is in V2/V3 format.*restore_keras_checkpoint"
    ):
      keras_utils.restore_keras_model(bert_pretrainer, checkpoint_dir, step=1)

    checkpoint_manager.close()

  def test_restore_keras_model_fails_on_v2_checkpoint(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir
    )
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.wait_until_finished()

    with self.assertRaisesRegex(
        ValueError, "is in V2/V3 format.*restore_keras_checkpoint"
    ):
      keras_utils.restore_keras_model(bert_pretrainer, checkpoint_dir, step=1)

    checkpoint_manager.close()

  def test_restore_keras_checkpoint_fails_on_v1_checkpoint(self):
    dummy_inputs = _create_dummy_inputs()
    bert_pretrainer = _create_model(jax.tree.map(jnp.shape, dummy_inputs))

    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = keras_utils.KerasOrbaxCheckpointManager(checkpoint_dir)
    checkpoint_manager.save_model_variables(bert_pretrainer, epoch=1)
    checkpoint_manager.wait_until_finished()

    # We expect it to fail because restore_keras_checkpoint expects V2/V3
    # structure. We want it to fail loudly and suggest using
    # restore_keras_model.
    with self.assertRaisesRegex(
        ValueError, "is in V1 format.*restore_keras_model"
    ):
      keras_utils.restore_keras_checkpoint(
          checkpoint_dir, model=bert_pretrainer
      )

    checkpoint_manager.close()

  @parameterized.named_parameters(
      {
          "testcase_name": "restore_with_checkpointer",
          "restore_with_checkpointer": True,
      },
      {
          "testcase_name": "restore_without_checkpointer",
          "restore_with_checkpointer": False,
      },
  )
  def test_metrics_variables_checkpointing(
      self, restore_with_checkpointer: bool
  ):
    checkpoint_dir = self.create_tempdir().full_path
    checkpointer = keras_utils.KerasOrbaxCheckpointManager(checkpoint_dir)
    epoch = 1
    dummy_inputs = _create_dummy_inputs()

    source_bert_pretrainer = _create_model(
        jax.tree.map(jnp.shape, dummy_inputs)
    )
    source_state = source_bert_pretrainer._get_jax_state(  # pylint: disable=protected-access
        trainable_variables=True,
        non_trainable_variables=True,
        optimizer_variables=True,
        metrics_variables=True,
    )
    checkpointer.save(step=epoch, items=source_state)
    checkpointer.wait_until_finished()

    target_bert_pretrainer = _create_model(
        jax.tree.map(jnp.shape, dummy_inputs)
    )
    if restore_with_checkpointer:
      checkpointer.restore_model_variables(target_bert_pretrainer, epoch)
    else:
      keras_utils.restore_keras_model(target_bert_pretrainer, checkpoint_dir)

    self.assertGreater(target_bert_pretrainer.count_params(), 0)
    self.assertLen(
        target_bert_pretrainer.layers, len(source_bert_pretrainer.layers)
    )
    for l1, l2 in zip(
        target_bert_pretrainer.layers, source_bert_pretrainer.layers
    ):
      for w1, w2 in zip(l1.weights, l2.weights):
        np.testing.assert_almost_equal(
            keras.ops.convert_to_numpy(w1.value),
            keras.ops.convert_to_numpy(w2.value),
        )
        self.assertSequenceEqual(w1.dtype, w2.dtype)

  @parameterized.named_parameters(
      {
          "testcase_name": "restore_all_variables",
          "restore_optimizer_vars": True,
          "restore_steps": True,
          "restore_iterations": True,
          "expected_learning_rate": 0.01,
          "expected_iterations": 100,
          "expected_initial_epoch": 2,
          "legacy_format": True,
      },
      {
          "testcase_name": "restore_without_optimizer_vars",
          "restore_optimizer_vars": False,
          "restore_steps": True,
          "restore_iterations": True,
          "expected_learning_rate": 0.1,
          "expected_iterations": 0,
          "expected_initial_epoch": 2,
          "legacy_format": True,
      },
      {
          "testcase_name": "restore_without_steps",
          "restore_optimizer_vars": True,
          "restore_steps": False,
          "restore_iterations": True,
          "expected_learning_rate": 0.01,
          "expected_iterations": 100,
          "expected_initial_epoch": None,
          "legacy_format": True,
      },
      {
          "testcase_name": "restore_without_iterations",
          "restore_optimizer_vars": True,
          "restore_steps": True,
          "restore_iterations": False,
          "expected_learning_rate": 0.1,
          "expected_iterations": 0,
          "expected_initial_epoch": 2,
          "legacy_format": True,
      },
      {
          "testcase_name": "restore_only_model_variables",
          "restore_optimizer_vars": False,
          "restore_steps": False,
          "restore_iterations": False,
          "expected_learning_rate": 0.1,
          "expected_iterations": 0,
          "expected_initial_epoch": None,
          "legacy_format": True,
      },
      {
          "testcase_name": "restore_all_variables_with_new_format",
          "restore_optimizer_vars": True,
          "restore_steps": True,
          "restore_iterations": True,
          "expected_learning_rate": 0.01,
          "expected_iterations": 100,
          "expected_initial_epoch": 2,
          "legacy_format": False,
      },
      {
          "testcase_name": "restore_only_model_variables_with_new_format",
          "restore_optimizer_vars": False,
          "restore_steps": False,
          "restore_iterations": False,
          "expected_learning_rate": 0.1,
          "expected_iterations": 0,
          "expected_initial_epoch": None,
          "legacy_format": False,
      },
  )
  def test_restore_keras_model_with_different_options(
      self,
      restore_optimizer_vars: bool,
      restore_steps: bool,
      restore_iterations: bool,
      expected_learning_rate: float,
      expected_iterations: int,
      expected_initial_epoch: int | None,
      legacy_format: bool,
  ):
    checkpoint_dir = self.create_tempdir().full_path
    if legacy_format:
      checkpointer = keras_utils.KerasOrbaxCheckpointManager(checkpoint_dir)
    else:
      checkpointer = keras_utils.KerasOrbaxCheckpointManagerV2(checkpoint_dir)
    epoch = 1
    dummy_inputs = _create_dummy_inputs()
    source_bert_pretrainer = _create_model(
        jax.tree.map(jnp.shape, dummy_inputs)
    )
    source_bert_pretrainer.optimizer.iterations.assign(100)
    source_state = source_bert_pretrainer._get_jax_state(  # pylint: disable=protected-access
        trainable_variables=True,
        non_trainable_variables=True,
        optimizer_variables=True,
    )
    if legacy_format:
      checkpointer.save(step=epoch, items=source_state)
    else:
      checkpointer.save_model_variables(source_bert_pretrainer, epoch=epoch)
    checkpointer.wait_until_finished()

    target_bert_pretrainer = _create_model(
        jax.tree.map(jnp.shape, dummy_inputs)
    )
    if legacy_format:
      keras_utils.restore_keras_model(
          target_bert_pretrainer,
          checkpoint_dir,
          restore_optimizer_vars=restore_optimizer_vars,
          restore_steps=restore_steps,
          restore_iterations=restore_iterations,
      )
    else:
      with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
        keras_utils.restore_keras_checkpoint(
            checkpoint_dir,
            model=target_bert_pretrainer,
            restore_optimizer_vars=restore_optimizer_vars,
            restore_model_epoch=restore_steps,
            restore_iterations=restore_iterations,
        )

    self.assertEqual(
        target_bert_pretrainer.optimizer.iterations.value, expected_iterations
    )
    self.assertEqual(
        target_bert_pretrainer.optimizer.learning_rate,
        expected_learning_rate,
    )
    self.assertEqual(
        target_bert_pretrainer._initial_epoch, expected_initial_epoch
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "KerasOrbaxCheckpointManager",
          "checkpoint_manager_cls": keras_utils.KerasOrbaxCheckpointManager,
      },
      {
          "testcase_name": "KerasOrbaxCheckpointManagerV2",
          "checkpoint_manager_cls": keras_utils.KerasOrbaxCheckpointManagerV2,
      },
  )
  def test_epoch_orbax_checkpoint_and_restore_callback_saves_at_epoch_0(
      self, checkpoint_manager_cls
  ):
    checkpoint_dir = self.create_tempdir().full_path
    checkpoint_manager = checkpoint_manager_cls(
        checkpoint_dir, max_to_keep=5
    )
    dummy_inputs = _create_dummy_inputs()
    model = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    callback = keras_utils.EpochOrbaxCheckpointAndRestoreCallback(
        checkpoint_manager
    )
    callback.set_model(model)

    self.assertIsNone(checkpoint_manager.latest_step())

    callback.on_train_begin()
    checkpoint_manager.wait_until_finished()
    self.assertTrue(os.path.exists(os.path.join(checkpoint_dir, "0")))

  def test_epoch_summary_callback_writes_on_process_0(self):
    log_dir = self.create_tempdir().full_path
    dummy_inputs = _create_dummy_inputs()
    model = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    with mock.patch.object(keras_utils.jax, "process_index", return_value=0):
      callback = keras_utils.EpochSummaryCallback(
          log_dir=log_dir,
          steps_per_epoch=10,
          write_steps_per_second=False,
      )
    callback.set_model(model)
    with mock.patch.object(
        callback.summary,
        "create_file_writer",
        wraps=callback.summary.create_file_writer,
    ) as mock_create_file_writer:
      callback.on_train_begin()
      logs = {f"metric_{i}": float(i) for i in range(15)}
      logs["val_loss"] = 0.4
      callback.on_epoch_end(epoch=1, logs=logs)

      self.assertIn("num_params/total", logs)
      self.assertIn("val_num_params/total", logs)
      train_dir = os.path.join(log_dir, "train")
      val_dir = os.path.join(log_dir, "validation")
      mock_create_file_writer.assert_has_calls([
          mock.call(train_dir, max_queue=1000),
          mock.call(val_dir, max_queue=1000),
      ])

      # Leaving `with writer.as_default():` flushes events before
      # `on_train_end` (needed by `evaluate_continuously`).
      [train_event_file] = os.listdir(train_dir)
      train_events = list(
          tf.compat.v1.train.summary_iterator(
              os.path.join(train_dir, train_event_file)
          )
      )
      expected_train_tags = {f"metric_{i}" for i in range(15)} | {
          "learning_rate",
          "num_params/trainable",
          "num_params/non_trainable",
          "num_params/optimizer",
          "num_params/total",
      }
      self.assertEqual(
          {
              value.tag
              for event in train_events
              for value in event.summary.value
          },
          expected_train_tags,
      )
      self.assertEqual(
          {event.step for event in train_events if event.summary.value},
          {10},
      )

      [val_event_file] = os.listdir(val_dir)
      val_events = list(
          tf.compat.v1.train.summary_iterator(
              os.path.join(val_dir, val_event_file)
          )
      )
      self.assertEqual(
          {value.tag for event in val_events for value in event.summary.value},
          {
              "loss",
              "num_params/trainable",
              "num_params/non_trainable",
              "num_params/optimizer",
              "num_params/total",
          },
      )
      self.assertEqual(
          {event.step for event in val_events if event.summary.value},
          {10},
      )
      callback.on_train_end()

  def test_epoch_summary_callback_skips_writes_on_other_processes(self):
    log_dir = self.create_tempdir().full_path
    dummy_inputs = _create_dummy_inputs()
    model = _create_model(jax.tree.map(jnp.shape, dummy_inputs))
    with mock.patch.object(keras_utils.jax, "process_index", return_value=1):
      callback = keras_utils.EpochSummaryCallback(
          log_dir=log_dir,
          steps_per_epoch=10,
          write_steps_per_second=False,
      )
    callback.set_model(model)
    with mock.patch.object(
        callback.summary,
        "create_file_writer",
        wraps=callback.summary.create_file_writer,
    ) as mock_create_file_writer:
      callback.on_train_begin()
      logs = {f"metric_{i}": float(i) for i in range(15)}
      logs["val_loss"] = 0.4
      callback.on_epoch_end(epoch=1, logs=logs)

      # `num_params` must still be populated in `logs` on all processes.
      self.assertIn("num_params/total", logs)
      self.assertIn("val_num_params/total", logs)
      mock_create_file_writer.assert_not_called()
      self.assertFalse(os.path.exists(os.path.join(log_dir, "train")))
      self.assertFalse(os.path.exists(os.path.join(log_dir, "validation")))
      callback.on_train_end()


class KerasOrbaxCheckpointUtilsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.checkpoint_dir = self.create_tempdir().full_path

  def test_is_v3_checkpoint_true(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    self.assertTrue(keras_utils.is_v3_checkpoint(self.checkpoint_dir))
    self.assertTrue(keras_utils.is_v3_checkpoint(self.checkpoint_dir, epoch=1))

  def test_is_v3_checkpoint_false_for_v1(self):
    manager = keras_utils.KerasOrbaxCheckpointManager(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    self.assertFalse(keras_utils.is_v3_checkpoint(self.checkpoint_dir))

  def test_is_v3_checkpoint_false_for_missing(self):
    with self.assertRaises(FileNotFoundError):
      keras_utils.is_v3_checkpoint(self.checkpoint_dir)
    with self.assertRaises(FileNotFoundError):
      keras_utils.is_v3_checkpoint(self.checkpoint_dir, epoch=1)

  def test_restore_partial_checkpoint_success(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential(
        [
            keras.layers.Dense(2, name="dense1"),
            keras.layers.Dense(1, name="dense2"),
        ],
        name="my_model",
    )
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    model.layers[0].kernel.assign([[1.0, 2.0]])
    model.layers[1].kernel.assign([[3.0], [4.0]])

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    new_model = keras.Sequential(
        [
            keras.layers.Dense(2, name="dense1"),
            keras.layers.Dense(1, name="dense2"),
        ],
        name="my_model",
    )
    new_model.build((1, 1))

    new_model.layers[0].kernel.assign([[0.0, 0.0]])
    new_model.layers[1].kernel.assign([[0.0], [0.0]])

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            new_model.layers[0].kernel.path: new_model.layers[0].kernel,
            new_model.layers[0].bias.path: new_model.layers[0].bias,
        }
    }

    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir, partial_vars, epoch=1
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(new_model.layers[0].kernel.value, [[1.0, 2.0]])
    np.testing.assert_allclose(new_model.layers[1].kernel.value, [[0.0], [0.0]])

  def test_restore_partial_checkpoint_non_overlapping_architectures(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    # Model in checkpoint has dense1 and dense2
    model = keras.Sequential(
        [
            keras.layers.Dense(2, name="dense1"),
            keras.layers.Dense(1, name="dense2"),
        ],
        name="my_model",
    )
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    model.layers[0].kernel.assign([[1.0, 2.0]])
    model.layers[1].kernel.assign([[3.0], [4.0]])

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    # New model has dense1 and dense3 (dense2 is missing, dense3 is new)
    new_model = keras.Sequential(
        [
            keras.layers.Dense(2, name="dense1"),
            keras.layers.Dense(3, name="dense3"),
        ],
        name="my_model",
    )
    new_model.build((1, 1))

    new_model.layers[0].kernel.assign([[0.0, 0.0]])
    new_model.layers[1].kernel.assign([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    # We only restore dense1 from the checkpoint
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            new_model.layers[0].kernel.path: new_model.layers[0].kernel,
            new_model.layers[0].bias.path: new_model.layers[0].bias,
        }
    }

    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir, partial_vars, epoch=1
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    # dense1 should be restored
    np.testing.assert_allclose(new_model.layers[0].kernel.value, [[1.0, 2.0]])
    # dense3 should remain unchanged (zeros)
    np.testing.assert_allclose(
        new_model.layers[1].kernel.value, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )

  def test_restore_partial_checkpoint_nested_layer_mismatch(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class ParentLayer(keras.layers.Layer):

      def __init__(self, nested_name, **kwargs):
        super().__init__(**kwargs)
        self.nested = keras.layers.Dense(2, name=nested_name)

      def call(self, x):
        return self.nested(x)

    # Model A has nested layer named "dense_a" under "parent"
    model_a = keras.Sequential(
        [ParentLayer(nested_name="dense_a", name="parent")], name="model"
    )
    model_a.compile(optimizer="adam")
    model_a.build((1, 1))
    model_a.optimizer.build(model_a.trainable_variables)
    manager.save_model_variables(model_a, epoch=1)
    manager.wait_until_finished()

    # Model B has nested layer named "dense_b" under "parent"
    model_b = keras.Sequential(
        [ParentLayer(nested_name="dense_b", name="parent")], name="model"
    )
    model_b.build((1, 1))

    # Try to restore model_b variables (which have paths like
    # 'parent/dense_b/kernel')
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model_b.layers[0].nested.kernel.path: (
                model_b.layers[0].nested.kernel
            ),
        }
    }

    # This should fail because 'parent/dense_b/kernel' is not in the checkpoint
    with self.assertRaisesRegex(ValueError, "Missing paths in checkpoint"):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )

  def test_restore_partial_checkpoint_with_transforms(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    # Source model has a dense layer named "source_dense"
    model_src = keras.Sequential(
        [keras.layers.Dense(2, name="source_dense")],
        name="source_model",
    )
    model_src.compile(optimizer="adam")
    model_src.build((1, 1))
    model_src.optimizer.build(model_src.trainable_variables)
    test_kernel = np.array([[3.0, 5.0]], dtype=np.float32)
    test_bias = np.array([1.5, 2.5], dtype=np.float32)
    model_src.layers[0].kernel.assign(test_kernel)
    model_src.layers[0].bias.assign(test_bias)

    manager.save_model_variables(model_src, epoch=1)
    manager.wait_until_finished()

    # Target model has a dense layer with a different name / path "target_dense"
    model_dst = keras.Sequential(
        [keras.layers.Dense(2, name="target_dense")],
        name="target_model",
    )
    model_dst.build((1, 1))
    model_dst.layers[0].kernel.assign(np.zeros((1, 2), dtype=np.float32))
    model_dst.layers[0].bias.assign(np.zeros((2,), dtype=np.float32))

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            "target_model/target_dense/kernel": model_dst.layers[0].kernel,
            "target_model/target_dense/bias": model_dst.layers[0].bias,
        }
    }

    # Provide explicit transforms to map target variable paths to source
    # checkpoint paths.
    transforms = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            "target_model/target_dense/kernel": ocp.transform_utils.Transform(
                original_key=(
                    f"{keras_utils.TRAINABLE_VARIABLES_KEY}/"
                    "source_model/source_dense/kernel"
                )
            ),
            "target_model/target_dense/bias": ocp.transform_utils.Transform(
                original_key=(
                    f"{keras_utils.TRAINABLE_VARIABLES_KEY}/"
                    "source_model/source_dense/bias"
                )
            ),
        }
    }

    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir,
        partial_vars,
        epoch=1,
        transforms=transforms,
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(model_dst.layers[0].kernel.value, test_kernel)
    np.testing.assert_allclose(model_dst.layers[0].bias.value, test_bias)
    manager.close()

  def test_restore_partial_checkpoint_invalid_keys(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    partial_vars = {
        keras_utils.NON_TRAINABLE_VARIABLES_KEY: {
            "some_path": model.trainable_variables[0]
        }
    }
    with self.assertRaisesRegex(
        ValueError,
        "Partial restoration is only supported for trainable variables",
    ):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )

    partial_vars = {
        keras_utils.OPTIMIZER_VARIABLES_KEY: {
            "some_path": model.trainable_variables[0]
        }
    }
    with self.assertRaisesRegex(
        ValueError,
        "Partial restoration is only supported for trainable variables",
    ):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )

  def test_restore_optimizer_mismatch_fails(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    # Save side: model with SGD optimizer
    model_sgd = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="my_model"
    )
    model_sgd.compile(optimizer="sgd")
    model_sgd.build((1, 1))
    model_sgd.optimizer.build(model_sgd.trainable_variables)

    manager.save_model_variables(model_sgd, epoch=1)
    manager.wait_until_finished()

    # Restore side: model with Adam optimizer
    model_adam = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="my_model"
    )
    model_adam.compile(optimizer="adam")
    model_adam.build((1, 1))
    model_adam.optimizer.build(model_adam.trainable_variables)

    # Attempting to restore should fail because Adam has more variables than SGD
    # and they cannot be matched.
    with self.assertRaisesRegex(
        ValueError, "Failed to restore optimizer variables"
    ):
      keras_utils.restore_keras_checkpoint(
          self.checkpoint_dir,
          model=model_adam,
          restore_optimizer_vars=True,
          epoch=1,
      )
    manager.close()

  def test_restore_partial_checkpoint_fails_on_v2(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir=self.checkpoint_dir
    )
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer="adam")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)
    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model.layers[0].kernel.path: model.layers[0].kernel
        }
    }
    with self.assertRaisesRegex(
        ValueError, "restore_partial_checkpoint only supports V3"
    ):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )
    manager.close()

  def test_restore_non_trainable_mismatch_fails(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    # Save side: model WITHOUT non-trainable variables (Dense only)
    model_a = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="my_model"
    )
    model_a.compile(optimizer="sgd")
    model_a.build((1, 1))
    model_a.optimizer.build(model_a.trainable_variables)

    manager.save_model_variables(model_a, epoch=1)
    manager.wait_until_finished()

    # Restore side: model WITH non-trainable variables (BatchNormalization)
    # BN adds moving_mean and moving_variance (non-trainable)
    # scale=False, center=False to avoid adding trainable vars (gamma, beta)
    model_b = keras.Sequential(
        [
            keras.layers.BatchNormalization(
                scale=False, center=False, name="bn"
            ),
            keras.layers.Dense(1, name="dense"),
        ],
        name="my_model",
    )
    model_b.compile(optimizer="sgd")
    model_b.build((1, 1))
    model_b.optimizer.build(model_b.trainable_variables)

    # Restore should fail because BN variables are missing from checkpoint
    with self.assertRaises(ValueError):
      keras_utils.restore_keras_checkpoint(
          self.checkpoint_dir,
          model=model_b,
          restore_optimizer_vars=False,
          epoch=1,
      )
    manager.close()

  def test_restore_v3_missing_metadata_file_fails(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential([keras.layers.Dense(1, name="dense")])
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    # Remove non_trainable_paths metadata directory
    nt_path = os.path.join(
        self.checkpoint_dir, "1", keras_utils.NON_TRAINABLE_PATHS_KEY
    )
    self.assertTrue(os.path.exists(nt_path))
    shutil.rmtree(nt_path)

    with self.assertRaisesRegex(
        ValueError,
        "missing required checkpoint item",
    ):
      keras_utils.restore_keras_checkpoint(
          self.checkpoint_dir,
          model=model,
          restore_optimizer_vars=False,
          epoch=1,
      )
    manager.close()

  def test_validate_v3_checkpoint_missing_state_key_fails(self):
    step_dir = os.path.join(self.checkpoint_dir, "1")
    os.makedirs(step_dir, exist_ok=True)
    os.makedirs(
        os.path.join(step_dir, keras_utils.STATE_CHECKPOINT_KEY), exist_ok=True
    )
    for meta_key in (
        keras_utils.NON_TRAINABLE_PATHS_KEY,
        keras_utils.OPTIMIZER_PATHS_KEY,
        keras_utils.SHARED_VARIABLE_MAP_KEY,
    ):
      with open(os.path.join(step_dir, meta_key), "w") as f:
        f.write('{"paths": []}')

    incomplete_metadata = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {},
        # Missing NON_TRAINABLE_VARIABLES_KEY and OPTIMIZER_VARIABLES_KEY
    }
    with self.assertRaisesRegex(
        ValueError,
        "missing required state keys in checkpoint metadata",
    ):
      keras_utils.validate_v3_checkpoint(step_dir, incomplete_metadata)

  def test_extract_shared_variable_map(self):
    shared_dense = keras.layers.Dense(2, name="shared_dense")

    class SurfaceLayer(keras.layers.Layer):

      def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

      def call(self, x):
        return self.inner(x)

    model = keras.Sequential(
        [
            SurfaceLayer(shared_dense, name="chrome_surface"),
            SurfaceLayer(shared_dense, name="search_surface"),
        ],
        name="my_model",
    )
    model.build((1, 2))

    shared_var_map = keras_utils.extract_shared_variable_map(model)
    expected_map = {
        "my_model/search_surface/shared_dense/kernel": (
            "my_model/chrome_surface/shared_dense/kernel"
        ),
        "my_model/search_surface/shared_dense/bias": (
            "my_model/chrome_surface/shared_dense/bias"
        ),
    }
    self.assertEqual(shared_var_map, expected_map)

  def test_extract_shared_variable_map_no_shared_variables(self):
    model = keras.Sequential(
        [
            keras.layers.Dense(4, name="dense_1"),
            keras.layers.Dense(2, name="dense_2"),
        ],
        name="sequential_model",
    )
    model.build((1, 8))
    shared_var_map = keras_utils.extract_shared_variable_map(model)
    self.assertEmpty(shared_var_map)

  def test_extract_shared_variable_map_multi_surface(self):
    shared_dense = keras.layers.Dense(2, name="shared_dense")

    class SurfaceLayer(keras.layers.Layer):

      def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

      def call(self, x):
        return self.inner(x)

    model = keras.Sequential(
        [
            SurfaceLayer(shared_dense, name="surface_a"),
            SurfaceLayer(shared_dense, name="surface_b"),
            SurfaceLayer(shared_dense, name="surface_c"),
        ],
        name="my_model",
    )
    model.build((1, 2))

    shared_var_map = keras_utils.extract_shared_variable_map(model)
    expected_map = {
        "my_model/surface_b/shared_dense/kernel": (
            "my_model/surface_a/shared_dense/kernel"
        ),
        "my_model/surface_b/shared_dense/bias": (
            "my_model/surface_a/shared_dense/bias"
        ),
        "my_model/surface_c/shared_dense/kernel": (
            "my_model/surface_a/shared_dense/kernel"
        ),
        "my_model/surface_c/shared_dense/bias": (
            "my_model/surface_a/shared_dense/bias"
        ),
    }
    self.assertEqual(shared_var_map, expected_map)

  def test_extract_shared_variable_map_deeply_nested(self):
    shared_dense = keras.layers.Dense(2, name="shared_dense")

    class TowerLayer(keras.layers.Layer):

      def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

      def call(self, x):
        return self.inner(x)

    class SurfaceLayer(keras.layers.Layer):

      def __init__(self, tower, **kwargs):
        super().__init__(**kwargs)
        self.tower = tower

      def call(self, x):
        return self.tower(x)

    model = keras.Sequential(
        [
            SurfaceLayer(
                TowerLayer(shared_dense, name="tower"), name="surface_a"
            ),
            SurfaceLayer(
                TowerLayer(shared_dense, name="tower"), name="surface_b"
            ),
        ],
        name="nested_model",
    )
    model.build((1, 2))

    shared_var_map = keras_utils.extract_shared_variable_map(model)
    expected_map = {
        "nested_model/surface_b/tower/shared_dense/kernel": (
            "nested_model/surface_a/tower/shared_dense/kernel"
        ),
        "nested_model/surface_b/tower/shared_dense/bias": (
            "nested_model/surface_a/tower/shared_dense/bias"
        ),
    }
    self.assertEqual(shared_var_map, expected_map)

  def test_extract_shared_variable_map_with_suffixed_layers(self):
    shared_dense = keras.layers.Dense(2)

    class SurfaceLayer(keras.layers.Layer):

      def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

      def call(self, x):
        return self.inner(x)

    model = keras.Sequential(
        [
            SurfaceLayer(shared_dense),
            SurfaceLayer(shared_dense),
        ],
        name="my_model",
    )
    model.build((1, 2))

    # Verify that child layer names with uniquifying suffixes (e.g. dense_1)
    # map correctly to the first instance.
    shared_var_map = keras_utils.extract_shared_variable_map(model)
    self.assertNotEmpty(shared_var_map)
    for logical_path, canonical_path in shared_var_map.items():
      self.assertNotEqual(logical_path, canonical_path)
      self.assertTrue(
          logical_path.endswith("/kernel") or logical_path.endswith("/bias")
      )

  def test_restore_partial_checkpoint_with_shared_variable_map(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.chrome_surface = keras.Sequential(
            [self.shared_emb], name="chrome_surface"
        )
        self.search_surface = keras.Sequential(
            [self.shared_emb], name="search_surface"
        )

      def build(self, input_shape):
        self.shared_emb.build(input_shape)
        self.chrome_surface.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.chrome_surface(x) + self.search_surface(x)

    model_source = MultiSurfaceModel(name="model")
    model_source.compile(optimizer="adam")
    model_source.build((1, 1))
    model_source.optimizer.build(model_source.trainable_variables)
    test_weights = np.ones((10, 4), dtype=np.float32) * 7.5
    model_source.shared_emb.embeddings.assign(test_weights)

    manager.save_model_variables(model_source, epoch=1)
    manager.wait_until_finished()

    # Target model only has search_surface with its own independent embedding
    # layer.
    class SearchOnlyModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.search_surface = keras.Sequential(
            [self.target_emb], name="search_surface"
        )

      def build(self, input_shape):
        self.target_emb.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.search_surface(x)

    model_target = SearchOnlyModel(name="model")
    model_target.build((1, 1))
    model_target.target_emb.embeddings.assign(
        np.zeros((10, 4), dtype=np.float32)
    )

    # Partial restore targeting only search_surface's embeddings
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model_target.target_emb.embeddings.path: (
                model_target.target_emb.embeddings
            )
        }
    }

    # Restores successfully using the shared variable map automatically
    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir, partial_vars, epoch=1
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(
        model_target.target_emb.embeddings.value, test_weights
    )
    manager.close()

  def test_restore_partial_checkpoint_explicit_transforms_precedence(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.chrome_surface = keras.Sequential(
            [self.shared_emb], name="chrome_surface"
        )
        self.search_surface = keras.Sequential(
            [self.shared_emb], name="search_surface"
        )
        self.custom_emb = keras.layers.Embedding(10, 4, name="custom_emb")

      def build(self, input_shape):
        self.shared_emb.build(input_shape)
        self.chrome_surface.build(input_shape)
        self.search_surface.build(input_shape)
        self.custom_emb.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return (
            self.chrome_surface(x)
            + self.search_surface(x)
            + self.custom_emb(x)
        )

    model_source = MultiSurfaceModel(name="model")
    model_source.compile(optimizer="adam")
    model_source.build((1, 1))
    model_source.optimizer.build(model_source.trainable_variables)
    shared_weights = np.ones((10, 4), dtype=np.float32) * 7.5
    custom_weights = np.ones((10, 4), dtype=np.float32) * 3.0
    model_source.shared_emb.embeddings.assign(shared_weights)
    model_source.custom_emb.embeddings.assign(custom_weights)

    manager.save_model_variables(model_source, epoch=1)
    manager.wait_until_finished()

    class SearchOnlyModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.search_surface = keras.Sequential(
            [self.target_emb], name="search_surface"
        )

      def build(self, input_shape):
        self.target_emb.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.search_surface(x)

    model_target = SearchOnlyModel(name="model")
    model_target.build((1, 1))
    model_target.target_emb.embeddings.assign(
        np.zeros((10, 4), dtype=np.float32)
    )

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model_target.target_emb.embeddings.path: (
                model_target.target_emb.embeddings
            )
        }
    }

    # Explicit transform mapping target to custom_emb instead of
    # shared_variable_map default (chrome_surface).
    explicit_transforms = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model_target.target_emb.embeddings.path: (
                ocp.transform_utils.Transform(
                    original_key=(
                        f"{keras_utils.TRAINABLE_VARIABLES_KEY}"
                        "/model/custom_emb/embeddings"
                    )
                )
            )
        }
    }

    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir,
        partial_vars,
        epoch=1,
        transforms=explicit_transforms,
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(
        model_target.target_emb.embeddings.value, custom_weights
    )
    manager.close()

  def test_restore_partial_checkpoint_suffixed_target_path_fails_without_transform(
      self,
  ):
    """Verifies suffixed paths fail without transform and resolve via shared_var_map."""
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_dense = keras.layers.Dense(2, name="dense")
        self.surface_b = keras.Sequential(
            [self.shared_dense], name="surface_b"
        )
        self.surface_a = keras.Sequential(
            [self.shared_dense], name="surface_a"
        )

      def build(self, input_shape):
        # Building surface_b first ensures shared_dense gets its canonical
        # path under surface_b ("model/surface_b/dense/kernel").
        self.surface_b.build(input_shape)
        self.surface_a.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.surface_b(x) + self.surface_a(x)

    model_source = MultiSurfaceModel(name="model")
    model_source.compile(optimizer="adam")
    model_source.build((1, 2))
    model_source.optimizer.build(model_source.trainable_variables)
    test_weights = np.ones((2, 2), dtype=np.float32) * 4.2
    model_source.shared_dense.kernel.assign(test_weights)

    manager.save_model_variables(model_source, epoch=1)
    manager.wait_until_finished()

    # Target model has a suffixed surface name (surface_a_1 due to
    # auto-naming or naming drift) instead of surface_a.
    class SuffixedModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.surface_a = keras.Sequential(
            [keras.layers.Dense(2, name="dense")],
            name="surface_a_1",
        )

      def build(self, input_shape):
        self.surface_a.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.surface_a(x)

    model_target = SuffixedModel(name="model")
    model_target.build((1, 2))
    target_dense = model_target.surface_a.layers[0]
    target_dense.kernel.assign(np.zeros((2, 2), dtype=np.float32))

    suffixed_target_path = target_dense.kernel.path
    self.assertEqual(
        suffixed_target_path, "model/surface_a_1/dense/kernel"
    )

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            suffixed_target_path: target_dense.kernel
        }
    }

    # 1. Proves that V3 strict matching fails fast when target path has suffix
    # drift (surface_a_1) because checkpoint only contains surface_b and alias
    # surface_a.
    with self.assertRaisesRegex(
        ValueError,
        (
            r"(?i)missing paths in checkpoint:"
            r" \['model/surface_a_1/dense/kernel'\]"
        ),
    ):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )

    # 2. Proves that providing an explicit transform (surface_a_1 -> surface_a)
    # succeeds, resolving surface_a through shared_variable_map to surface_b.
    model_target_2 = SuffixedModel(name="model")
    model_target_2.build((1, 2))
    target_dense_2 = model_target_2.surface_a.layers[0]
    target_dense_2.kernel.assign(np.zeros((2, 2), dtype=np.float32))

    partial_vars_2 = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            suffixed_target_path: target_dense_2.kernel
        }
    }
    explicit_transform = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            suffixed_target_path: ocp.transform_utils.Transform(
                original_key=(
                    f"{keras_utils.TRAINABLE_VARIABLES_KEY}"
                    "/model/surface_a/dense/kernel"
                )
            )
        }
    }
    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir,
        partial_vars_2,
        epoch=1,
        transforms=explicit_transform,
    )
    for key, var_dict in partial_vars_2.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(
        target_dense_2.kernel.value, test_weights
    )
    manager.close()

  def test_restore_keras_checkpoint_v3_with_shared_variable_map(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.chrome_surface = keras.Sequential(
            [self.shared_emb], name="chrome_surface"
        )
        self.search_surface = keras.Sequential(
            [self.shared_emb], name="search_surface"
        )

      def build(self, input_shape):
        self.shared_emb.build(input_shape)
        self.chrome_surface.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.chrome_surface(x) + self.search_surface(x)

    model_source = MultiSurfaceModel(name="model")
    model_source.compile(optimizer="adam")
    model_source.build((1, 1))
    model_source.optimizer.build(model_source.trainable_variables)
    test_weights = np.ones((10, 4), dtype=np.float32) * 6.0
    model_source.shared_emb.embeddings.assign(test_weights)

    manager.save_model_variables(model_source, epoch=1)
    manager.wait_until_finished()

    class SearchOnlyModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_emb = keras.layers.Embedding(10, 4, name="text_emb")
        self.search_surface = keras.Sequential(
            [self.target_emb], name="search_surface"
        )

      def build(self, input_shape):
        self.target_emb.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.search_surface(x)

    model_target = SearchOnlyModel(name="model")
    model_target.build((1, 1))
    model_target.target_emb.embeddings.assign(
        np.zeros((10, 4), dtype=np.float32)
    )

    keras_utils.restore_keras_checkpoint(
        self.checkpoint_dir,
        model=model_target,
        epoch=1,
        restore_optimizer_vars=False,
    )

    np.testing.assert_allclose(
        model_target.target_emb.embeddings.value, test_weights
    )
    manager.close()

  def test_find_stored_path_resolves_alias(self):
    stored = {"model/a/dense/kernel"}
    shared = {"model/b/dense/kernel": "model/a/dense/kernel"}
    self.assertEqual(
        keras_utils.find_stored_path("model/b/dense/kernel", stored, shared),
        "model/a/dense/kernel",
    )
    self.assertEqual(
        keras_utils.find_stored_path("model/a/dense/kernel", stored, shared),
        "model/a/dense/kernel",
    )
    self.assertIsNone(
        keras_utils.find_stored_path("model/c/dense/kernel", stored, shared)
    )

  def test_find_stored_path_prefers_direct_match_over_alias(self):
    # "model/b/kernel" is both a stored variable and an alias key; the stored
    # variable must win.
    stored = {"model/a/kernel", "model/b/kernel"}
    shared = {"model/b/kernel": "model/a/kernel"}
    self.assertEqual(
        keras_utils.find_stored_path("model/b/kernel", stored, shared),
        "model/b/kernel",
    )

  def test_public_v3_checkpoint_helpers(self):
    model = self._save_multi_surface_dense_model()
    resolved = keras_utils.resolve_checkpoint_in_subdirs(
        self.checkpoint_dir,
        subdirs=("checkpoints/v3", "checkpoints", "v3", ""),
        require_v3=True,
    )
    self.assertIsNotNone(resolved)
    resolved_path, resolved_epoch = resolved
    self.assertEqual(resolved_epoch, 1)
    self.assertEqual(
        keras_utils.detect_checkpoint_version(resolved_path),
        keras_utils.CheckpointVersion.V3,
    )
    metadata = keras_utils.validate_v3_checkpoint(resolved_path)
    self.assertIn(keras_utils.TRAINABLE_VARIABLES_KEY, metadata)
    shared_map = keras_utils.load_v3_shared_variable_map(resolved_path)
    self.assertEqual(shared_map, keras_utils.extract_shared_variable_map(model))

  def test_detect_checkpoint_version_all_formats(self):
    v1_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(v1_dir, keras_utils.ORBAX_CHECKPOINT_DEFAULT_KEY))
    self.assertEqual(
        keras_utils.detect_checkpoint_version(v1_dir),
        keras_utils.CheckpointVersion.V1,
    )
    v2_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(v2_dir, keras_utils.STATE_CHECKPOINT_KEY))
    self.assertEqual(
        keras_utils.detect_checkpoint_version(v2_dir),
        keras_utils.CheckpointVersion.V2,
    )
    empty_dir = self.create_tempdir().full_path
    with self.assertRaisesRegex(ValueError, "Unknown checkpoint format"):
      keras_utils.detect_checkpoint_version(empty_dir)

  def test_resolve_checkpoint_in_subdirs_default_candidates_and_uri(self):
    root_dir = self.create_tempdir().full_path
    xid_dir = os.path.join(root_dir, "297942442")
    xid_ckpt_step = os.path.join(xid_dir, "checkpoints", "10")
    os.makedirs(os.path.join(xid_ckpt_step, keras_utils.STATE_CHECKPOINT_KEY))

    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)
    sibling_v3_mgr = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=os.path.join(root_dir, "v3"),
        max_to_keep=1,
        save_interval_epochs=1,
    )
    sibling_v3_mgr.save_model_variables(model, epoch=297942442)
    sibling_v3_mgr.wait_until_finished()
    sibling_v3_mgr.close()

    # Numeric run dir `<id>` resolves `<id>/checkpoints` before a valid
    # sibling `../v3/<id>` Orbax checkpoint.
    self.assertEqual(
        keras_utils.resolve_checkpoint_in_subdirs(xid_dir),
        (xid_ckpt_step, 10),
    )
    self.assertEqual(
        keras_utils._join_and_normalize_path(  # pylint: disable=protected-access
            "gs://my-bucket/model/1", "../v3/1"
        ),
        "gs://my-bucket/model/v3/1",
    )

  def test_resolve_checkpoint_in_subdirs_skips_v2_when_require_v3(self):
    root_dir = self.create_tempdir().full_path
    v2_dir = os.path.join(root_dir, "checkpoints")
    v3_dir = os.path.join(root_dir, "checkpoints", "v3")
    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    v2_mgr = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir=v2_dir, max_to_keep=1, save_interval_epochs=1
    )
    v2_mgr.save_model_variables(model, epoch=2)
    v2_mgr.wait_until_finished()
    v2_mgr.close()

    self.assertIsNone(
        keras_utils.resolve_checkpoint_in_subdirs(
            root_dir,
            subdirs=("checkpoints",),
            require_v3=True,
        )
    )

    v3_mgr = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=v3_dir, max_to_keep=2, save_interval_epochs=1
    )
    v3_mgr.save_model_variables(model, epoch=2)
    v3_mgr.save_model_variables(model, epoch=3)
    v3_mgr.wait_until_finished()
    v3_mgr.close()

    # Default `subdirs=None` on a V2 step dir `checkpoints/2` resolves sibling
    # `../v3/2` (`checkpoints/v3/2`).
    self.assertEqual(
        keras_utils.resolve_checkpoint_in_subdirs(os.path.join(v2_dir, "2")),
        (os.path.join(v3_dir, "2"), None),
    )

    resolved = keras_utils.resolve_checkpoint_in_subdirs(
        root_dir,
        subdirs=("checkpoints", "checkpoints/v3"),
        require_v3=True,
    )
    self.assertIsNotNone(resolved)
    resolved_path, resolved_epoch = resolved
    self.assertEqual(resolved_epoch, 3)
    self.assertTrue(
        resolved_path.endswith(os.path.join("checkpoints", "v3", "3"))
    )

  def test_restore_v2_checkpoint_logs_deprecation_warning(self):
    root_dir = self.create_tempdir().full_path
    v2_dir = os.path.join(root_dir, "v2_checkpoints")
    v3_dir = os.path.join(root_dir, "v3_checkpoints")
    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    v2_mgr = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir=v2_dir, max_to_keep=1, save_interval_epochs=1
    )
    v2_mgr.save_model_variables(model, epoch=1)
    v2_mgr.wait_until_finished()

    v3_mgr = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=v3_dir, max_to_keep=1, save_interval_epochs=1
    )
    v3_mgr.save_model_variables(model, epoch=1)
    v3_mgr.wait_until_finished()
    v3_mgr.close()

    # Pure format detection must not emit deprecation warnings.
    with self.assertNoLogs(logger="absl", level="WARNING"):
      version = keras_utils.detect_checkpoint_version(os.path.join(v2_dir, "1"))
    self.assertEqual(version, keras_utils.CheckpointVersion.V2)

    # Restoring V2 via restore_keras_checkpoint emits a generic RecML warning
    # and frees existing variable buffers before loading.
    old_kernel_value = model.layers[0].kernel.value
    with self.assertLogs(logger="absl", level="WARNING") as v2_log:
      keras_utils.restore_keras_checkpoint(
          v2_dir, model=model, allow_legacy_v2=True
      )
    self.assertTrue(old_kernel_value.is_deleted())
    self.assertRegex(
        "\n".join(v2_log.output), r"Orbax V2.*deprecated.*Orbax V3"
    )

    # Restoring V2 via KerasOrbaxCheckpointManagerV2 also emits the warning.
    with self.assertLogs(logger="absl", level="WARNING") as mgr_log:
      v2_mgr.restore_model_variables(model, epoch=1)
    v2_mgr.close()
    self.assertRegex(
        "\n".join(mgr_log.output), r"Orbax V2.*deprecated.*Orbax V3"
    )

    # Restoring V3 does not emit a V2 deprecation warning.
    with self.assertLogs(logger="absl", level="INFO") as v3_log:
      keras_utils.restore_keras_checkpoint(v3_dir, model=model)
    self.assertNotRegex("\n".join(v3_log.output), r"Orbax V2|deprecated")

  def test_restore_v2_weights_raises_on_structure_mismatch(self):
    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.build((1, 1))
    variables = {"trainable_variables": list(model.trainable_variables)}
    # Same total leaf count (2) as `variables`, but mismatched tree structure.
    mismatched_state = {
        "trainable_variables": [jnp.zeros((1, 1))],
        "extra": [jnp.zeros((1,))],
    }
    with mock.patch.object(
        keras_utils,
        "_restore_state_pytree",
        autospec=True,
        return_value=mismatched_state,
    ) as mock_restore:
      with self.assertRaisesRegex(ValueError, "dictionary key mismatch"):
        keras_utils._restore_v2_weights(
            "/unused/v2/ckpt",
            variables,
            abstract_state={},
        )
    mock_restore.assert_called_once()

  def test_restore_v2_checkpoint_requires_bypass_flag(self):
    v2_dir = os.path.join(self.create_tempdir().full_path, "checkpoints")
    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)
    model.layers[0].kernel.assign(np.array([[3.5]], dtype=np.float32))

    v2_mgr = keras_utils.KerasOrbaxCheckpointManagerV2(
        checkpoint_dir=v2_dir, max_to_keep=1, save_interval_epochs=1
    )
    v2_mgr.save_model_variables(model, epoch=1)
    v2_mgr.wait_until_finished()
    v2_mgr.close()

    target = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    target.compile(optimizer="sgd")
    target.build((1, 1))
    target.optimizer.build(target.trainable_variables)

    # Legacy V2 restores are rejected by default without the bypass flag.
    self.assertFalse(keras_utils.is_legacy_v2_checkpoints_allowed())
    with self.assertRaisesRegex(
        keras_utils.LegacyV2CheckpointError,
        "allow_legacy_v2_checkpoints.*allow_legacy_v2=True",
    ):
      keras_utils.restore_keras_checkpoint(v2_dir, model=target, epoch=1)

    with (
        mock.patch.object(
            keras.utils, "deserialize_keras_object", autospec=True
        ) as mock_deserialize,
        self.assertRaisesRegex(
            keras_utils.LegacyV2CheckpointError,
            "allow_legacy_v2_checkpoints",
        ),
    ):
      keras_utils.restore_keras_checkpoint(v2_dir, model=None, epoch=1)
    mock_deserialize.assert_not_called()

    with mock.patch.object(
        keras_utils.flags.FlagValues,
        "is_parsed",
        autospec=True,
        return_value=False,
    ):
      self.assertFalse(keras_utils.is_legacy_v2_checkpoints_allowed())
      with self.assertRaisesRegex(
          keras_utils.LegacyV2CheckpointError, "allow_legacy_v2_checkpoints"
      ):
        keras_utils.restore_keras_checkpoint(v2_dir, model=target, epoch=1)
      with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
        self.assertTrue(keras_utils.is_legacy_v2_checkpoints_allowed())

    keras_utils.restore_keras_checkpoint(
        v2_dir, model=target, epoch=1, allow_legacy_v2=True
    )
    np.testing.assert_allclose(
        target.layers[0].kernel.numpy(), np.array([[3.5]], dtype=np.float32)
    )

    target.layers[0].kernel.assign(np.array([[0.0]], dtype=np.float32))
    with flagsaver.flagsaver(allow_legacy_v2_checkpoints=True):
      keras_utils.restore_keras_checkpoint(v2_dir, model=target, epoch=1)
    np.testing.assert_allclose(
        target.layers[0].kernel.numpy(), np.array([[3.5]], dtype=np.float32)
    )

  def test_restore_v3_checkpoint_missing_shared_variable_map_fails(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential(
        [keras.layers.Dense(1, name="dense")], name="model"
    )
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    # The map is written even for models without shared variables...
    map_path = os.path.join(
        self.checkpoint_dir, "1", keras_utils.SHARED_VARIABLE_MAP_KEY
    )
    self.assertTrue(os.path.exists(map_path))
    # ...and a V3 checkpoint without it is rejected as incomplete.
    shutil.rmtree(map_path)

    with self.assertRaisesRegex(
        ValueError,
        r"missing required checkpoint item\(s\): \['shared_variable_map'\]",
    ):
      keras_utils.restore_keras_checkpoint(
          self.checkpoint_dir,
          model=model,
          epoch=1,
          restore_optimizer_vars=False,
      )
    manager.close()

  def test_restore_partial_checkpoint_missing_variable_fails(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )
    model = keras.Sequential([keras.layers.Dense(1, name="dense")])
    model.compile(optimizer="sgd")
    model.build((1, 1))
    model.optimizer.build(model.trainable_variables)

    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()

    dummy_var = keras.Variable(
        np.zeros((1, 1), dtype=np.float32), name="missing"
    )
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            "non_existent_path/kernel": dummy_var
        }
    }

    with self.assertRaisesRegex(
        ValueError, "Failed to restore variables for key trainable_variables"
    ):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir, partial_vars, epoch=1
      )
    manager.close()

  def test_restore_partial_checkpoint_multi_variable_layer(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceDenseModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_dense = keras.layers.Dense(2, name="shared_dense")
        self.chrome_surface = keras.Sequential(
            [self.shared_dense], name="chrome_surface"
        )
        self.search_surface = keras.Sequential(
            [self.shared_dense], name="search_surface"
        )

      def build(self, input_shape):
        self.shared_dense.build(input_shape)
        self.chrome_surface.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.chrome_surface(x) + self.search_surface(x)

    model_source = MultiSurfaceDenseModel(name="model")
    model_source.compile(optimizer="adam")
    model_source.build((1, 2))
    model_source.optimizer.build(model_source.trainable_variables)
    test_kernel = np.ones((2, 2), dtype=np.float32) * 4.2
    test_bias = np.ones((2,), dtype=np.float32) * 1.8
    model_source.shared_dense.kernel.assign(test_kernel)
    model_source.shared_dense.bias.assign(test_bias)

    manager.save_model_variables(model_source, epoch=1)
    manager.wait_until_finished()

    class SearchOnlyDenseModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_dense = keras.layers.Dense(2, name="shared_dense")
        self.search_surface = keras.Sequential(
            [self.target_dense], name="search_surface"
        )

      def build(self, input_shape):
        self.target_dense.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.search_surface(x)

    model_target = SearchOnlyDenseModel(name="model")
    model_target.build((1, 2))
    model_target.target_dense.kernel.assign(
        np.zeros((2, 2), dtype=np.float32)
    )
    model_target.target_dense.bias.assign(np.zeros((2,), dtype=np.float32))

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            model_target.target_dense.kernel.path: (
                model_target.target_dense.kernel
            ),
            model_target.target_dense.bias.path: (
                model_target.target_dense.bias
            ),
        }
    }

    restored_state = keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir, partial_vars, epoch=1
    )

    for key, var_dict in partial_vars.items():
      for path, var in var_dict.items():
        var.assign(restored_state[key][path])

    np.testing.assert_allclose(
        model_target.target_dense.kernel.value, test_kernel
    )
    np.testing.assert_allclose(
        model_target.target_dense.bias.value, test_bias
    )
    manager.close()

  def test_extract_shared_variable_map_variable_level_sharing(self):
    source_emb = keras.layers.Embedding(10, 4, name="text_emb")
    source_emb.build((1,))

    class Tower(keras.layers.Layer):

      def __init__(self, table, **kwargs):
        super().__init__(**kwargs)
        # Shares a single variable, not a layer, under a different attribute.
        self.token_table = table

      def call(self, x):
        return x

    model = keras.Sequential(
        [source_emb, Tower(source_emb.embeddings, name="tower")],
        name="my_model",
    )
    model.build((1, 1))

    shared_var_map = keras_utils.extract_shared_variable_map(model)
    # The alias uses the variable's own name, not the attribute name.
    self.assertEqual(
        shared_var_map["my_model/tower/embeddings"], source_emb.embeddings.path
    )
    self.assertNotIn("my_model/tower/token_table", shared_var_map)

  def test_extract_shared_variable_map_alias_collision_raises(self):
    dense_a = keras.layers.Dense(2, name="dense_a")
    dense_b = keras.layers.Dense(2, name="dense_b")
    dense_a.build((1, 2))
    dense_b.build((1, 2))

    class Tower(keras.layers.Layer):

      def __init__(self, kernel_a, kernel_b, **kwargs):
        super().__init__(**kwargs)
        self.kernel_a = kernel_a
        self.kernel_b = kernel_b

      def call(self, x):
        return x

    model = keras.Sequential(
        [dense_a, dense_b, Tower(dense_a.kernel, dense_b.kernel, name="tower")],
        name="my_model",
    )
    model.build((1, 2))

    with self.assertRaisesRegex(ValueError, "both map to alias path"):
      keras_utils.extract_shared_variable_map(model)

  def test_map_prefix(self):
    prefix_map = {
        "model/new": "model/old",
        "model/new/tower": "model/other/tower",
    }
    # Longest prefix wins.
    self.assertEqual(
        keras_utils._map_prefix("model/new/tower/dense/kernel", prefix_map),
        ("model/new/tower", "model/other/tower/dense/kernel"),
    )
    self.assertEqual(
        keras_utils._map_prefix("model/new/head/kernel", prefix_map),
        ("model/new", "model/old/head/kernel"),
    )
    # Matches whole path segments only.
    self.assertIsNone(
        keras_utils._map_prefix("model/new_2/head/kernel", prefix_map)
    )

  def _save_multi_surface_dense_model(self):
    """Saves a model whose surfaces share one Dense layer."""
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class MultiSurfaceDenseModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_dense = keras.layers.Dense(2, name="shared_dense")
        self.chrome_surface = keras.Sequential(
            [self.shared_dense], name="chrome_surface"
        )
        self.search_surface = keras.Sequential(
            [self.shared_dense], name="search_surface"
        )

      def build(self, input_shape):
        self.shared_dense.build(input_shape)
        self.chrome_surface.build(input_shape)
        self.search_surface.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.chrome_surface(x) + self.search_surface(x)

    model = MultiSurfaceDenseModel(name="model")
    model.compile(optimizer="adam")
    model.build((1, 2))
    model.optimizer.build(model.trainable_variables)
    model.shared_dense.kernel.assign(np.full((2, 2), 4.2, dtype=np.float32))
    model.shared_dense.bias.assign(np.full((2,), 1.8, dtype=np.float32))
    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()
    manager.close()
    return model

  def _build_new_surface_model(self):
    """Builds a target model with an independent, differently named layer."""
    model = keras.Sequential(
        [
            keras.Sequential(
                [keras.layers.Dense(2, name="new_dense")], name="new_surface"
            )
        ],
        name="model",
    )
    model.build((1, 2))
    return model

  def test_restore_partial_checkpoint_with_prefix_map(self):
    source = self._save_multi_surface_dense_model()
    shared_var_map = keras_utils.extract_shared_variable_map(source)
    # The search surface's kernel is an alias; restoring through it also
    # exercises shared variable resolution.
    search_alias = next(
        p
        for p in shared_var_map
        if "search_surface" in p and p.endswith("kernel")
    )
    source_prefix = search_alias.removesuffix("/kernel")

    target = self._build_new_surface_model()
    target_dense = target.layers[0].layers[0]
    target_prefix = target_dense.kernel.path.removesuffix("/kernel")
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            target_dense.kernel.path: target_dense.kernel,
            target_dense.bias.path: target_dense.bias,
        }
    }

    keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir,
        partial_vars,
        epoch=1,
        prefix_map={target_prefix: source_prefix},
    )

    np.testing.assert_allclose(target_dense.kernel.value, np.full((2, 2), 4.2))
    np.testing.assert_allclose(target_dense.bias.value, np.full((2,), 1.8))

  def test_restore_partial_checkpoint_prefix_map_missing_source_fails(self):
    self._save_multi_surface_dense_model()
    target = self._build_new_surface_model()
    target_dense = target.layers[0].layers[0]
    target_prefix = target_dense.kernel.path.removesuffix("/kernel")
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            target_dense.kernel.path: target_dense.kernel,
        }
    }

    with self.assertRaisesRegex(ValueError, "Missing paths in checkpoint"):
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir,
          partial_vars,
          epoch=1,
          prefix_map={target_prefix: "model/no_such_surface"},
      )

  def test_restore_partial_checkpoint_prefix_map_unused_prefix_warns(self):
    self._save_multi_surface_dense_model()
    target = self._build_new_surface_model()
    target_dense = target.layers[0].layers[0]
    target_prefix = target_dense.kernel.path.removesuffix("/kernel")
    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            target_dense.kernel.path: target_dense.kernel,
            target_dense.bias.path: target_dense.bias,
        }
    }

    with mock.patch.object(keras_utils.logging, "warning") as mock_warning:
      keras_utils.restore_partial_checkpoint(
          self.checkpoint_dir,
          partial_vars,
          epoch=1,
          prefix_map={
              target_prefix: "model/chrome_surface/shared_dense",
              "model/typo_surface": "model/chrome_surface",
          },
      )
      mock_warning.assert_called()
      warning_found = False
      for call in mock_warning.call_args_list:
        for arg in call[0]:
          if "matched no target variables" in str(arg):
            warning_found = True
            break
      self.assertTrue(warning_found)

    np.testing.assert_allclose(target_dense.kernel.value, np.full((2, 2), 4.2))
    np.testing.assert_allclose(target_dense.bias.value, np.full((2,), 1.8))

  def test_restore_partial_checkpoint_prefix_map_precedence(self):
    manager = keras_utils.KerasOrbaxCheckpointManagerV3(
        checkpoint_dir=self.checkpoint_dir,
        max_to_keep=1,
        save_interval_epochs=1,
    )

    class TwoSurfaceModel(keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.surface_a = keras.Sequential(
            [keras.layers.Dense(2, name="dense")], name="surface_a"
        )
        self.surface_b = keras.Sequential(
            [keras.layers.Dense(2, name="dense")], name="surface_b"
        )

      @property
      def dense_a(self):
        return self.surface_a.layers[0]

      @property
      def dense_b(self):
        return self.surface_b.layers[0]

      def build(self, input_shape):
        self.surface_a.build(input_shape)
        self.surface_b.build(input_shape)
        super().build(input_shape)

      def call(self, x):
        return self.surface_a(x) + self.surface_b(x)

    model = TwoSurfaceModel(name="model")
    model.compile(optimizer="adam")
    model.build((1, 2))
    model.optimizer.build(model.trainable_variables)
    model.dense_a.kernel.assign(np.full((2, 2), 1.0, dtype=np.float32))
    model.dense_a.bias.assign(np.full((2,), 1.0, dtype=np.float32))
    model.dense_b.kernel.assign(np.full((2, 2), 9.0, dtype=np.float32))
    model.dense_b.bias.assign(np.full((2,), 9.0, dtype=np.float32))
    manager.save_model_variables(model, epoch=1)
    manager.wait_until_finished()
    manager.close()

    target = TwoSurfaceModel(name="model")
    target.build((1, 2))
    target.dense_a.kernel.assign(np.zeros((2, 2), dtype=np.float32))
    target.dense_a.bias.assign(np.zeros((2,), dtype=np.float32))

    partial_vars = {
        keras_utils.TRAINABLE_VARIABLES_KEY: {
            target.dense_a.kernel.path: target.dense_a.kernel,
            target.dense_a.bias.path: target.dense_a.bias,
        }
    }

    # Remap surface_a -> surface_b via prefix_map, but override bias via
    # transforms.
    explicit_bias_transform = ocp.transform_utils.Transform(
        original_key="trainable_variables/model/surface_a/dense/bias"
    )

    keras_utils.restore_partial_checkpoint(
        self.checkpoint_dir,
        partial_vars,
        epoch=1,
        prefix_map={"model/surface_a": "model/surface_b"},
        transforms={target.dense_a.bias.path: explicit_bias_transform},
    )

    # Kernel was remapped to surface_b (value 9.0) even though surface_a
    # exists in checkpoint (value 1.0).
    np.testing.assert_allclose(
        target.dense_a.kernel.value, np.full((2, 2), 9.0, dtype=np.float32)
    )
    # Bias explicit transform took precedence over prefix_map, restoring
    # surface_a (value 1.0).
    np.testing.assert_allclose(
        target.dense_a.bias.value, np.full((2,), 1.0, dtype=np.float32)
    )


_SEQ_LEN_KEY = "labels/count_seq_len"
# With 4 devices, a global batch of 8 and 2 steps/sec, each device processes 4
# examples/sec. This keeps the expected values exact.
_GLOBAL_BATCH_SIZE = 8
_PADDED_SEQ_LEN = 1024
_DEVICE_COUNT = 4


def _throughput_callback(
    callback_cls,
    *,
    global_batch_size: int = _GLOBAL_BATCH_SIZE,
    padded_seq_len: int = _PADDED_SEQ_LEN,
    valid_seq_len_key: str = _SEQ_LEN_KEY,
    device_count: int | None = _DEVICE_COUNT,
    examples_per_row: int = 1,
    examples_per_step_key: str | None = None,
    valid_seq_len_per_row: bool = False,
):
  return callback_cls(
      global_batch_size=global_batch_size,
      padded_seq_len=padded_seq_len,
      valid_seq_len_key=valid_seq_len_key,
      device_count=device_count,
      examples_per_row=examples_per_row,
      examples_per_step_key=examples_per_step_key,
      valid_seq_len_per_row=valid_seq_len_per_row,
  )


def _run_train_epoch(callback, logs, *, steps=10, seconds=5.0):
  """Runs the hooks of one training epoch that takes `seconds`."""
  with mock.patch.object(keras_utils.time, "time", side_effect=[0.0]):
    callback.on_epoch_begin(0)
  for batch in range(steps):
    callback.on_train_batch_end(batch)
  with mock.patch.object(keras_utils.time, "time", side_effect=[seconds]):
    callback.on_epoch_end(0, logs)


def _run_eval_pass(callback, logs, *, steps=10, seconds=5.0):
  """Runs the hooks of one evaluation pass that takes `seconds`."""
  with mock.patch.object(keras_utils.time, "time", side_effect=[0.0]):
    callback.on_test_begin()
  for batch in range(steps):
    callback.on_test_batch_end(batch)
  with mock.patch.object(keras_utils.time, "time", side_effect=[seconds]):
    callback.on_test_end(logs)


class MetricsCallbackTest(absltest.TestCase):

  def test_record_adds_metric_to_logs_and_latest_metrics(self):
    callback = keras_utils.MetricsCallback()
    logs = {"loss": 1.0}

    callback._record(logs, "custom/metric", 3.0)

    self.assertEqual(logs, {"loss": 1.0, "custom/metric": 3.0})
    self.assertEqual(callback.latest_metrics, {"custom/metric": 3.0})

  def test_record_without_logs_only_saves_latest_metrics(self):
    # Subclass hooks receive `logs=None` by default, e.g. when a test or a
    # custom loop calls them directly.
    callback = keras_utils.MetricsCallback()

    callback._record(None, "custom/metric", 3.0)

    self.assertEqual(callback.latest_metrics, {"custom/metric": 3.0})

  def test_latest_metrics_returns_a_copy(self):
    callback = keras_utils.MetricsCallback()
    callback._record(None, "custom/metric", 3.0)

    callback.latest_metrics["custom/metric"] = 0.0

    self.assertEqual(callback.latest_metrics, {"custom/metric": 3.0})


class TrainThroughputCallbackTest(absltest.TestCase):

  def test_reports_expected_values(self):
    # 10 steps in 5s = 2 steps/sec. 8 examples/step / 4 devices = 4 examples
    # per second per device. 4 * 512 valid tokens = 2048, i.e. 2.048k.
    logs = {_SEQ_LEN_KEY: 512.0}
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    _run_train_epoch(callback, logs)

    self.assertAlmostEqual(logs["throughput/examples_per_sec_per_device"], 4.0)
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 2.048
    )
    self.assertAlmostEqual(
        logs["throughput/k_tokens_per_sec_per_device"], 4.096
    )
    self.assertAlmostEqual(logs["throughput/packing_efficiency_pct"], 50.0)
    self.assertEqual(
        callback.latest_metrics,
        {k: v for k, v in logs.items() if k.startswith("throughput/")},
    )

  def test_reports_expected_values_for_packed_rows(self):
    # 8 packed rows/step * 16 examples/row = 128 examples/step across 4 devices.
    # 10 steps in 5s = 2 steps/sec => 4 rows/sec/device, 64 examples/sec/device.
    # Mean valid tokens per example = 256 => 4096 valid tokens/row out of 8192
    # padded tokens/row (50% packing efficiency).
    logs = {_SEQ_LEN_KEY: 256.0}
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback,
        global_batch_size=8,
        padded_seq_len=8192,
        device_count=4,
        examples_per_row=16,
    )

    _run_train_epoch(callback, logs)

    self.assertAlmostEqual(logs["throughput/examples_per_sec_per_device"], 64.0)
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 16.384
    )
    self.assertAlmostEqual(
        logs["throughput/k_tokens_per_sec_per_device"], 32.768
    )
    self.assertAlmostEqual(logs["throughput/packing_efficiency_pct"], 50.0)

  def test_examples_per_step_key_overrides_examples_per_row(self):
    # Dynamic packer places 96 examples/step (out of 8 * 16 = 128 offered).
    # 10 steps in 5s across 4 devices => 48 examples/sec/device and 4 rows/sec
    # per device. 96 * 256 = 24576 valid tokens/step = 3072 valid tokens/row out
    # of 6144 padded tokens/row (50% packing efficiency).
    logs = {_SEQ_LEN_KEY: 256.0, "packing/examples_per_step": 96.0}
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback,
        global_batch_size=8,
        padded_seq_len=6144,
        device_count=4,
        examples_per_row=16,
        examples_per_step_key="packing/examples_per_step",
    )

    _run_train_epoch(callback, logs)

    self.assertAlmostEqual(logs["throughput/examples_per_sec_per_device"], 48.0)
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 12.288
    )
    self.assertAlmostEqual(
        logs["throughput/k_tokens_per_sec_per_device"], 24.576
    )
    self.assertAlmostEqual(logs["throughput/packing_efficiency_pct"], 50.0)

  def test_is_async_safe(self):
    # Otherwise Keras runs all batch callbacks synchronously on the main thread
    # and converts the step logs to Python floats on every step.
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    self.assertTrue(callback.async_safe)

  def test_does_not_require_batch_logs(self):
    # Otherwise `ZeroSyncCallbackList` (`skip_batch_logs=True`) converts the
    # step logs to Python floats on every step during training.
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    self.assertFalse(callback.requires_batch_logs)

  def test_valid_seq_len_per_row_with_dynamic_examples_per_step(self):
    # 8 packed rows/step of length 24 across 4 devices, 10 steps in 5s =
    # 4 rows/sec/device. Dynamic packing placed 28 examples/step (14 examples/
    # sec/device) while filling 100% of each row (24 valid tokens/row).
    logs = {
        "packing/row_seq_len": 24.0,
        "packing/users_placed": 28.0,
    }
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback,
        global_batch_size=8,
        padded_seq_len=24,
        valid_seq_len_key="packing/row_seq_len",
        device_count=4,
        examples_per_row=4,
        examples_per_step_key="packing/users_placed",
        valid_seq_len_per_row=True,
    )

    _run_train_epoch(callback, logs)

    self.assertAlmostEqual(logs["throughput/examples_per_sec_per_device"], 14.0)
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 0.096
    )
    self.assertAlmostEqual(
        logs["throughput/k_tokens_per_sec_per_device"], 0.096
    )
    self.assertAlmostEqual(logs["throughput/packing_efficiency_pct"], 100.0)

  def test_valid_seq_len_per_row_skips_out_of_range_values(self):
    logs = {"packing/row_seq_len": 48.0}
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback,
        global_batch_size=8,
        padded_seq_len=24,
        valid_seq_len_key="packing/row_seq_len",
        device_count=4,
        valid_seq_len_per_row=True,
    )

    with self.assertLogs(level="ERROR") as log:
      _run_train_epoch(callback, logs)

    self.assertIn("per-row mean", log.output[0])
    self.assertEmpty(callback.latest_metrics)

  def test_step_count_comes_from_keras_end_step(self):
    # One batch end with end step 99 means that 100 steps completed. This is
    # what happens when `steps_per_execution` is more than one.
    logs = {_SEQ_LEN_KEY: 512.0}
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    with mock.patch.object(keras_utils.time, "time", side_effect=[0.0]):
      callback.on_epoch_begin(0)
    callback.on_train_batch_end(99)
    with mock.patch.object(keras_utils.time, "time", side_effect=[10.0]):
      callback.on_epoch_end(0, logs)

    # 10 steps/sec => 20 examples/sec/device * 512 tokens.
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 10.24
    )

  def test_uses_params_steps_when_no_batch_hook_fires(self):
    logs = {_SEQ_LEN_KEY: 512.0}
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)
    callback.set_params({"steps": 10})

    _run_train_epoch(callback, logs, steps=0)

    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 2.048
    )

  def test_out_of_order_batch_hooks_and_early_stop_override_params_steps(self):
    # Async batch hooks can finish out of order, and an epoch can stop before
    # `params["steps"]`. The max end step observed must win over both earlier
    # batch indices and `params["steps"]`.
    logs = {_SEQ_LEN_KEY: 512.0}
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)
    callback.set_params({"steps": 20})

    with mock.patch.object(keras_utils.time, "time", side_effect=[0.0]):
      callback.on_epoch_begin(0)
    callback.on_train_batch_end(9)
    callback.on_train_batch_end(8)
    with mock.patch.object(keras_utils.time, "time", side_effect=[5.0]):
      callback.on_epoch_end(0, logs)

    # 10 steps (not 9 or 20) in 5s => 2.048k valid tokens/sec/device.
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 2.048
    )

  def test_rejects_in_fit_validation(self):
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)
    callback.on_epoch_begin(0)

    with self.assertRaisesRegex(ValueError, "does not support in-fit"):
      callback.on_test_begin()

  def test_step_count_does_not_leak_into_next_epoch(self):
    # The second epoch has no batch hooks and no `params["steps"]`, so it has
    # no step rate. A step count left over from the first epoch would make it
    # report tokens/sec anyway.
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)
    _run_train_epoch(callback, {_SEQ_LEN_KEY: 512.0}, steps=10)
    second = {_SEQ_LEN_KEY: 256.0}

    with self.assertLogs(level="WARNING") as log:
      _run_train_epoch(callback, second, steps=0)

    self.assertIn("no step rate", log.output[0])
    self.assertEqual(
        second, {_SEQ_LEN_KEY: 256.0, "throughput/packing_efficiency_pct": 25.0}
    )
    self.assertEqual(
        callback.latest_metrics, {"throughput/packing_efficiency_pct": 25.0}
    )

  def test_latest_metrics_do_not_leak_into_next_epoch(self):
    # The second epoch has no sequence length, so it reports nothing. Metrics
    # of the first epoch must not stay in `latest_metrics`, or `KerasTrainer`
    # would write them again for the second window.
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)
    _run_train_epoch(callback, {_SEQ_LEN_KEY: 512.0})
    self.assertLen(callback.latest_metrics, 4)
    second = {"loss": 1.0}

    with self.assertLogs(level="WARNING") as log:
      _run_train_epoch(callback, second)

    self.assertIn(f"{_SEQ_LEN_KEY} is not in logs", log.output[0])
    self.assertEqual(second, {"loss": 1.0})
    self.assertEmpty(callback.latest_metrics)

  def test_ignores_val_prefixed_keys(self):
    logs = {f"val_{_SEQ_LEN_KEY}": 512.0}

    _run_train_epoch(
        _throughput_callback(keras_utils.TrainThroughputCallback), logs
    )

    self.assertEqual(logs, {f"val_{_SEQ_LEN_KEY}": 512.0})


class EvalThroughputCallbackTest(absltest.TestCase):

  def test_reports_unprefixed_keys_in_latest_metrics(self):
    # `KerasTrainer` adds the `val_` prefix, so the names are the same as in
    # training.
    callback = _throughput_callback(keras_utils.EvalThroughputCallback)

    _run_eval_pass(callback, {_SEQ_LEN_KEY: 256.0})

    self.assertIsInstance(callback, keras_utils.MetricsCallback)
    self.assertEqual(
        set(callback.latest_metrics),
        {
            "throughput/examples_per_sec_per_device",
            "throughput/k_valid_tokens_per_sec_per_device",
            "throughput/k_tokens_per_sec_per_device",
            "throughput/packing_efficiency_pct",
        },
    )
    self.assertAlmostEqual(
        callback.latest_metrics["throughput/examples_per_sec_per_device"],
        4.0,
    )
    self.assertAlmostEqual(
        callback.latest_metrics["throughput/k_valid_tokens_per_sec_per_device"],
        1.024,
    )
    self.assertAlmostEqual(
        callback.latest_metrics["throughput/packing_efficiency_pct"], 25.0
    )

  def test_ignores_training_hooks(self):
    logs = {_SEQ_LEN_KEY: 256.0}
    callback = _throughput_callback(keras_utils.EvalThroughputCallback)

    callback.on_epoch_begin(0)
    callback.on_epoch_end(0, logs)

    self.assertEqual(logs, {_SEQ_LEN_KEY: 256.0})
    self.assertEmpty(callback.latest_metrics)

  def test_uses_its_own_batch_size(self):
    small = _throughput_callback(keras_utils.EvalThroughputCallback)
    large = _throughput_callback(
        keras_utils.EvalThroughputCallback,
        global_batch_size=2 * _GLOBAL_BATCH_SIZE,
    )

    _run_eval_pass(small, {_SEQ_LEN_KEY: 256.0})
    _run_eval_pass(large, {_SEQ_LEN_KEY: 256.0})

    key = "throughput/k_valid_tokens_per_sec_per_device"
    self.assertAlmostEqual(
        large.latest_metrics[key], 2 * small.latest_metrics[key]
    )


class ThroughputCallbackEdgeCaseTest(absltest.TestCase):

  def test_missing_seq_len_leaves_logs_untouched(self):
    logs = {"loss": 1.0}
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    with self.assertLogs(level="WARNING") as log:
      _run_train_epoch(callback, logs)
      _run_train_epoch(callback, logs)

    # Warn only once per callback instance so tasks without the metric do not
    # spam the logs on every epoch.
    self.assertLen(log.output, 1)
    self.assertIn(f"{_SEQ_LEN_KEY} is not in logs", log.output[0])
    self.assertEqual(logs, {"loss": 1.0})
    self.assertEmpty(callback.latest_metrics)

  def test_none_logs_warns_and_reports_nothing(self):
    callback = _throughput_callback(keras_utils.TrainThroughputCallback)

    with self.assertLogs(level="WARNING") as log:
      _run_train_epoch(callback, None)

    self.assertIn(
        f"TrainThroughputCallback: {_SEQ_LEN_KEY} is not in logs",
        log.output[0],
    )
    self.assertEmpty(callback.latest_metrics)

  def test_packing_efficiency_without_a_step_rate(self):
    logs = {_SEQ_LEN_KEY: 512.0}

    _run_train_epoch(
        _throughput_callback(keras_utils.TrainThroughputCallback),
        logs,
        steps=0,
    )

    self.assertAlmostEqual(logs["throughput/packing_efficiency_pct"], 50.0)
    self.assertNotIn("throughput/examples_per_sec_per_device", logs)
    self.assertNotIn("throughput/k_valid_tokens_per_sec_per_device", logs)
    self.assertNotIn("throughput/k_tokens_per_sec_per_device", logs)

  def test_zero_elapsed_time_skips_tokens_per_sec(self):
    logs = {_SEQ_LEN_KEY: 512.0}

    _run_train_epoch(
        _throughput_callback(keras_utils.TrainThroughputCallback),
        logs,
        seconds=0.0,
    )

    self.assertIn("throughput/packing_efficiency_pct", logs)
    self.assertNotIn("throughput/k_valid_tokens_per_sec_per_device", logs)

  def test_out_of_range_seq_len_is_skipped_not_raised(self):
    # A per-batch sum instead of a per-example mean. The job must not stop.
    logs = {_SEQ_LEN_KEY: _PADDED_SEQ_LEN * 8.0}

    with self.assertLogs(level="ERROR") as log:
      _run_train_epoch(
          _throughput_callback(keras_utils.TrainThroughputCallback), logs
      )

    self.assertEqual(logs, {_SEQ_LEN_KEY: _PADDED_SEQ_LEN * 8.0})
    self.assertIn("per-batch sum", log.output[0])

  def test_rejects_non_positive_arguments(self):
    with self.assertRaisesRegex(ValueError, "device_count"):
      _throughput_callback(keras_utils.TrainThroughputCallback, device_count=0)
    with self.assertRaisesRegex(ValueError, "global_batch_size"):
      _throughput_callback(
          keras_utils.TrainThroughputCallback, global_batch_size=0
      )
    with self.assertRaisesRegex(ValueError, "padded_seq_len"):
      _throughput_callback(
          keras_utils.TrainThroughputCallback, padded_seq_len=0
      )
    with self.assertRaisesRegex(ValueError, "examples_per_row"):
      _throughput_callback(
          keras_utils.TrainThroughputCallback, examples_per_row=0
      )

  def test_non_positive_examples_per_step_key_is_skipped_not_raised(self):
    logs = {_SEQ_LEN_KEY: 512.0, "packing/examples_per_step": 0.0}
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback,
        examples_per_step_key="packing/examples_per_step",
    )

    with self.assertLogs(level="ERROR") as log:
      _run_train_epoch(callback, logs)

    self.assertNotIn("throughput/examples_per_sec_per_device", logs)
    self.assertIn("must be positive", log.output[0])

  def test_reads_device_count_from_jax(self):
    logs = {_SEQ_LEN_KEY: 512.0}
    callback = _throughput_callback(
        keras_utils.TrainThroughputCallback, device_count=None
    )

    with mock.patch.object(keras_utils.jax, "device_count", return_value=2):
      _run_train_epoch(callback, logs)

    # Half the devices of the default, so twice the per-device rate.
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 4.096
    )

  def test_casts_scalar_values_to_float(self):
    logs = {_SEQ_LEN_KEY: np.float32(512.0)}

    _run_train_epoch(
        _throughput_callback(keras_utils.TrainThroughputCallback), logs
    )

    self.assertIsInstance(logs["throughput/packing_efficiency_pct"], float)
    self.assertAlmostEqual(
        logs["throughput/k_valid_tokens_per_sec_per_device"], 2.048
    )


if __name__ == "__main__":
  absltest.main()
