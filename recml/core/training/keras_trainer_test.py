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
"""Tests for Jax training library."""

import functools
import gc
import importlib
import json
import os
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import keras
from recml.core.training import core
from recml.core.training import keras_trainer
from recml.core.utils import keras_utils
import tensorflow as tf


class _KerasTask(keras_trainer.KerasTask):

  def create_dataset(
      self, training: bool, eval_name: str | None = None
  ) -> tf.data.Dataset:
    if eval_name:
      self.last_eval_name = eval_name

    def _map_fn(x: int):
      return (tf.cast(x, tf.float32), 0.1 * tf.cast(x, tf.float32) + 3)

    return tf.data.Dataset.range(1000).map(_map_fn).batch(2)

  def create_model(self) -> keras.Model:
    inputs = keras.Input(shape=(1,), dtype=tf.float32)
    outputs = keras.layers.Dense(
        1, kernel_initializer=keras.initializers.constant(-1.0)
    )(inputs)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adagrad(0.1),
        loss=keras.losses.MeanSquaredError(),
    )
    return model


class _EvalOverrideKerasTask(_KerasTask):
  """Overrides `create_model_for_eval` over a `create_model` with no kwargs."""

  def create_model_for_eval(self, **kwargs: Any) -> keras.Model:
    self.eval_model_kwargs = kwargs
    return self.create_model(**kwargs)


class _MarkerCallback(keras_utils.MetricsCallback):
  """Reports a fixed metric at the end of each training epoch and eval pass."""

  def on_epoch_end(self, epoch, logs=None):
    self._record(logs, "custom/marker", 7.0)

  def on_test_end(self, logs=None):
    self._record(logs, "custom/marker", 7.0)


class _InitialEpochCallback(keras.callbacks.Callback):
  """Records `model._initial_epoch` at the beginning of each evaluation."""

  def __init__(self):
    super().__init__()
    self.initial_epochs = []

  def on_test_begin(self, logs=None):
    self.initial_epochs.append(self.model._initial_epoch)  # pylint: disable=protected-access


def _fake_restore_missing_first_epoch(
    checkpoint_dir: str,
    *,
    model: keras.Model,
    epoch: int,
    restore_model_epoch: bool = False,
    **_: Any,
) -> keras.Model:
  """Simulates a missing checkpoint at epoch 1 and succeeds thereafter."""
  del checkpoint_dir
  if epoch == 1:
    raise FileNotFoundError("missing")
  if restore_model_epoch:
    model._initial_epoch = epoch + 1  # pylint: disable=protected-access
  return model


def _create_multiplex_eval_trainer(
    *,
    model_dir: str,
    eval_names: tuple[str, ...],
    eval_callbacks: tuple[keras.callbacks.Callback, ...] = (),
) -> keras_trainer.KerasTrainer:
  """Creates a `KerasTrainer` configured for multiplexed continuous eval."""
  eval_trainer = keras_trainer.KerasTrainer(
      distribution=keras.distribution.DataParallel(),
      steps_per_eval=1,
      steps_per_loop=2,
      model_dir=model_dir,
      checkpoint_version="v3",
      continuous_eval_timeout=1,
      eval_callbacks=eval_callbacks,
  )
  eval_trainer.set_job_info(
      core.JobInfo(
          eval_names[0],
          core.Trainer.Mode.CONTINUOUS_EVAL,
          eval_names=eval_names,
      ).to_string()
  )
  return eval_trainer


class _PyFuncKerasTask(_KerasTask):
  """Task using an infinite `tf.data` pipeline with `tf.numpy_function`."""

  def create_dataset(
      self, training: bool, eval_name: str | None = None
  ) -> tf.data.Dataset:
    del training, eval_name

    def _transform(x):
      val = x.astype("float32")
      return val, (0.1 * val + 3.0).astype("float32")

    def _map_fn(x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
      feat, label = tf.numpy_function(_transform, [x], [tf.float32, tf.float32])
      feat.set_shape(())
      label.set_shape(())
      return feat, label

    return (
        tf.data.Dataset.range(100)
        .repeat()
        .map(_map_fn, num_parallel_calls=2)
        .batch(2)
        .prefetch(tf.data.AUTOTUNE)
    )


class _RecordWeightsCallback(keras.callbacks.Callback):
  """Records the model's kernel at the start of each evaluation."""

  def __init__(self, model: keras.Model):
    super().__init__()
    self._model = model
    self.kernels = []

  def on_test_begin(self, logs=None):
    self.kernels.append(float(self._model.layers[-1].kernel.numpy()[0, 0]))


class _KerasTaskWithEvalCallbacks(_KerasTask):

  def create_eval_callbacks(self, model: keras.Model):
    self.callback = _RecordWeightsCallback(model)
    return [self.callback]


class _TaskMetricsCallback(keras_utils.MetricsCallback):
  """Task-supplied eval callback that records a scalar metric on test end."""

  def __init__(self, events: list[str]):
    super().__init__()
    self._events = events

  def on_test_begin(self, logs=None):
    del logs
    self._events.append("task_begin")

  def on_test_end(self, logs=None):
    self._events.append("task_end")
    self._record(logs, "task_custom/score", 42.0)


class _TrainerOrderCallback(keras.callbacks.Callback):
  """Trainer-supplied eval callback (e.g. EMA) that records on_test_begin."""

  def __init__(self, events: list[str]):
    super().__init__()
    self._events = events

  def on_test_begin(self, logs=None):
    del logs
    self._events.append("trainer_begin")


class _KerasTaskWithMetricsEvalCallback(_KerasTask):

  def __init__(self, events: list[str]):
    super().__init__()
    self._events = events

  def create_eval_callbacks(self, model: keras.Model):
    del model
    return [_TaskMetricsCallback(self._events)]


class KerasTrainerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    keras.backend.clear_session()
    # Workaround to make `create_tempdir` work with pytest.
    if not flags.FLAGS.is_parsed():
      flags.FLAGS.mark_as_parsed()

  @parameterized.named_parameters(
      {"testcase_name": "train", "mode": core.Trainer.Mode.TRAIN},
      {
          "testcase_name": "train_with_callbacks",
          "mode": core.Trainer.Mode.TRAIN,
          "with_train_callbacks": True,
      },
      {"testcase_name": "eval", "mode": core.Trainer.Mode.EVAL},
      {
          "testcase_name": "train_and_eval_v3",
          "mode": core.Trainer.Mode.TRAIN_AND_EVAL,
          "checkpoint_version": "v3",
      },
      {
          "testcase_name": "train_and_eval_with_callbacks",
          "mode": core.Trainer.Mode.TRAIN_AND_EVAL,
          "with_train_callbacks": True,
      },
      {
          "testcase_name": "train_and_eval_v2",
          "mode": core.Trainer.Mode.TRAIN_AND_EVAL,
          "checkpoint_version": "v2",
      },
      {
          "testcase_name": "train_and_eval_v1",
          "mode": core.Trainer.Mode.TRAIN_AND_EVAL,
          "checkpoint_version": "v1",
      },
      {
          "testcase_name": "continuous_eval_v3",
          "mode": core.Trainer.Mode.CONTINUOUS_EVAL,
          "checkpoint_version": "v3",
      },
      {
          "testcase_name": "continuous_eval_v2",
          "mode": core.Trainer.Mode.CONTINUOUS_EVAL,
          "checkpoint_version": "v2",
      },
      {
          "testcase_name": "continuous_eval_v1",
          "mode": core.Trainer.Mode.CONTINUOUS_EVAL,
          "checkpoint_version": "v1",
      },
  )
  def test_keras_task_and_trainer(
      self,
      mode: str,
      checkpoint_version: str = "v3",
      with_train_callbacks: bool = False,
  ):
    if keras.backend.backend() == "jax":
      distribution = keras.distribution.DataParallel()
    else:
      distribution = None
      if mode == core.Trainer.Mode.CONTINUOUS_EVAL:
        self.skipTest("Continuous eval is only supported on the Jax backend.")

    trainer = keras_trainer.KerasTrainer(
        distribution=distribution,
        train_steps=5,
        steps_per_eval=3,
        steps_per_loop=2,
        model_dir=self.create_tempdir().full_path,
        continuous_eval_timeout=5,
        checkpoint_version=checkpoint_version,
        train_callbacks=[_MarkerCallback()] if with_train_callbacks else (),
    )
    experiment = core.Experiment(_KerasTask(), trainer)

    if mode == core.Trainer.Mode.CONTINUOUS_EVAL:
      # Produce one checkpoint so there is something to evaluate.
      core.run_experiment(experiment, core.Trainer.Mode.TRAIN)
      keras.backend.clear_session()

    with flagsaver.flagsaver(
        allow_legacy_v2_checkpoints=(
            mode == core.Trainer.Mode.CONTINUOUS_EVAL
            and checkpoint_version == keras_utils.CheckpointVersion.V2
        )
    ):
      history = core.run_experiment(experiment, mode)

    if (
        mode in [core.Trainer.Mode.TRAIN, core.Trainer.Mode.TRAIN_AND_EVAL]
        and keras.backend.backend() == "jax"
    ):
      self.assertEqual(history.history["num_params/trainable"][0], 2)
    if with_train_callbacks:
      self.assertEqual(
          history.history["custom/marker"],
          [7.0] * len(history.history["loss"]),
      )

  def _run_eval_with_callbacks(self, model_dir: str, mode: core.Trainer.Mode):
    if keras.backend.backend() != "jax":
      self.skipTest("`EpochSummaryCallback` is only used on the Jax backend.")
    trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=2,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        continuous_eval_timeout=1,
        eval_callbacks=[_MarkerCallback()],
    )
    with mock.patch.object(
        keras_utils.EpochSummaryCallback, "on_epoch_end", autospec=True
    ) as on_epoch_end:
      core.run_experiment(core.Experiment(_KerasTask(), trainer), mode)

    val_logs = on_epoch_end.call_args.args[2]
    self.assertEqual(val_logs["val_custom/marker"], 7.0)
    self.assertIn("val_loss", val_logs)
    self.assertIn("val_steps_per_second", val_logs)

  def test_eval_metrics_callbacks_are_written_in_eval(self):
    self._run_eval_with_callbacks(
        self.create_tempdir().full_path, core.Trainer.Mode.EVAL
    )

  def test_eval_metrics_callbacks_are_written_in_continuous_eval(self):
    if keras.backend.backend() != "jax":
      self.skipTest("`EpochSummaryCallback` is only used on the Jax backend.")
    model_dir = self.create_tempdir().full_path
    # Produce one checkpoint so there is something to evaluate.
    train_trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=2,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
    )
    core.run_experiment(
        core.Experiment(_KerasTask(), train_trainer), core.Trainer.Mode.TRAIN
    )
    keras.backend.clear_session()

    self._run_eval_with_callbacks(model_dir, core.Trainer.Mode.CONTINUOUS_EVAL)

  @parameterized.named_parameters(
      {"testcase_name": "v1", "checkpoint_version": "v1"},
      {"testcase_name": "v2", "checkpoint_version": "v2"},
      {"testcase_name": "v3", "checkpoint_version": "v3"},
  )
  def test_continuous_eval_restores_model_epoch(self, checkpoint_version: str):
    if keras.backend.backend() != "jax":
      self.skipTest("Continuous eval is only supported on the Jax backend.")
    initial_epoch_callback = _InitialEpochCallback()
    trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=4,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=self.create_tempdir().full_path,
        continuous_eval_timeout=1,
        checkpoint_version=checkpoint_version,
        eval_callbacks=[initial_epoch_callback],
    )
    experiment = core.Experiment(_KerasTask(), trainer)
    # Produces the checkpoints of epochs 0, 1 and 2.
    core.run_experiment(experiment, core.Trainer.Mode.TRAIN)
    keras.backend.clear_session()

    # Evaluates the latest checkpoint (epoch 2). The eval callbacks see
    # `model._initial_epoch` set to the evaluated epoch + 1.
    with flagsaver.flagsaver(
        allow_legacy_v2_checkpoints=(
            checkpoint_version == keras_utils.CheckpointVersion.V2
        )
    ):
      core.run_experiment(experiment, core.Trainer.Mode.CONTINUOUS_EVAL)

    self.assertEqual(initial_epoch_callback.initial_epochs, [3])

  def test_val_logs_warns_when_metrics_callback_overwrites_key(self):
    trainer = keras_trainer.KerasTrainer(
        model_dir=self.create_tempdir().full_path
    )
    callback = _MarkerCallback()
    callback.on_test_end()

    with self.assertLogs(level="WARNING") as log:
      val_logs = trainer._val_logs(
          {"custom/marker": 1.0}, [callback], steps_per_second=2.0
      )

    self.assertIn("overwrites existing evaluation log key", log.output[0])
    self.assertEqual(val_logs["val_custom/marker"], 7.0)

  def test_task_eval_callbacks_see_restored_weights(self):
    if keras.backend.backend() != "jax":
      self.skipTest("Continuous eval is only supported on the Jax backend.")
    trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=5,
        steps_per_eval=1,
        steps_per_loop=5,
        model_dir=self.create_tempdir().full_path,
        continuous_eval_timeout=5,
    )
    task = _KerasTaskWithEvalCallbacks()
    experiment = core.Experiment(task, trainer)
    core.run_experiment(experiment, core.Trainer.Mode.TRAIN)
    keras.backend.clear_session()

    core.run_experiment(experiment, core.Trainer.Mode.CONTINUOUS_EVAL)
    # The kernel starts at -1.0 and training moves it, so the callback ran
    # after the checkpoint restore.
    self.assertNotEmpty(task.callback.kernels)
    self.assertNotAlmostEqual(task.callback.kernels[0], -1.0)

  def test_task_eval_callbacks_run_after_trainer_callbacks_and_log_metrics(
      self,
  ):
    is_jax = keras.backend.backend() == "jax"
    model_dir = self.create_tempdir().full_path
    events: list[str] = []
    task = _KerasTaskWithMetricsEvalCallback(events)
    trainer = keras_trainer.KerasTrainer(
        model_dir=model_dir,
        steps_per_eval=1,
        eval_callbacks=[_TrainerOrderCallback(events)],
        distribution=keras.distribution.DataParallel() if is_jax else None,
    )
    if is_jax:
      with mock.patch.object(
          keras_utils.EpochSummaryCallback, "on_epoch_end", autospec=True
      ) as mock_on_epoch_end:
        core.run_experiment(
            core.Experiment(task, trainer), core.Trainer.Mode.EVAL
        )
      mock_on_epoch_end.assert_called_once()
      logged = mock_on_epoch_end.call_args[0][2]
      self.assertEqual(logged["val_task_custom/score"], 42.0)
    else:
      core.run_experiment(
          core.Experiment(task, trainer), core.Trainer.Mode.EVAL
      )
    self.assertEqual(events, ["trainer_begin", "task_begin", "task_end"])

  def test_eval_name(self):
    if keras.backend.backend() != "jax":
      self.skipTest(
          "`EpochSummaryCallback` and `eval_name` are only supported on the Jax"
          " backend."
      )

    model_dir = self.create_tempdir().full_path
    eval_name = "custom_eval"

    trainer = keras_trainer.KerasTrainer(
        model_dir=model_dir,
        steps_per_eval=1,
        distribution=keras.distribution.DataParallel(),
    )
    trainer.set_job_info(
        core.JobInfo(eval_name, core.Trainer.Mode.EVAL).to_string()
    )
    experiment = core.Experiment(_KerasTask(), trainer)

    # Run evaluation
    core.run_experiment(experiment, core.Trainer.Mode.EVAL)

    # Check if log directory exists
    expected_log_dir = os.path.join(model_dir, "logs", eval_name)
    self.assertTrue(os.path.exists(expected_log_dir))
    self.assertEqual(experiment.task.last_eval_name, eval_name)

  def test_continuous_eval_multiplexes_eval_names_with_single_restore(self):
    if keras.backend.backend() != "jax":
      self.skipTest("`continuous_eval` is only supported on the Jax backend.")

    model_dir = self.create_tempdir().full_path
    seen_eval_names: list[str] = []
    eval_names = ("validation", "eval_suite_a", "eval_suite_b")

    class _TrackingTask(_KerasTask):
      _OFFSETS = {
          "validation": 0.0,
          "eval_suite_a": 5.0,
          "eval_suite_b": 10.0,
      }

      def create_dataset(
          self, training: bool, eval_name: str | None = None
      ) -> tf.data.Dataset:
        if not training and eval_name is not None:
          seen_eval_names.append(eval_name)
        offset = self._OFFSETS.get(eval_name or "", 0.0)
        return (
            tf.data.Dataset.range(1000)
            .map(
                lambda x: (
                    tf.cast(x, tf.float32),
                    0.1 * tf.cast(x, tf.float32) + 3.0 + offset,
                )
            )
            .batch(2)
        )

    train_trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=4,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        checkpoint_version="v3",
    )
    core.run_experiment(
        core.Experiment(_TrackingTask(), train_trainer), core.Trainer.Mode.TRAIN
    )
    keras.backend.clear_session()

    eval_trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        continuous_eval_timeout=1,
        checkpoint_version="v3",
    )
    job_info_str = core.JobInfo(
        name="validation",
        mode=core.Trainer.Mode.CONTINUOUS_EVAL,
        eval_names=eval_names,
    ).to_string()
    eval_trainer.set_job_info(job_info_str)
    self.assertEqual(eval_trainer.job_info.eval_names, eval_names)

    saved_epochs = sorted(
        int(name)
        for name in os.listdir(os.path.join(model_dir, "checkpoints"))
        if name.isdigit()
    )
    self.assertGreaterEqual(len(saved_epochs), 2)
    eval_epochs = saved_epochs[-2:]

    with (
        mock.patch.object(
            keras_trainer.ocp.checkpoint_utils,
            "checkpoints_iterator",
            return_value=iter(eval_epochs),
        ),
        mock.patch.object(
            keras_utils,
            "restore_keras_checkpoint",
            wraps=keras_utils.restore_keras_checkpoint,
        ) as mock_restore,
        mock.patch.object(
            keras_utils.EpochSummaryCallback,
            "on_epoch_end",
            autospec=True,
            side_effect=keras_utils.EpochSummaryCallback.on_epoch_end,
        ) as on_epoch_end,
    ):
      core.run_experiment(
          core.Experiment(_TrackingTask(), eval_trainer),
          core.Trainer.Mode.CONTINUOUS_EVAL,
      )

    # Two checkpoints are written (train_steps=4, steps_per_loop=2), each
    # evaluated across all three suites with distinct target offsets.
    val_losses = [c.args[2]["val_loss"] for c in on_epoch_end.call_args_list]
    self.assertLen(val_losses, 2 * len(eval_names))
    for ckpt_idx in range(2):
      ckpt_losses = val_losses[
          ckpt_idx * len(eval_names) : (ckpt_idx + 1) * len(eval_names)
      ]
      self.assertLess(ckpt_losses[0], ckpt_losses[1])
      self.assertLess(ckpt_losses[1], ckpt_losses[2])
    self.assertEqual(seen_eval_names, list(eval_names))
    # Checkpoint weights are restored once per checkpoint rather than once per
    # multiplexed eval suite.
    self.assertEqual(mock_restore.call_count, 2)
    for suite_name in eval_names:
      suite_log_dir = os.path.join(model_dir, "logs", suite_name)
      self.assertTrue(os.path.isdir(suite_log_dir), msg=suite_log_dir)
      self.assertNotEmpty(os.listdir(suite_log_dir), msg=suite_name)

  def test_continuous_eval_multiplex_keeps_subclass_eval_callbacks(self):
    if keras.backend.backend() != "jax":
      self.skipTest("`continuous_eval` is only supported on the Jax backend.")

    model_dir = self.create_tempdir().full_path
    train_trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=2,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        checkpoint_version="v3",
    )
    core.run_experiment(
        core.Experiment(_KerasTask(), train_trainer), core.Trainer.Mode.TRAIN
    )
    keras.backend.clear_session()

    class _CountingCallback(keras.callbacks.Callback):

      def __init__(self):
        super().__init__()
        self.test_begin_count = 0

      def on_test_begin(self, logs=None):
        self.test_begin_count += 1

    counting_cbk = _CountingCallback()

    class _SubclassKerasTrainer(keras_trainer.KerasTrainer):

      @functools.cached_property
      def eval_callbacks(self) -> list[keras.callbacks.Callback]:
        return [*super().eval_callbacks, counting_cbk]

    eval_names = ("validation", "eval_suite_a", "eval_suite_b")
    eval_trainer = _SubclassKerasTrainer(
        distribution=keras.distribution.DataParallel(),
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        continuous_eval_timeout=1,
        checkpoint_version="v3",
    )
    eval_trainer.set_job_info(
        core.JobInfo(
            name="validation",
            mode=core.Trainer.Mode.CONTINUOUS_EVAL,
            eval_names=eval_names,
        ).to_string()
    )
    core.run_experiment(
        core.Experiment(_KerasTask(), eval_trainer),
        core.Trainer.Mode.CONTINUOUS_EVAL,
    )
    self.assertEqual(counting_cbk.test_begin_count, 3)

  def test_continuous_eval_multiplex_keeps_noop_restore_on_later_suites(
      self,
  ) -> None:
    if keras.backend.backend() != "jax":
      self.skipTest("`continuous_eval` is only supported on the Jax backend.")

    model_dir = self.create_tempdir().full_path
    checkpoint_dir = os.path.join(model_dir, core.CHECKPOINT_DIR)
    train_trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=4,
        steps_per_eval=1,
        steps_per_loop=2,
        model_dir=model_dir,
        checkpoint_version="v3",
    )
    core.run_experiment(
        core.Experiment(_KerasTask(), train_trainer), core.Trainer.Mode.TRAIN
    )
    keras.backend.clear_session()
    initial_epoch_callback = _InitialEpochCallback()
    eval_trainer = _create_multiplex_eval_trainer(
        model_dir=model_dir,
        eval_names=("validation", "eval_suite_a"),
        eval_callbacks=(initial_epoch_callback,),
    )

    seen_models: list[keras.Model] = []
    seen_callback_lists: list[list[Any]] = []
    original_evaluate = keras.Model.evaluate

    def _recording_evaluate(
        model_self: keras.Model, *args: Any, **kwargs: Any
    ) -> Any:
      seen_models.append(model_self)
      seen_callback_lists.append(list(kwargs["callbacks"]))
      return original_evaluate(model_self, *args, **kwargs)

    with (
        mock.patch.object(
            keras_trainer.ocp.checkpoint_utils,
            "checkpoints_iterator",
            autospec=True,
            return_value=iter((1, 2)),
        ),
        mock.patch.object(
            keras_utils,
            "restore_keras_checkpoint",
            wraps=keras_utils.restore_keras_checkpoint,
        ) as mock_restore,
        mock.patch.object(
            keras.Model,
            "evaluate",
            autospec=True,
            side_effect=_recording_evaluate,
        ),
    ):
      core.run_experiment(
          core.Experiment(_KerasTask(), eval_trainer),
          core.Trainer.Mode.CONTINUOUS_EVAL,
      )

    restore_counts = [
        sum(
            type(callback).__name__ == "_RestoreCallback"
            for callback in callbacks
        )
        for callbacks in seen_callback_lists
    ]
    self.assertEqual(restore_counts, [1, 1, 1, 1])
    seen_callbacks = [callbacks[0] for callbacks in seen_callback_lists]
    first_names = [type(callback).__name__ for callback in seen_callbacks]
    self.assertEqual(first_names, ["_RestoreCallback"] * 4)
    has_epoch_callback = [
        initial_epoch_callback in callbacks[1:]
        for callbacks in seen_callback_lists
    ]
    self.assertEqual(has_epoch_callback, [True] * 4)
    seen_targets = [
        # pylint: disable-next=protected-access
        (callback._checkpoint_dir, callback._epoch)
        for callback in seen_callbacks
    ]
    expected = [
        (checkpoint_dir, 1),
        (checkpoint_dir, 1),
        (checkpoint_dir, 2),
        (checkpoint_dir, 2),
    ]
    self.assertEqual(seen_targets, expected)
    self.assertIs(seen_callbacks[0], seen_callbacks[1])
    self.assertIs(seen_callbacks[2], seen_callbacks[3])
    self.assertIsNot(seen_callbacks[0], seen_callbacks[2])
    eval_model = seen_models[0]
    same_model = [model is eval_model for model in seen_models]
    self.assertEqual(same_model, [True] * 4)
    self.assertEqual(initial_epoch_callback.initial_epochs, [2, 2, 3, 3])
    call_1 = mock.call(
        checkpoint_dir, model=eval_model, epoch=1, restore_model_epoch=True
    )
    call_2 = mock.call(
        checkpoint_dir, model=eval_model, epoch=2, restore_model_epoch=True
    )
    self.assertEqual(mock_restore.call_args_list, [call_1, call_2])
    self.assertEqual(
        # pylint: disable-next=protected-access
        [callback._restored for callback in seen_callbacks],
        [True] * 4,
    )

  def test_continuous_eval_multiplex_restore_failure_skips_epoch_and_resets(
      self,
  ) -> None:
    if keras.backend.backend() != "jax":
      self.skipTest("`continuous_eval` is only supported on the Jax backend.")

    model_dir = self.create_tempdir().full_path
    checkpoint_dir = os.path.join(model_dir, core.CHECKPOINT_DIR)
    initial_epoch_callback = _InitialEpochCallback()
    eval_trainer = _create_multiplex_eval_trainer(
        model_dir=model_dir,
        eval_names=("validation", "eval_suite_a"),
        eval_callbacks=(initial_epoch_callback,),
    )

    seen_models: list[keras.Model] = []
    seen_callbacks: list[Any] = []
    original_evaluate = keras.Model.evaluate

    def _recording_evaluate(
        model_self: keras.Model, *args: Any, **kwargs: Any
    ) -> Any:
      seen_models.append(model_self)
      seen_callbacks.append(kwargs["callbacks"][0])
      return original_evaluate(model_self, *args, **kwargs)

    with (
        mock.patch.object(
            keras_trainer.ocp.checkpoint_utils,
            "checkpoints_iterator",
            autospec=True,
            return_value=iter((1, 2)),
        ),
        mock.patch.object(
            keras_utils,
            "restore_keras_checkpoint",
            autospec=True,
            side_effect=_fake_restore_missing_first_epoch,
        ) as mock_restore,
        mock.patch.object(
            keras.Model,
            "evaluate",
            autospec=True,
            side_effect=_recording_evaluate,
        ),
    ):
      core.run_experiment(
          core.Experiment(_KerasTask(), eval_trainer),
          core.Trainer.Mode.CONTINUOUS_EVAL,
      )

    self.assertLen(seen_callbacks, 3)
    self.assertEqual(
        [type(callback).__name__ for callback in seen_callbacks],
        ["_RestoreCallback"] * 3,
    )
    # pylint: disable=protected-access
    restore_targets = [
        (callback._checkpoint_dir, callback._epoch)
        for callback in seen_callbacks
    ]
    self.assertEqual(
        restore_targets,
        [(checkpoint_dir, 1), (checkpoint_dir, 2), (checkpoint_dir, 2)],
    )
    self.assertIs(seen_callbacks[0]._restored, False)
    self.assertIsNot(seen_callbacks[0], seen_callbacks[1])
    self.assertIs(seen_callbacks[1], seen_callbacks[2])
    self.assertIs(seen_callbacks[1]._restored, True)
    # pylint: enable=protected-access
    self.assertEqual(initial_epoch_callback.initial_epochs, [3, 3])
    eval_model = seen_models[0]
    self.assertEqual([model is eval_model for model in seen_models], [True] * 3)
    call_1 = mock.call(
        checkpoint_dir, model=eval_model, epoch=1, restore_model_epoch=True
    )
    call_2 = mock.call(
        checkpoint_dir, model=eval_model, epoch=2, restore_model_epoch=True
    )
    self.assertEqual(mock_restore.call_args_list, [call_1, call_2])

  def test_eval_rejects_job_info_eval_names(self):
    trainer = keras_trainer.KerasTrainer(
        model_dir=self.create_tempdir().full_path,
        steps_per_eval=1,
    )
    trainer.set_job_info(
        core.JobInfo(
            name="validation",
            mode=core.Trainer.Mode.EVAL,
            eval_names=("validation", "eval_suite_a"),
        ).to_string()
    )
    with self.assertRaisesRegex(
        NotImplementedError, "`job_info.eval_names` is only supported"
    ):
      core.run_experiment(
          core.Experiment(_KerasTask(), trainer), core.Trainer.Mode.EVAL
      )

  def test_job_info_eval_names_validation_and_serialization(self):
    default_job_info = core.JobInfo(
        name="validation", mode=core.Trainer.Mode.EVAL
    )
    self.assertNotIn("eval_names", json.loads(default_job_info.to_string()))

    empty_eval_names_info = core.JobInfo(
        name="validation",
        mode=core.Trainer.Mode.CONTINUOUS_EVAL,
        eval_names=(),
    )
    self.assertIsNone(empty_eval_names_info.eval_names)
    self.assertNotIn(
        "eval_names", json.loads(empty_eval_names_info.to_string())
    )

    for bad_seq in ("ab", b"ab"):
      bad_eval_names: Any = bad_seq
      with self.assertRaisesRegex(TypeError, "eval_names must be a sequence"):
        core.JobInfo(
            name="validation",
            mode=core.Trainer.Mode.CONTINUOUS_EVAL,
            eval_names=bad_eval_names,
        )

    non_str_eval_names: Any = (123,)
    with self.assertRaisesRegex(TypeError, "must be strings"):
      core.JobInfo(
          name="validation",
          mode=core.Trainer.Mode.CONTINUOUS_EVAL,
          eval_names=non_str_eval_names,
      )

    with self.assertRaisesRegex(ValueError, "must be non-empty"):
      core.JobInfo(
          name="validation",
          mode=core.Trainer.Mode.CONTINUOUS_EVAL,
          eval_names=("validation", ""),
      )

    with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
      core.JobInfo(
          name="validation",
          mode=core.Trainer.Mode.CONTINUOUS_EVAL,
          eval_names=("validation", "validation"),
      )

  def test_eval_with_create_model_for_eval_override(self) -> None:
    if keras.backend.backend() == "jax":
      distribution = keras.distribution.DataParallel()
    else:
      distribution = None
    trainer = keras_trainer.KerasTrainer(
        distribution=distribution,
        steps_per_eval=1,
        model_dir=self.create_tempdir().full_path,
    )
    experiment = core.Experiment(_EvalOverrideKerasTask(), trainer)

    core.run_experiment(experiment, core.Trainer.Mode.EVAL)

    self.assertEqual(experiment.task.eval_model_kwargs, {})

  @parameterized.named_parameters(
      {"testcase_name": "train", "mode": core.Trainer.Mode.TRAIN},
      {"testcase_name": "eval", "mode": core.Trainer.Mode.EVAL},
      {
          "testcase_name": "train_and_eval",
          "mode": core.Trainer.Mode.TRAIN_AND_EVAL,
      },
  )
  def test_reclaims_cyclic_tf_data_iterators_before_return(
      self, mode: core.Trainer.Mode
  ):
    if keras.backend.backend() != "jax":
      self.skipTest("JAXEpochIterator cycle only applies to the Jax backend.")

    jax_keras_trainer = importlib.import_module("keras.src.backend.jax.trainer")
    if not hasattr(
        jax_keras_trainer.JAXEpochIterator, "_one_batch_ahead_iterator"
    ):
      self.skipTest(
          "Keras version does not define"
          " JAXEpochIterator._one_batch_ahead_iterator."
      )
    orig_get_iterator = jax_keras_trainer.JAXEpochIterator._get_iterator  # pylint: disable=protected-access

    def _one_batch_ahead_get_iterator(epoch_iter):
      return epoch_iter._one_batch_ahead_iterator(orig_get_iterator(epoch_iter))  # pylint: disable=protected-access

    trainer = keras_trainer.KerasTrainer(
        distribution=keras.distribution.DataParallel(),
        train_steps=4,
        steps_per_eval=2,
        steps_per_loop=2,
        model_dir=self.create_tempdir().full_path,
    )
    experiment = core.Experiment(_PyFuncKerasTask(), trainer)

    gc.collect()
    pre_existing_iterators = {
        id(obj) for obj in gc.get_objects() if isinstance(obj, tf.data.Iterator)
    }
    gc.disable()
    self.addCleanup(gc.enable)
    with mock.patch.object(
        jax_keras_trainer.JAXEpochIterator,
        "_get_iterator",
        _one_batch_ahead_get_iterator,
    ):
      core.run_experiment(experiment, mode)

    leaked_iterators = [
        obj
        for obj in gc.get_objects()
        if isinstance(obj, tf.data.Iterator)
        and id(obj) not in pre_existing_iterators
    ]
    leaked_epoch_iterators = [
        obj
        for obj in gc.get_objects()
        if isinstance(obj, jax_keras_trainer.JAXEpochIterator)
    ]
    self.assertEmpty(leaked_iterators)
    self.assertEmpty(leaked_epoch_iterators)

  def test_legacy_checkpoint_format_deprecated(self):
    model_dir = self.create_tempdir().full_path

    # Test legacy_checkpoint_format=True -> V1
    with self.assertLogs(level="WARNING") as log:
      trainer = keras_trainer.KerasTrainer(
          model_dir=model_dir,
          legacy_checkpoint_format=True,
      )
      self.assertEqual(
          trainer._checkpoint_version, keras_utils.CheckpointVersion.V1
      )
      self.assertIn("legacy_checkpoint_format is deprecated", log.output[0])

    # Test legacy_checkpoint_format=False -> V2
    with self.assertLogs(level="WARNING") as log:
      trainer = keras_trainer.KerasTrainer(
          model_dir=model_dir,
          legacy_checkpoint_format=False,
      )
      self.assertEqual(
          trainer._checkpoint_version, keras_utils.CheckpointVersion.V2
      )
      self.assertIn("legacy_checkpoint_format is deprecated", log.output[0])


if __name__ == "__main__":
  absltest.main()
