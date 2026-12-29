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
"""Keras task and trainer."""

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
import dataclasses
import functools
import gc
import os
import time
from typing import Any

from absl import logging
from etils import epy
import fiddle as fdl
import jax
import keras
import orbax.checkpoint as ocp
import psutil
from recml.core.training import batch_folding
from recml.core.training import core
from recml.core.training import device_prefetch
from recml.core.training import state_folding
from recml.core.utils import py_utils
import tensorflow as tf

with epy.lazy_imports():
  from recml.core.training import batch_callbacks  # pylint: disable=g-import-not-at-top, g-bad-import-order
  from recml.core.utils import keras_utils  # pylint: disable=g-import-not-at-top, g-bad-import-order


# pylint: disable=logging-fstring-interpolation, bad-whitespace


class KerasTask(abc.ABC):
  """Keras 3 task for use with the Keras trainer."""

  @abc.abstractmethod
  def create_dataset(self, training: bool, **kwargs) -> tf.data.Dataset:
    """Creates a training or evaluation dataset.

    Args:
      training: A flag indicating whether the dataset is for training or
        evaluation.
      **kwargs: Optional keyword arguments for dataset creation. Can be one of
        the following, `eval_name`- the name of the evaluation job, which will
        be used as a suffix for the evaluation logging directory.

    Returns:
      A `tf.data.Dataset` instance.
    """

  @abc.abstractmethod
  def create_model(self, **kwargs) -> keras.Model:
    """Creates a Keras model.

    You must call `model.compile` here and may also manually `build` the model.

    Args:
      **kwargs: Optional keyword arguments for model creation. Can be one of the
        following, `input_shapes`- a PyTree of input shapes of the same
        structure as the inputs to the model.

    Returns:
      A Keras model instance.
    """

  def create_model_for_eval(self, **kwargs) -> keras.Model:
    """Creates a Keras model for evaluation.

    Defaults to the implementation of `create_model`.

    Args:
      **kwargs: Optional keyword arguments for model creation. Can be one of the
        following, `input_shapes`- a PyTree of input shapes of the same
        structure as the inputs to the model.

    Returns:
      A Keras model instance.
    """
    return self.create_model(**kwargs)

  def create_eval_callbacks(
      self, model: keras.Model
  ) -> Sequence[keras.callbacks.Callback]:
    """Returns extra callbacks for evaluating `model`.

    They run after the trainer restores the evaluated checkpoint into `model`
    and after `self.eval_callbacks`, so `on_test_begin` sees the restored (and
    e.g. EMA-swapped) weights, e.g. to rebuild state derived from them before
    the first evaluation step. Defaults to none.

    Args:
      model: The Keras model constructed by `create_model_for_eval`.

    Returns:
      A sequence of Keras callbacks.
    """
    del model
    return []

  def export_model(self, model: keras.Model, model_dir: str):
    """Exports a Keras model.

    By default on the JAX backend, `KerasTrainer` calls `export_model` only on
    `jax.process_index() == 0` and returns early on non-primary hosts. Tasks
    whose `export_model` runs multi-host collective operations (such as
    `orbax.checkpoint.CheckpointManager.save` or all-gathering sharded arrays)
    must set `export_on_all_hosts=True` on `KerasTrainer` so all hosts
    participate instead of entering JAX distributed shutdown early and
    deadlocking, and guard any non-collective file writes to `model_dir`
    with `jax.process_index() == 0`. The default implementation is a no-op.

    Args:
      model: The Keras model constructed by `create_model`.
      model_dir: The model directory passed to the trainer.
    """


class KerasTrainer(core.Trainer[KerasTask]):
  """Keras 3 trainer for use with the Keras task."""

  def __init__(
      self,
      *,
      distribution: (
          keras.distribution.DataParallel
          | keras.distribution.ModelParallel
          | None
      ) = None,
      model_dir: str | None = None,
      train_steps: int = 0,
      steps_per_eval: int | None = None,
      continuous_eval_timeout: int = 30,
      steps_per_loop: int = 1_000,
      max_checkpoints_to_keep: int = 5,
      checkpoint_save_interval_epochs: int = 1,
      rng_seed: int = core.DEFAULT_RNG_SEED,
      checkpoint_version: keras_utils.CheckpointVersion | str | None = None,
      legacy_checkpoint_format: bool | None = None,
      train_callbacks: Sequence[keras.callbacks.Callback] = (),
      eval_callbacks: Sequence[keras.callbacks.Callback] = (),
      device_prefetch_depth: int = 0,
      skip_batch_logs: bool = False,
      fold_batch_leaves: bool = False,
      zero_copy_batches: bool = False,
      fold_state_max_leaf_size: int = 0,
      fold_step_logs: bool = False,
      export_on_all_hosts: bool = False,
  ):
    """Initializes the instance.

    Args:
      distribution: The distribution strategy to use.
      model_dir: The directory to save checkpoints and logs.
      train_steps: Total number of training steps.
      steps_per_eval: Number of steps between evaluations.
      continuous_eval_timeout: Timeout for continuous evaluation.
      steps_per_loop: Number of steps per training loop.
      max_checkpoints_to_keep: Maximum number of checkpoints to keep.
      checkpoint_save_interval_epochs: Interval in epochs to save checkpoints.
      rng_seed: Random seed.
      checkpoint_version: The checkpoint version to use. Supported versions:
        "v1" (legacy V1), "v2" (V2), "v3" (V3). If None, falls back to
        legacy_checkpoint_format (defaulting to V1).
      legacy_checkpoint_format: Deprecated. Use checkpoint_version instead. If
        set, True maps to V1, and False maps to V2. TODO(b/542602169): Remove
        this in v2.
      train_callbacks: Additional callbacks for training. They run before the
        trainer's own callbacks, so metrics that they add to `logs` are written
        to TensorBoard.
      eval_callbacks: Additional callbacks for evaluation. They run before the
        trainer's own callbacks. Use `keras_utils.MetricsCallback` to report
        metrics, because Keras does not return changes made to `logs` in
        `on_test_end`.
      device_prefetch_depth: Number of batches that a background thread fetches
        and copies to the device ahead of the training step during `train`,
        instead of Keras' main-thread one-batch-ahead iterator (see
        `device_prefetch.model_prefetch_scope`). 0 keeps the Keras behaviour.
        `depth=1` keeps 2 batches alive (matching Keras), and each extra step of
        depth holds 1 more batch in device HBM. Not applied in
        `train_and_evaluate`.
      skip_batch_logs: During `train`, always drop `ProgbarLogger` (`verbose=0`,
        which suppresses `Epoch N/M` and epoch-end stdout progress lines while
        keeping TensorBoard summaries and checkpoint logs) and disable the
        per-step hooks of exact `keras_utils.EpochSummaryCallback` instances
        (custom subclasses are kept as-is), and also skip the per-step
        conversion of `logs` to Python when no callback needs per-step logs (see
        `batch_callbacks.ZeroSyncCallbackList`). Epoch-end summaries and
        checkpoints are unchanged. Not applied in `train_and_evaluate`. Defaults
        to False.
      fold_batch_leaves: During `train`, concatenate the dense leaves of each
        batch into one array per dtype and leading dimension in `tf.data`, and
        split them back inside the jitted train step (see `batch_folding`).
        Fewer arrays then cross to the device on each step, which reduces the
        host time per step for batches with many leaves. The model sees the same
        batches. Requires the JAX backend and a `tf.data.Dataset`. Not applied
        in `train_and_evaluate`. Defaults to False.
      zero_copy_batches: During `train` on the JAX backend, pass read-only
        zero-copy NumPy views of dense integer, floating-point and boolean
        `tf.Tensor` batch leaves to `model.fit` instead of copying every leaf
        with `np.array` (see `zero_copy_batches`). Other leaves, including
        bfloat16 and complex tensors, are still converted (and copied) as Keras
        converts them. Requires a `tf.data.Dataset`. Not applied in
        `train_and_evaluate`. Defaults to False.
      fold_state_max_leaf_size: During `train` on the JAX backend, concatenate
        the fully replicated variables with at most this many elements into one
        1-D array per dtype in each of the 4 state lists (trainable,
        non-trainable, optimizer and metrics variables), and split them back
        inside the jitted train step (see `state_folding`). Fewer arrays then
        pass in and out of each step, which reduces the host time per step for
        models with many small variables, such as metrics. `0` disables state
        folding. Not applied in `train_and_evaluate`. Defaults to 0.
      fold_step_logs: With `fold_state_max_leaf_size > 0`, also stack the step
        logs into one 1-D array per dtype inside the jitted train step if every
        log has one element, so fewer arrays come back from each step. One-
        element logs then come back as scalars. Not applied in
        `train_and_evaluate`. Defaults to False.
      export_on_all_hosts: During `train` and `train_and_evaluate` on the JAX
        backend, invoke `task.export_model` on every host and return `history`
        from each, instead of returning `None` early on
        `jax.process_index() != 0`. Ignored on other backends, which always
        export. Keep `False` (the default) for single-host exporters (for
        example, SavedModel or Keras file writes to a shared directory). Set
        `True` when `task.export_model` runs multi-host collectives (such as
        `orbax.checkpoint.CheckpointManager.save` or all-gathering sharded
        weights), where skipping non-primary hosts causes a cross-barrier
        deadlock with JAX distributed shutdown.
      resume_training_launcher: Launcher to resume training.
      enable_xmanager_measurements: Whether to enable XManager measurements.
      enable_autoxprof: Whether to enable AutoXprof.
      autoxprof_settings: Settings for AutoXprof.
      s2_logging_settings: Settings for S2 logging.

    Raises:
      ValueError: If `device_prefetch_depth` or `fold_state_max_leaf_size` is
        negative, if `fold_batch_leaves` is set on a backend other than JAX, or
        if `fold_step_logs` is set without `fold_state_max_leaf_size`.
    """
    if device_prefetch_depth < 0:
      raise ValueError(
          f"device_prefetch_depth must be >= 0, got {device_prefetch_depth}."
      )
    if fold_batch_leaves and keras.backend.backend() != "jax":
      raise ValueError(
          "fold_batch_leaves needs the JAX backend, got"
          f" {keras.backend.backend()!r}."
      )
    if fold_state_max_leaf_size < 0:
      raise ValueError(
          "fold_state_max_leaf_size must be >= 0, got"
          f" {fold_state_max_leaf_size}."
      )
    if fold_step_logs and not fold_state_max_leaf_size:
      raise ValueError("fold_step_logs needs fold_state_max_leaf_size > 0.")

    keras.utils.set_random_seed(rng_seed)

    if model_dir is None:
      model_dir = "/tmp"

    # This should be set before any layers are constructed and this is a
    # fallback in case the trainer binary doesn't already do this.
    if (
        distribution is not None
        and keras.distribution.distribution() != distribution
    ):
      if hasattr(distribution, "_auto_shard_dataset"):
        setattr(distribution, "_auto_shard_dataset", False)
      keras.distribution.set_distribution(distribution)

    self._distribution = distribution
    self._model_dir = model_dir
    self._train_epochs = train_steps // steps_per_loop
    self._steps_per_eval = steps_per_eval
    self._continuous_eval_timeout = continuous_eval_timeout
    self._steps_per_loop = steps_per_loop
    self._device_prefetch_depth = device_prefetch_depth
    self._skip_batch_logs = skip_batch_logs
    self._fold_batch_leaves = fold_batch_leaves
    self._zero_copy_batches = zero_copy_batches
    self._fold_state_max_leaf_size = fold_state_max_leaf_size
    self._fold_step_logs = fold_step_logs
    self._export_on_all_hosts = export_on_all_hosts
    self._marker_path = os.path.join(
        model_dir, core.TRAINING_COMPLETE_MARKER_FILE
    )
    self._checkpoint_dir = os.path.join(model_dir, core.CHECKPOINT_DIR)
    self._max_checkpoints_to_keep = max_checkpoints_to_keep
    self._checkpoint_save_interval_epochs = checkpoint_save_interval_epochs
    self._custom_train_callbacks = list(train_callbacks)
    self._custom_eval_callbacks = list(eval_callbacks)
    if checkpoint_version is not None:
      self._checkpoint_version = keras_utils.CheckpointVersion(
          checkpoint_version
      )
    elif legacy_checkpoint_format is not None:
      logging.warning(
          "legacy_checkpoint_format is deprecated, use checkpoint_version"
          " instead."
      )
      self._checkpoint_version = (
          keras_utils.CheckpointVersion.V1
          if legacy_checkpoint_format
          else keras_utils.CheckpointVersion.V2
      )
    else:
      self._checkpoint_version = keras_utils.CheckpointVersion.V1

  @functools.cached_property
  def train_callbacks(self) -> list[keras.callbacks.Callback]:
    """Returns the training callbacks."""
    if keras.backend.backend() == "jax":
      if self._checkpoint_version == keras_utils.CheckpointVersion.V1:
        manager_cls = keras_utils.KerasOrbaxCheckpointManager
      elif self._checkpoint_version == keras_utils.CheckpointVersion.V2:
        manager_cls = keras_utils.KerasOrbaxCheckpointManagerV2
      elif self._checkpoint_version == keras_utils.CheckpointVersion.V3:
        manager_cls = keras_utils.KerasOrbaxCheckpointManagerV3
      else:
        raise ValueError(
            f"Unsupported checkpoint version: {self._checkpoint_version}"
        )

      checkpoint_manager = manager_cls(
          checkpoint_dir=self._checkpoint_dir,
          max_to_keep=self._max_checkpoints_to_keep,
          save_interval_epochs=self._checkpoint_save_interval_epochs,
      )

      callbacks = [
          *self._custom_train_callbacks,
          keras_utils.EpochSummaryCallback(
              log_dir=os.path.join(self._model_dir, core.LOG_DIR),
              steps_per_epoch=self._steps_per_loop,
              write_steps_per_second=True,
          ),
          keras_utils.EpochOrbaxCheckpointAndRestoreCallback(
              checkpoint_manager=checkpoint_manager,
              marker_path=self._marker_path,
          ),
      ]

      return callbacks  # pyrefly: ignore[bad-return]

    return [
        *self._custom_train_callbacks,
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(self._model_dir, core.LOG_DIR),
            write_steps_per_second=True,
        ),
        keras.callbacks.BackupAndRestore(
            backup_dir=os.path.join(self._model_dir, core.BACKUP_DIR),
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(
                self._model_dir,
                core.CHECKPOINT_DIR,
                "ckpt-{epoch:d}.weights.h5",
            ),
            save_weights_only=True,
            verbose=1,
        ),
    ]

  @property
  def _default_eval_name(self) -> str:
    """This job's eval name: `job_info.name`, or "validation" without one."""
    return self.job_info.name if self.job_info is not None else "validation"

  def _epoch_summary_callback(
      self, eval_name: str
  ) -> keras_utils.EpochSummaryCallback:
    """Returns a summary callback that writes to `logs/<eval_name>`."""
    return keras_utils.EpochSummaryCallback(
        log_dir=os.path.join(self._model_dir, core.LOG_DIR),
        steps_per_epoch=self._steps_per_loop,
        write_steps_per_second=False,
        # Allow eval jobs to have separate logging directories.
        eval_subdir=eval_name,
    )

  @functools.cached_property
  def eval_callbacks(self) -> list[keras.callbacks.Callback]:
    """Returns the evaluation callbacks."""
    if keras.backend.backend() == "jax":
      return [
          *self._custom_eval_callbacks,
          self._epoch_summary_callback(self._default_eval_name),
      ]
    return [
        *self._custom_eval_callbacks,
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(self._model_dir, core.LOG_DIR),
            write_steps_per_second=True,
        ),
    ]

  def _maybe_get_dataset_kws(
      self, task: KerasTask, eval_name: str | None = None
  ) -> Mapping[str, Any]:
    kws = {}
    if py_utils.has_argument(task.create_dataset, "eval_name"):
      kws["eval_name"] = eval_name or self._default_eval_name
    if py_utils.has_argument(task.create_dataset, "model_dir"):
      kws["model_dir"] = self._model_dir

    return kws

  def _maybe_get_model_kws(
      self, task: KerasTask, dataset: tf.data.Dataset
  ) -> Mapping[str, Any]:
    kws = {}
    if py_utils.has_argument(task.create_model, "input_shapes"):
      batch_spec = dataset.element_spec
      x, *_ = keras.utils.unpack_x_y_sample_weight(batch_spec)
      kws["input_shapes"] = keras.tree.map_structure(core.get_shape, x)

    return kws

  def _val_logs(
      self,
      history: Mapping[str, Any],
      callbacks: Sequence[keras.callbacks.Callback],
      steps_per_second: float,
  ) -> dict[str, Any]:
    """Returns the logs for `EpochSummaryCallback` after an evaluation."""
    val_logs = {f"val_{k}": v for k, v in history.items()}
    for cbk in callbacks:
      if isinstance(cbk, keras_utils.MetricsCallback):
        for k, v in cbk.latest_metrics.items():
          val_key = f"val_{k}"
          if val_key in val_logs:
            logging.warning(
                f"{type(cbk).__name__} overwrites existing evaluation log key"
                f" {val_key}."
            )
          val_logs[val_key] = v
    val_logs["val_steps_per_second"] = steps_per_second
    return val_logs

  def _should_export_model(self) -> bool:
    """Returns whether this host exports the model after training."""
    return (
        self._export_on_all_hosts
        or keras.backend.backend() != "jax"
        or jax.process_index() == 0
    )

  def train(self, task: KerasTask) -> core.Logs:
    """Trains a Keras model."""
    dataset = task.create_dataset(
        training=True, **self._maybe_get_dataset_kws(task)
    )
    model = task.create_model(**self._maybe_get_model_kws(task, dataset))

    epochs = self._train_epochs + 1
    callbacks = self.train_callbacks
    if self._skip_batch_logs:
      callbacks = batch_callbacks.ZeroSyncCallbackList(
          batch_callbacks.without_batch_hooks(callbacks),
          add_history=True,
          add_progbar=False,
          epochs=epochs,
          steps=self._steps_per_loop,
          model=model,
      )
    unfold = None
    if self._fold_batch_leaves:
      # `fit` builds the model, the compiled loss and metrics, and the
      # optimizer from its first batch, which would be folded.
      model._symbolic_build(data_batch=dataset.element_spec)  # pylint: disable=protected-access
      dataset, unfold = batch_folding.fold_dataset(dataset)
    fit_data: Any = dataset
    if self._zero_copy_batches and keras.backend.backend() == "jax":
      # Imported here: it needs private Keras modules that the Keras version
      # pinned in requirements.txt does not have.
      from recml.core.training import zero_copy_batches as zero_copy_batches_lib  # pylint: disable=g-import-not-at-top

      fit_data = zero_copy_batches_lib.zero_copy_adapter(dataset)
    try:
      with (
          batch_folding.model_unfold_scope(model, unfold),
          state_folding.model_state_folding_scope(
              model,
              max_leaf_size=(
                  self._fold_state_max_leaf_size
                  if keras.backend.backend() == "jax"
                  else 0
              ),
              fold_logs=self._fold_step_logs,
          ),
          device_prefetch.model_prefetch_scope(
              model, depth=self._device_prefetch_depth
          ),
      ):
        history = model.fit(
            fit_data,
            epochs=epochs,
            steps_per_epoch=self._steps_per_loop,
            callbacks=callbacks,
            initial_epoch=1,
        )
    finally:
      # Break cyclic Keras epoch iterator generators (such as
      # `_one_batch_ahead_iterator` on accelerators) so `tf.data` iterators
      # and background `PyFunc` worker threads shut down before interpreter
      # finalization. This reclaims them on normal return; if `model.fit`
      # raises, the propagating exception's traceback still references the
      # epoch iterator until the exception is cleared.
      gc.collect()
    model.summary(print_fn=logging.info)

    if not self._should_export_model():
      return
    task.export_model(model, self._model_dir)
    return history

  def evaluate(self, task: KerasTask) -> core.Logs:
    """Evaluates a Keras model."""
    if self.job_info is not None and self.job_info.eval_names:
      raise NotImplementedError(
          "`job_info.eval_names` is only supported in `continuous_eval` mode."
      )
    dataset = task.create_dataset(
        training=False, **self._maybe_get_dataset_kws(task)
    )
    model = task.create_model_for_eval(
        **self._maybe_get_model_kws(task, dataset)
    )

    # Run `self.eval_callbacks` first so weight-swapping callbacks (e.g. EMA)
    # take effect before task callbacks (e.g. corpus indexing) run
    # `on_test_begin`.
    callbacks = [*self.eval_callbacks, *task.create_eval_callbacks(model)]
    if keras.backend.backend() == "jax":
      [tb_cbk] = [
          cbk
          for cbk in self.eval_callbacks
          if isinstance(cbk, keras_utils.EpochSummaryCallback)
      ]
      epoch_start_time = time.time()
      try:
        history = model.evaluate(
            dataset,
            steps=self._steps_per_eval,
            callbacks=callbacks,
            return_dict=True,
        )
        epoch_dt = time.time() - epoch_start_time
      finally:
        gc.collect()
      steps_per_second = self._steps_per_eval / epoch_dt  # pyrefly: ignore[unsupported-operation]
      tb_cbk.on_epoch_end(
          0, self._val_logs(history, callbacks, steps_per_second)
      )
      return history

    try:
      return model.evaluate(
          dataset,
          steps=self._steps_per_eval,
          callbacks=callbacks,
      )
    finally:
      gc.collect()

  def train_and_evaluate(self, task: KerasTask) -> core.Logs:
    """Trains and evaluates a Keras model."""
    if (
        self._device_prefetch_depth
        or self._skip_batch_logs
        or self._fold_batch_leaves
        or self._zero_copy_batches
        or self._fold_state_max_leaf_size
    ):
      logging.warning(
          "device_prefetch_depth, skip_batch_logs, fold_batch_leaves,"
          " zero_copy_batches, fold_state_max_leaf_size and fold_step_logs only"
          " apply to `train`; ignoring them in `train_and_evaluate`."
      )
    train_dataset = task.create_dataset(
        training=True, **self._maybe_get_dataset_kws(task)
    )
    eval_dataset = task.create_dataset(
        training=False, **self._maybe_get_dataset_kws(task)
    )

    if self._steps_per_eval is not None:
      eval_dataset = eval_dataset.take(self._steps_per_eval)

    model = task.create_model(**self._maybe_get_model_kws(task, train_dataset))

    callbacks = [
        cbk
        for cbk in self.train_callbacks
        if not isinstance(cbk, keras_utils.TrainThroughputCallback)
    ]
    if len(callbacks) != len(self.train_callbacks):
      logging.warning(
          "TrainThroughputCallback only applies to `train`; skipping it in"
          " `train_and_evaluate`."
      )

    try:
      history = model.fit(
          train_dataset,
          validation_data=eval_dataset,
          epochs=self._train_epochs + 1,
          steps_per_epoch=self._steps_per_loop,
          # Explicitly set to None for deterministic evaluation.
          validation_steps=None,
          callbacks=callbacks,
          initial_epoch=1,
      )
    finally:
      gc.collect()
    model.summary(print_fn=logging.info)

    if not self._should_export_model():
      return
    task.export_model(model, self._model_dir)
    return history

  def evaluate_continuously(self, task: KerasTask) -> core.Logs | None:
    """Continuously evaluates a Keras model across one or more eval suites.

    When `self.job_info.eval_names` is non-empty, each suite is evaluated
    sequentially per checkpoint with summaries written under `logs/<eval_name>`.
    `task.create_model_for_eval` is called once using the first suite's dataset
    for `input_shapes`, and weights are restored once per checkpoint on the
    first suite, so all multiplexed suites must share the same model graph.

    Args:
      task: The Keras task to evaluate.

    Returns:
      The evaluation logs from the last evaluated suite of the final checkpoint,
      or `None` if no checkpoints were evaluated.
    """
    # This is typically used for a sidecar evaluation job.

    if keras.backend.backend() != "jax":
      raise NotImplementedError(
          "Continuous evaluation is only supported on the Jax backend."
      )

    default_eval_name = self._default_eval_name
    eval_names = (
        self.job_info.eval_names if self.job_info is not None else None
    ) or (default_eval_name,)
    suite_datasets = [
        (
            suite_name,
            task.create_dataset(
                training=False,
                **self._maybe_get_dataset_kws(task, eval_name=suite_name),
            ),
        )
        for suite_name in eval_names
    ]

    model = task.create_model_for_eval(
        **self._maybe_get_model_kws(task, suite_datasets[0][1]),
    )

    eval_suites = []
    for suite_name, suite_dataset in suite_datasets:
      # Keep the callbacks that subclasses add to `eval_callbacks`, and write
      # each suite's summaries to `logs/<suite_name>`.
      if suite_name == default_eval_name:
        suite_callbacks = self.eval_callbacks
      else:
        suite_callbacks = []
        for cbk in self.eval_callbacks:
          if isinstance(cbk, keras_utils.EpochSummaryCallback):
            suite_callbacks.append(self._epoch_summary_callback(suite_name))
          else:
            suite_callbacks.append(cbk)
      [suite_tb_cbk] = [
          cbk
          for cbk in suite_callbacks
          if isinstance(cbk, keras_utils.EpochSummaryCallback)
      ]
      eval_suites.append(
          (suite_name, suite_dataset, suite_callbacks, suite_tb_cbk)
      )

    def timeout_fn() -> bool:
      return tf.io.gfile.exists(self._marker_path)

    if self._steps_per_eval is not None:
      steps_msg = f"running {self._steps_per_eval} steps of evaluation..."
    else:
      steps_msg = "running complete evaluation..."

    checkpoint_version = self._checkpoint_version

    class _RestoreCallback(keras.callbacks.Callback):
      """Restores the model once on first success, then acts as a no-op.

      Keep the class name, `_checkpoint_dir`, and `_epoch` intact for
      callbacks inspecting preceding `CallbackList` entries on each suite.
      """

      def __init__(
          self,
          checkpoint_dir: str,
          epoch: int,
      ):
        super().__init__()
        self._checkpoint_dir = checkpoint_dir
        self._epoch = epoch
        self._restored = False

      def on_test_begin(self, logs: Mapping[str, Any] | None = None):
        if self._restored:
          return
        if checkpoint_version == keras_utils.CheckpointVersion.V1:
          keras_utils.restore_keras_model(
              model, self._checkpoint_dir, step=self._epoch
          )
        elif checkpoint_version in (
            keras_utils.CheckpointVersion.V2,
            keras_utils.CheckpointVersion.V3,
        ):
          # Like `restore_keras_model` for V1, sets `model._initial_epoch` to
          # `epoch + 1` for the eval callbacks that depend on the evaluated
          # checkpoint epoch.
          keras_utils.restore_keras_checkpoint(
              self._checkpoint_dir,
              model=model,
              epoch=self._epoch,
              restore_model_epoch=True,
          )
        else:
          raise ValueError(
              f"Unsupported checkpoint version: {checkpoint_version}"
          )
        self._restored = True

    task_callbacks = list(task.create_eval_callbacks(model))
    history = None
    for epoch in ocp.checkpoint_utils.checkpoints_iterator(
        self._checkpoint_dir,
        timeout=self._continuous_eval_timeout,
        timeout_fn=timeout_fn,
    ):
      restore_callback = _RestoreCallback(self._checkpoint_dir, epoch)
      try:
        for (
            suite_name,
            suite_dataset,
            suite_callbacks,
            suite_tb_cbk,
        ) in eval_suites:
          # Keep `restore_callback` before `suite_callbacks` as a no-op on later
          # suites so callbacks inspecting preceding entries in `CallbackList`
          # still see `_RestoreCallback` with `_checkpoint_dir` and `_epoch`.
          # Run `suite_callbacks` before `task_callbacks` so weight-swapping
          # callbacks (e.g. EMA) take effect before task callbacks run.
          callbacks = [restore_callback, *suite_callbacks, *task_callbacks]
          logging.info(
              "eval (%s) | epoch: % 6d | %s", suite_name, epoch, steps_msg
          )
          epoch_start_time = time.time()

          logging.info(
              "[Before] Memory usage:"
              f" {psutil.Process().memory_info().rss / 1024 ** 2:.1f} MB"
          )
          history = model.evaluate(
              suite_dataset,
              steps=self._steps_per_eval,
              callbacks=callbacks,
              return_dict=True,
          )

          logging.info(
              "[After] Memory usage:"
              f" {psutil.Process().memory_info().rss / 1024 ** 2:.1f} MB"
          )
          gc.collect()
          logging.info(
              "[After GC] Memory usage:"
              f" {psutil.Process().memory_info().rss / 1024 ** 2:.1f} MB"
          )
          epoch_dt = time.time() - epoch_start_time
          steps_per_second = self._steps_per_eval / epoch_dt  # pyrefly: ignore[unsupported-operation]

          suite_tb_cbk.on_epoch_end(
              epoch,
              self._val_logs(history, callbacks, steps_per_second),
          )
      except FileNotFoundError:
        logging.info("Checkpoint epoch: %s did not finish writing...", epoch)

    return history

  @classmethod
  def setup_experiment(cls, experiment_cfg: fdl.Config[core.Experiment]):
    # Disable Keras traceback filtering to get more informative stack traces.
    keras.config.disable_traceback_filtering()

    # Building the RNG seed and setting it globally before building the rest of
    # the experiment ensures that any random operations in `__init__` are also
    # deterministic. We do this before setting the distribution in case the
    # distribution uses random operations, for instance by overriding the seed
    # generator.
    if isinstance(experiment_cfg.trainer.rng_seed, fdl.Buildable):
      seed = fdl.build(experiment_cfg.trainer.rng_seed)
    else:
      seed = experiment_cfg.trainer.rng_seed
    keras.utils.set_random_seed(seed)

    # Building the distribution and setting it globally before building the
    # rest of the experiment ensures that any layers passed to the task are
    # constructed under the distribution.
    if (distribution_cfg := experiment_cfg.trainer.distribution) is not None:
      distribution = fdl.build(distribution_cfg)
      keras.distribution.set_distribution(distribution)

    # Set the threefry 2x32 key to be partitionable by default.
    jax.config.update("jax_threefry_partitionable", True)
