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
"""Checkpoint utilities for the SparseCore embedding tables of Keras models.

`jax_tpu_embedding` stacks, pads and mod-shards the SparseCore embedding tables
of `keras_rs.layers.DistributedEmbedding` (and their optimizer slots) for the
total number of SparseCores of the TPU topology (`global_device_count *
num_sc_per_device`), so both the shape and the row layout of a stacked variable
change across topologies (e.g. `glp=4x4` train vs. `glp=2x2` eval). This module
saves the topology of the stacked variables with the checkpoint, and reshards
them across topologies, so that checkpoints can be restored on another topology
than the one they were saved on.

SparseCore support:
- Supported: models with and without SparseCore-sharded embedding tables
  (tables placed on SparseCore and stacked by `jax_tpu_embedding`, see
  `has_sparsecore_tables`).
  - SparseCore-sharded tables are resharded when restored on another TPU
    topology than the one they were saved on (e.g. `glp=4x4` train vs.
    `glp=2x2` eval). Checkpoints with sparsecore-sharded tables but saved
    without `sparsecore_topology` can only be restored on the saving topology,
    and raise `ValueError` on another one.
  - Models without SparseCore-sharded tables, including embedding tables kept
    in HBM on TPUs with SparseCores, are saved and restored by Orbax as usual:
    they do not write `sparsecore_topology` on save and skip
    `prepare_sparsecore_restore` on restore.
- Not supported: restoring a checkpoint of a model with SparseCore-sharded
  tables into a model without them, or vice versa, since stacked SparseCore
  tables are not interchangeable with HBM `Embedding` variables. For example, a
  side eval on a TPU without SparseCores (e.g. `vlp`) cannot restore the
  checkpoints of a training job with SparseCore-sharded tables (e.g. on `glp`).
  To transfer only the shared dense weights between such V3 checkpoints, use
  `keras_utils.restore_partial_checkpoint` with the dense trainable variables.

TODO(b/576848327): Remove this module (and its `jax_tpu_embedding` dependency)
once keras_rs `DistributedEmbedding` supports resharding SparseCore tables and
optimizer slots across TPU topologies.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
import os
from typing import Any, NamedTuple

from absl import logging
from etils import epath
import jax
from jax.experimental import layout as jax_layout
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import embedding as jte_embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.lib.nn import table_stacking as jte_table_stacking
import keras
import numpy as np
import orbax.checkpoint as ocp

# Target padded byte size of one global vocabulary chunk during cross-topology
# SparseCore resharding. Accounts for TPU 128-lane minor-dimension padding so
# XLA temporary HBM stays bounded even for large, narrow stacked tables.
_RESHARD_CHUNK_TARGET_BYTES = 32 * 1024 * 1024
_TPU_MINOR_TILE_SIZE = 128

# Checkpoint item keys matching `keras_utils` (kept private here to avoid a
# circular dependency with `keras_utils`).
_STATE_CHECKPOINT_KEY = "state"
_TRAINABLE_VARIABLES_KEY = "trainable_variables"
_SHARED_VARIABLE_MAP_KEY = "shared_variable_map"
# Values of `keras_utils.CheckpointVersion` (a `StrEnum`) supported here.
_CHECKPOINT_VERSION_V2 = "v2"
_CHECKPOINT_VERSION_V3 = "v3"

# Optional checkpoint item key storing the source SparseCore topology
# (`num_shards` and `num_sc_per_device` per stacked table; see
# `sparsecore_topology`). Saved only for models with SparseCore tables and read
# on restore to unshard/unstack and reshard stacked tables when restoring on a
# different TPU topology.
# TODO(b/576848327): Remove once `keras_rs` `DistributedEmbedding` natively
# supports cross-topology resharding.
SPARSECORE_TOPOLOGY_KEY = "sparsecore_topology"


def settings_in_stack(
    table_stack: Sequence[embedding_spec.TableSpec],
    num_shards: int,
    num_sc_per_device: int,
) -> Mapping[str, embedding_spec.TableSettingInStack]:
  """Returns each table's `TableSettingInStack` for a SparseCore topology.

  Recomputes the row offsets and shard rotations that
  `jte_table_stacking.stack_tables` assigns to the tables of a stack for
  `num_shards` SparseCores, keeping the table order of the existing stack.
  `keras_rs.layers.DistributedEmbedding` stacks tables with the default
  `rotation=None`, which `stack_tables` resolves to `num_sc_per_device`.

  Args:
    table_stack: The stacked `TableSpec`s of one stack (for any topology).
    num_shards: The total number of SparseCores of the topology.
    num_sc_per_device: The number of SparseCores per chip of the topology.

  Returns:
    Table name to its setting in the stack for the topology.
  """
  ordered = sorted(
      table_stack, key=lambda spec: spec.setting_in_stack.row_offset_in_shard
  )
  first_setting = ordered[0].setting_in_stack
  _, table_to_padded_vocab_size = (
      jte_table_stacking.round_up_dim_and_vocab_size(
          {spec.name: spec for spec in ordered}, num_shards
      )
  )
  return jte_table_stacking.compute_table_to_setting_in_stack(
      stack_name=first_setting.stack_name,
      table_names=[spec.name for spec in ordered],
      padded_embedding_dim=first_setting.padded_embedding_dim,
      table_to_padded_vocab_size=table_to_padded_vocab_size,
      num_shards=num_shards,
      rotation=num_sc_per_device,
  )


def _chunk_logical_rows(
    src_num_shards: int,
    dst_num_shards: int,
    stack_dim: int,
    dtype: Any,
) -> int:
  """Returns a logical-row chunk size aligned to both SparseCore topologies.

  Because mod-sharding repeats every `lcm(src_num_shards, dst_num_shards)`
  logical rows, any multiple of that period maps an exact slice of source rows
  per shard to an exact slice of destination rows per shard.

  Args:
    src_num_shards: Number of SparseCore shards in the source topology.
    dst_num_shards: Number of SparseCore shards in the destination topology.
    stack_dim: Padded embedding dimension of the stacked table.
    dtype: Element dtype of the stacked tensor.

  Returns:
    Chunk size in logical rows, always a positive multiple of
    `lcm(src_num_shards, dst_num_shards)`.

  Raises:
    ValueError: If `src_num_shards`, `dst_num_shards`, or `stack_dim` is not
      positive.
  """
  if src_num_shards <= 0 or dst_num_shards <= 0 or stack_dim <= 0:
    raise ValueError(
        "Expected positive src_num_shards, dst_num_shards, and stack_dim, got"
        f" src_num_shards={src_num_shards}, dst_num_shards={dst_num_shards},"
        f" stack_dim={stack_dim}."
    )
  period = math.lcm(src_num_shards, dst_num_shards)
  # Account for TPU 128-lane minor-dimension padding so narrow tables stay
  # within `_RESHARD_CHUNK_TARGET_BYTES`.
  padded_dim = (
      math.ceil(stack_dim / _TPU_MINOR_TILE_SIZE) * _TPU_MINOR_TILE_SIZE
  )
  padded_row_bytes = padded_dim * np.dtype(dtype).itemsize
  max_rows = _RESHARD_CHUNK_TARGET_BYTES // padded_row_bytes
  return max(1, max_rows // period) * period


def _reshard_chunk(
    src_chunk: jax.Array,
    *,
    num_valid_rows: int,
    embedding_dim: int,
    src_rotation: int,
    dst_num_shards: int,
    dst_rotation: int,
) -> jax.Array:
  """Converts a `[src_shards, src_rows, stack_dim]` chunk to destination layout.

  Un-rotates and un-mod-shards `src_chunk` into logical rows, keeps the first
  `num_valid_rows` rows and `embedding_dim` columns, zero-pads to a multiple of
  `dst_num_shards` rows and `stack_dim` columns, and mod-shards and rotates for
  the destination topology.

  Args:
    src_chunk: Source shard chunk of shape `[src_shards, src_rows, stack_dim]`.
    num_valid_rows: Number of valid logical rows in `src_chunk`.
    embedding_dim: Unpadded embedding dimension of the logical table.
    src_rotation: Shard rotation of the table in the source stack.
    dst_num_shards: Number of SparseCore shards in the destination topology.
    dst_rotation: Shard rotation of the table in the destination stack.

  Returns:
    Destination shard chunk of shape `[dst_num_shards, dst_rows, stack_dim]`.
  """
  stack_dim = src_chunk.shape[-1]
  # Undo source shard rotation and mod-sharding (logical row `r` lives at
  # shard `(r % src_shards + src_rotation) % src_shards`, local row
  # `r // src_shards`), then drop any trailing source padding rows.
  unrotated = jnp.roll(src_chunk, -src_rotation, axis=0)
  logical = jnp.swapaxes(unrotated, 0, 1).reshape(-1, stack_dim)
  if logical.shape[0] > num_valid_rows:
    logical = logical[:num_valid_rows]

  # Strip source column padding (which may hold NaNs) and zero-pad rows to a
  # multiple of `dst_num_shards` and columns to `stack_dim`, preserving dtype.
  dst_rows_per_shard = math.ceil(num_valid_rows / dst_num_shards)
  row_pad = dst_rows_per_shard * dst_num_shards - num_valid_rows
  col_pad = stack_dim - embedding_dim
  if row_pad or col_pad:
    logical = jnp.pad(
        logical[:, :embedding_dim],
        ((0, row_pad), (0, col_pad)),
        constant_values=jnp.asarray(0, dtype=src_chunk.dtype),
    )

  # Re-apply mod-sharding and shard rotation for the destination topology.
  sharded = jnp.swapaxes(logical.reshape(-1, dst_num_shards, stack_dim), 0, 1)
  return jnp.roll(sharded, dst_rotation, axis=0)


@dataclasses.dataclass(frozen=True)
class _ReshardLayout:
  """Static 2D `shard_map` mesh and per-device geometry for a stack reshard.

  Attributes:
    mesh: 3D `("src", "sub", "rep")` device mesh for the reshard `shard_map`.
    src_num_shards: Total SparseCores in the source topology.
    dst_num_shards: Total SparseCores in the destination topology.
    stack_dim: Padded embedding dimension of the stacked table.
    src_rows_per_sc: Rows per SparseCore shard in the source stack.
    dst_rows_per_sc: Rows per SparseCore shard in the destination stack.
    src_groups: Mesh size along `"src"` (shards the source stack).
    sub_groups: Mesh size along `"sub"` (refines destination sharding).
    local_src_shards: Source SparseCore shards held per device.
    local_dst_shards: Destination SparseCore shards written per device.
    chunk_rows: Logical rows per full chunk (`lcm`-aligned to both topologies).
  """

  mesh: jax.sharding.Mesh
  src_num_shards: int
  dst_num_shards: int
  stack_dim: int
  src_rows_per_sc: int
  dst_rows_per_sc: int
  src_groups: int
  sub_groups: int
  local_src_shards: int
  local_dst_shards: int
  chunk_rows: int


def _build_reshard_layout(
    *,
    src_shape: tuple[int, ...],
    dst_stack_vocab_size: int,
    dtype: Any,
    src_num_shards: int,
    dst_num_shards: int,
    ref_sharding: jax.sharding.Sharding | None,
) -> _ReshardLayout:
  """Builds the `("src", "sub", "rep")` mesh and chunk geometry for resharding.

  Args:
    src_shape: Validated global 2D `(src_vocab_size, stack_dim)` source shape.
    dst_stack_vocab_size: Global padded vocabulary size of the destination.
    dtype: Element dtype of the stacked tensor.
    src_num_shards: Total number of SparseCores of the source topology.
    dst_num_shards: Total number of SparseCores of the destination topology.
    ref_sharding: Reference sharding whose devices define the reshard mesh, or
      None to fall back to the first device in `jax.devices()`.

  Returns:
    A `_ReshardLayout` with the factored mesh and per-device shard geometry.
  """
  if isinstance(ref_sharding, jax.sharding.NamedSharding):
    devices = ref_sharding.mesh.devices.reshape(-1)
  elif isinstance(ref_sharding, jax.sharding.Sharding):
    devices = np.array(
        sorted(ref_sharding.device_set, key=lambda device: device.id)
    )
  else:
    devices = np.array(jax.devices()[:1])

  num_devices = devices.size
  dst_groups = math.gcd(dst_num_shards, num_devices)
  # Factor `src_groups` through `dst_groups` (not `num_devices`) so `"src"`
  # divides `("src", "sub")` in `shard_map`.
  src_groups = math.gcd(src_num_shards, dst_groups)
  sub_groups = dst_groups // src_groups
  rep_groups = num_devices // dst_groups
  if num_devices > 1 and dst_groups == 1:
    logging.warning(
        "Cannot shard source or destination SparseCore stack across %d devices"
        " (src_num_shards=%d, dst_num_shards=%d, dst_groups=%d); replicating"
        " both stacks during chunked resharding.",
        num_devices,
        src_num_shards,
        dst_num_shards,
        dst_groups,
    )
  elif num_devices > 1 and src_groups == 1:
    logging.warning(
        "Cannot shard source SparseCore stack across %d devices"
        " (src_num_shards=%d, dst_num_shards=%d, dst_groups=%d); replicating"
        " source stack before chunked resharding.",
        num_devices,
        src_num_shards,
        dst_num_shards,
        dst_groups,
    )
  elif num_devices > 1 and (
      src_groups < num_devices or dst_groups < num_devices
  ):
    logging.info(
        "Partially sharding SparseCore reshard across %d devices:"
        " src_num_shards=%d -> %d src_groups (%dx replicated),"
        " dst_num_shards=%d -> %d dst_groups (%dx replicated).",
        num_devices,
        src_num_shards,
        src_groups,
        sub_groups * rep_groups,
        dst_num_shards,
        dst_groups,
        rep_groups,
    )

  src_vocab_size, stack_dim = src_shape
  mesh = jax.sharding.Mesh(
      devices.reshape(src_groups, sub_groups, rep_groups),
      ("src", "sub", "rep"),
  )
  return _ReshardLayout(
      mesh=mesh,
      src_num_shards=src_num_shards,
      dst_num_shards=dst_num_shards,
      stack_dim=stack_dim,
      src_rows_per_sc=src_vocab_size // src_num_shards,
      dst_rows_per_sc=dst_stack_vocab_size // dst_num_shards,
      src_groups=src_groups,
      sub_groups=sub_groups,
      local_src_shards=src_num_shards // src_groups,
      local_dst_shards=dst_num_shards // dst_groups,
      chunk_rows=_chunk_logical_rows(
          src_num_shards, dst_num_shards, stack_dim, dtype
      ),
  )


def _reshard_local_chunk(
    local_src: jax.Array,
    local_dst: jax.Array,
    *,
    layout: _ReshardLayout,
    dst_partition_idx: jax.Array,
    src_start: jax.Array | int,
    dst_start: jax.Array | int,
    num_valid_rows: int,
    embedding_dim: int,
    src_rotation: int,
    dst_rotation: int,
) -> jax.Array:
  """Gathers, reshards, and writes one vocabulary chunk into `local_dst`.

  Args:
    local_src: 2D `[local_src_shards * src_rows_per_sc, stack_dim]` shard.
    local_dst: 2D `[local_dst_shards * dst_rows_per_sc, stack_dim]` output.
    layout: Static mesh and shard geometry for this reshard.
    dst_partition_idx: Row-major `("src", "sub")` index in `[0, dst_groups)`.
    src_start: Starting row offset within each source SparseCore shard.
    dst_start: Starting row offset within each destination SparseCore shard.
    num_valid_rows: Static positive count of logical rows in this chunk.
    embedding_dim: Unpadded embedding dimension of the logical table.
    src_rotation: Shard rotation of the table in the source stack.
    dst_rotation: Shard rotation of the table in the destination stack.

  Returns:
    Updated 2D `local_dst` with this chunk written.
  """
  src_rows = math.ceil(num_valid_rows / layout.src_num_shards)
  dst_rows = math.ceil(num_valid_rows / layout.dst_num_shards)

  # Slice each local source shard and gather across `"src"` ->
  # `[src_num_shards, src_rows, stack_dim]` to bound communication and HBM.
  local_chunk = jax.vmap(
      lambda shard_idx: jax.lax.dynamic_slice(
          local_src,
          (shard_idx * layout.src_rows_per_sc + src_start, 0),
          (src_rows, layout.stack_dim),
      )
  )(jnp.arange(layout.local_src_shards))
  src_chunk = (
      jax.lax.all_gather(local_chunk, "src", axis=0, tiled=True)
      if layout.src_groups > 1
      else local_chunk
  )

  dst_chunk = _reshard_chunk(
      src_chunk,
      num_valid_rows=num_valid_rows,
      embedding_dim=embedding_dim,
      src_rotation=src_rotation,
      dst_num_shards=layout.dst_num_shards,
      dst_rotation=dst_rotation,
  )

  # Extract this partition's destination shards and update `local_dst`.
  local_dst_chunk = jax.lax.dynamic_slice(
      dst_chunk,
      (dst_partition_idx * layout.local_dst_shards, 0, 0),
      (layout.local_dst_shards, dst_rows, layout.stack_dim),
  )
  for shard_idx in range(layout.local_dst_shards):
    local_dst = jax.lax.dynamic_update_slice(
        local_dst,
        local_dst_chunk[shard_idx],
        (shard_idx * layout.dst_rows_per_sc + dst_start, 0),
    )
  return local_dst


def _reshard_local_table(
    local_src: jax.Array,
    local_dst: jax.Array,
    *,
    layout: _ReshardLayout,
    dst_partition_idx: jax.Array,
    spec: embedding_spec.TableSpec,
    src_setting: embedding_spec.TableSettingInStack,
) -> jax.Array:
  """Reshards one logical table from `local_src` into `local_dst` in chunks.

  Splits `spec.vocabulary_size` into `num_full_chunks` fixed-size chunks of
  `layout.chunk_rows` logical rows (a multiple of `lcm(src_num_shards,
  dst_num_shards)`, so per-shard row counts are exact inside `fori_loop`),
  followed by an optional tail remainder `rem_rows`.

  Args:
    local_src: This device's 2D source stack shard.
    local_dst: Running 2D destination stack shard; must be zero-initialized by
      the caller (per-table stack padding rows are not overwritten). Inside
      `jax.shard_map`, callers must pass `check_vma=False` (or pre-cast
      `local_dst` to match the varying manual axes of `local_src` and
      `dst_partition_idx`) so `fori_loop` carry VMA types match.
    layout: Static mesh and shard geometry for this reshard.
    dst_partition_idx: Row-major `("src", "sub")` index in `[0, dst_groups)`.
    spec: Destination `TableSpec` of the logical table to reshard.
    src_setting: Stacking offset and rotation of `spec` in the source stack.

  Returns:
    Updated 2D `local_dst` with `spec`'s rows populated.
  """
  dst_setting = spec.setting_in_stack
  num_full_chunks, rem_rows = divmod(spec.vocabulary_size, layout.chunk_rows)
  # `layout.chunk_rows` divides evenly by both `src_num_shards` and
  # `dst_num_shards`, so every full chunk advances per-shard offsets cleanly.
  chunk_src_rows = layout.chunk_rows // layout.src_num_shards
  chunk_dst_rows = layout.chunk_rows // layout.dst_num_shards

  def _step(
      acc: jax.Array,
      src_start: jax.Array | int,
      dst_start: jax.Array | int,
      num_valid_rows: int,
  ) -> jax.Array:
    return _reshard_local_chunk(
        local_src,
        acc,
        layout=layout,
        dst_partition_idx=dst_partition_idx,
        src_start=src_start,
        dst_start=dst_start,
        num_valid_rows=num_valid_rows,
        embedding_dim=spec.embedding_dim,
        src_rotation=src_setting.shard_rotation,
        dst_rotation=dst_setting.shard_rotation,
    )

  # Use `fori_loop` so HLO size stays O(1) per table instead of unrolling every
  # chunk into the compiled graph.
  if num_full_chunks > 0:
    local_dst = jax.lax.fori_loop(
        0,
        num_full_chunks,
        lambda i, acc: _step(
            acc,
            src_setting.row_offset_in_shard + i * chunk_src_rows,
            dst_setting.row_offset_in_shard + i * chunk_dst_rows,
            layout.chunk_rows,
        ),
        local_dst,
    )
  # Handle the trailing partial chunk separately because its static slice shape
  # (`rem_rows < layout.chunk_rows`) differs from the fixed `fori_loop` body.
  if rem_rows > 0:
    local_dst = _step(
        local_dst,
        src_setting.row_offset_in_shard + num_full_chunks * chunk_src_rows,
        dst_setting.row_offset_in_shard + num_full_chunks * chunk_dst_rows,
        rem_rows,
    )
  return local_dst


def reshard_stacked_array(
    stacked_array: jax.Array | np.ndarray,
    table_stack: Sequence[embedding_spec.TableSpec],
    *,
    src_num_shards: int,
    src_num_sc_per_device: int,
    dst_num_shards: int,
    dst_num_sc_per_device: int,
    out_sharding: jax.sharding.Sharding | jax_layout.Format,
) -> jax.Array:
  """Reshards a stacked SparseCore table or slot tensor across topologies.

  Uses a 2D `jax.shard_map` so both the source and destination stacks stay in
  their 2D `[local_rows, stack_dim]` device shards without reshaping full stacks
  to 3D, processing each logical table in bounded `lcm(src_num_shards,
  dst_num_shards)`-aligned vocabulary chunks so cross-device communication is
  scoped strictly to one small chunk at a time. Every process must call this in
  lockstep.

  `stacked_array` is consumed to reduce the peak memory usage: it is donated
  when its per-device shards have the size of the result's (otherwise XLA can't
  reuse its buffers), and deleted after the computation otherwise.

  Args:
    stacked_array: The `[stack_vocab_size, stack_embedding_dim]` stacked tensor
      as saved for the source topology, in SparseCore shard order.
    table_stack: The stacked `TableSpec`s of the stack for the destination
      topology.
    src_num_shards: The total number of SparseCores of the source topology.
    src_num_sc_per_device: The number of SparseCores per chip of the source
      topology.
    dst_num_shards: The total number of SparseCores of the destination topology.
    dst_num_sc_per_device: The number of SparseCores per chip of the destination
      topology.
    out_sharding: The sharding of the result, or its `jax_layout.Format` (e.g.
      the SparseCore `backend_layout` of `keras_rs`, so that the result already
      has the device layout of the SparseCore variables).

  Returns:
    The stacked tensor laid out for the destination topology.

  Raises:
    ValueError: If `table_stack`'s stacking layout differs from the recomputed
      destination layout, or `stacked_array.shape` does not match the source
      topology's stacked shape.
  """
  # TODO(b/576848327): Replace with keras_rs's cross-topology resharding once
  # supported.
  dst_settings = settings_in_stack(
      table_stack, dst_num_shards, dst_num_sc_per_device
  )
  for spec in table_stack:
    if spec.setting_in_stack != dst_settings[spec.name]:
      raise ValueError(
          f"Unexpected SparseCore stacking layout for table '{spec.name}':"
          f" {spec.setting_in_stack} != {dst_settings[spec.name]}. Cannot"
          " reshard the checkpoint across TPU topologies."
      )
  src_settings = settings_in_stack(
      table_stack, src_num_shards, src_num_sc_per_device
  )
  # Validate `stacked_array.shape` before entering `shard_map`, where a
  # mismatched row count would slice out of bounds or misalign shard offsets.
  expected_src_shape = (
      sum(setting.padded_vocab_size for setting in src_settings.values()),
      table_stack[0].setting_in_stack.padded_embedding_dim,
  )
  src_shape = tuple(int(dim) for dim in stacked_array.shape)
  if src_shape != expected_src_shape:
    raise ValueError(
        f"Unexpected source SparseCore stack shape {src_shape} for"
        f" src_num_shards={src_num_shards}; expected {expected_src_shape}."
    )

  dst_stack_vocab_size = table_stack[0].stacked_table_spec.stack_vocab_size
  dst_shape = (dst_stack_vocab_size, src_shape[-1])
  dst_sharding = (
      out_sharding.sharding
      if isinstance(out_sharding, jax_layout.Format)
      else out_sharding
  )
  # Derive the `shard_map` device mesh from `out_sharding` when available (or
  # `stacked_array.sharding` if `out_sharding` is `Format(None, None)`).
  is_jax_array = isinstance(stacked_array, jax.Array)
  ref_sharding = dst_sharding
  if not isinstance(ref_sharding, jax.sharding.Sharding) and is_jax_array:
    ref_sharding = stacked_array.sharding
  layout = _build_reshard_layout(
      src_shape=src_shape,
      dst_stack_vocab_size=dst_stack_vocab_size,
      dtype=stacked_array.dtype,
      src_num_shards=src_num_shards,
      dst_num_shards=dst_num_shards,
      ref_sharding=ref_sharding,
  )

  def _reshard_local(local_src: jax.Array) -> jax.Array:
    # Zero-initialize so destination padding rows beyond each table's written
    # range (up to its padded stack vocab size) stay zero.
    local_dst = jnp.zeros(
        (layout.local_dst_shards * layout.dst_rows_per_sc, layout.stack_dim),
        local_src.dtype,
    )
    # Row-major index in `[0, dst_groups)` matching `out_specs=("src", "sub")`.
    dst_partition_idx = jax.lax.axis_index(
        "src"
    ) * layout.sub_groups + jax.lax.axis_index("sub")
    for spec in table_stack:
      local_dst = _reshard_local_table(
          local_src,
          local_dst,
          layout=layout,
          dst_partition_idx=dst_partition_idx,
          spec=spec,
          src_setting=src_settings[spec.name],
      )
    return local_dst

  # Shard `local_src` along `"src"` (`src_groups` partitions) and `local_dst`
  # along `("src", "sub")` (`dst_groups` partitions), leaving `"rep"`
  # replicated; outer `jax.jit` applies any final `out_sharding`/layout.
  reshard_body = jax.shard_map(
      _reshard_local,
      mesh=layout.mesh,
      in_specs=jax.sharding.PartitionSpec("src", None),
      out_specs=jax.sharding.PartitionSpec(("src", "sub"), None),
      # `local_dst` starts unvarying (`jnp.zeros`) and gains `("src", "sub")`
      # variance via `dst_partition_idx`, which `check_vma=True` rejects.
      check_vma=False,
  )

  # XLA only reuses donated buffers of the size of the output buffers, and
  # warns and keeps the others alive.
  can_donate = (
      is_jax_array
      and isinstance(dst_sharding, jax.sharding.Sharding)
      and math.prod(stacked_array.sharding.shard_shape(src_shape))
      == math.prod(dst_sharding.shard_shape(dst_shape))
  )
  # Override any enclosing `jax.set_mesh(...)` context so `jax.shard_map` does
  # not reject the internal `("src", "sub", "rep")` mesh during tracing.
  with jax.set_mesh(layout.mesh):
    resharded = jax.jit(
        reshard_body,
        out_shardings=out_sharding,
        donate_argnums=0 if can_donate else (),
    )(stacked_array)  # pyrefly: ignore[bad-argument-type]
  if is_jax_array and not stacked_array.is_deleted():
    stacked_array.delete()
  return resharded


def row_sharding(
    sharding: jax.sharding.NamedSharding, num_rows: int
) -> jax.sharding.NamedSharding:
  """Returns a sharding of the rows of an array over the devices of `sharding`.

  `sharding` must shard the rows over all its devices. If `num_rows` is not
  divisible by the device count, the rows are split into
  `gcd(num_rows, device_count)` shards, each replicated on consecutive devices,
  instead of replicating the whole array on every device.

  Args:
    sharding: The sharding of the rows over all its devices.
    num_rows: The number of rows of the array.

  Returns:
    `sharding` if `num_rows` is divisible by its device count, else a sharding
    of the rows over a `("rows", "replicas")` mesh of the same devices.
  """
  devices = sharding.mesh.devices.reshape(-1)
  num_row_shards = math.gcd(num_rows, devices.size)
  if num_row_shards == devices.size:
    return sharding
  mesh = jax.sharding.Mesh(
      devices.reshape(num_row_shards, -1), ("rows", "replicas")
  )
  return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("rows"))


class SparseCoreLayerState(NamedTuple):
  """The SparseCore state of a `keras_rs.layers.DistributedEmbedding` layer.

  Attributes:
    config: The SparseCore lookup config of the layer (with `feature_specs`,
      `mesh` and `num_sc_per_device`).
    layout: The SparseCore `TensorLayout` of the stacked variables.
    table_and_slot_variables: The stacked table and slot variables by stack
      name.
  """

  config: Any
  layout: keras.distribution.TensorLayout
  table_and_slot_variables: Mapping[str, Any]


def sparsecore_layer_states(model: keras.Model) -> list[SparseCoreLayerState]:
  """Returns the SparseCore state of the SparseCore layers of `model`.

  Matches JAX `keras_rs.layers.DistributedEmbedding` layers with tables on
  SparseCore, including the one wrapped by `SparseCoreEmbeddings`, via the
  `"sparsecore"` key in `_placement_to_path_to_feature_config`. (TensorFlow
  `DistributedEmbedding` layers also populate `"sparsecore"` there without the
  JAX attributes below, but `sparsecore_checkpoint_utils` is JAX-only.)

  Args:
    model: The model being saved or restored. Must be built, along with all of
      its layers.

  Returns:
    The SparseCore state of each built SparseCore layer.

  Raises:
    ValueError: If `model` or any of its layers is not built, or if a built
      SparseCore layer is missing its SparseCore state.
  """
  states = []
  # pylint: disable-next=protected-access
  for layer in model._flatten_layers(include_self=True):
    if not getattr(layer, "built", False):
      raise ValueError(
          "All layers of `model` must be built before inspecting SparseCore"
          f" state, but layer '{layer.name}' ({type(layer).__name__}) is not"
          " built."
      )
    if "sparsecore" not in getattr(
        layer, "_placement_to_path_to_feature_config", {}
    ):
      continue
    config = getattr(layer, "_config", None)
    layout = getattr(layer, "_sparsecore_layout", None)
    table_and_slot_variables = getattr(layer, "_table_and_slot_variables", None)
    if config is None or layout is None or table_and_slot_variables is None:
      missing = [
          name
          for name, value in (
              ("_config", config),
              ("_sparsecore_layout", layout),
              ("_table_and_slot_variables", table_and_slot_variables),
          )
          if value is None
      ]
      raise ValueError(
          f"SparseCore layer '{layer.name}' has"
          " 'sparsecore' in `_placement_to_path_to_feature_config` but"
          f" is missing {missing}."
      )
    states.append(
        SparseCoreLayerState(config, layout, table_and_slot_variables)
    )
  return states


def has_sparsecore_tables(model: keras.Model) -> bool:
  """Returns whether `model` has embedding tables on SparseCore.

  Args:
    model: The model being saved or restored.

  Raises:
    ValueError: See `sparsecore_layer_states`.
  """
  return bool(sparsecore_layer_states(model))


def sparsecore_topology(model: keras.Model) -> dict[str, dict[str, int]]:
  """Returns the SparseCore topology of each stacked table of `model`.

  Saved with the checkpoint so that a restore on another TPU topology knows
  how the stacked tables (and their optimizer slots, which share the layout of
  their table) were sharded.

  Args:
    model: The model being saved.

  Returns:
    Stacked table variable path to `{"num_shards": ..., "num_sc_per_device":
    ...}`. Empty for models without SparseCore tables.

  Raises:
    ValueError: If two stacked tables have the same variable path (e.g. two
      SparseCore layers with the same name and stack names), or see
      `sparsecore_layer_states`.
  """
  topology = {}
  for state in sparsecore_layer_states(model):
    num_sc_per_device = int(state.config.num_sc_per_device)
    num_shards = int(state.config.mesh.devices.size) * num_sc_per_device
    for emb_vars in state.table_and_slot_variables.values():
      # V2 checkpoints store the variables in a list, so only this check
      # catches duplicate paths, whose topologies would overwrite each other.
      if emb_vars.table.path in topology:
        raise ValueError(
            "Duplicate SparseCore table variable path"
            f" '{emb_vars.table.path}'. Give the SparseCore layers unique"
            " names."
        )
      topology[emb_vars.table.path] = {
          "num_shards": num_shards,
          "num_sc_per_device": num_sc_per_device,
      }
  return topology


def sparsecore_topology_save_args(model: keras.Model) -> dict[str, Any]:
  """Returns the Orbax save args of `sparsecore_topology`, if any.

  Only models with SparseCore tables get the item, so the checkpoints of other
  models are unchanged.

  Args:
    model: The model being saved.

  Returns:
    `{SPARSECORE_TOPOLOGY_KEY: ocp.args.JsonSave(...)}` to merge into the Orbax
    `Composite` save args, or an empty dict for models without SparseCore
    tables.
  """
  topology = sparsecore_topology(model)
  if not topology:
    return {}
  return {
      SPARSECORE_TOPOLOGY_KEY: ocp.args.JsonSave(
          {SPARSECORE_TOPOLOGY_KEY: topology}
      )
  }


def saved_sparsecore_topology(
    checkpoint_path: str,
) -> dict[str, dict[str, int]] | None:
  """Returns the saved `sparsecore_topology`, or None if it wasn't saved.

  Args:
    checkpoint_path: Path to the checkpoint directory of one step.

  Returns:
    The `sparsecore_topology` saved with the checkpoint, or None if the
    checkpoint has no `SPARSECORE_TOPOLOGY_KEY` item (e.g. it was saved for a
    model without SparseCore tables).
  """
  topology_path = epath.Path(checkpoint_path) / SPARSECORE_TOPOLOGY_KEY
  if not topology_path.exists():
    return None
  checkpointer = ocp.Checkpointer(ocp.handlers.JsonCheckpointHandler())
  try:
    return checkpointer.restore(
        os.fspath(topology_path), args=ocp.args.JsonRestore()
    )[SPARSECORE_TOPOLOGY_KEY]
  finally:
    checkpointer.close()


def saved_trainable_metadata(
    model: keras.Model,
    checkpoint_path: str,
    version: str,
) -> tuple[dict[str, Any], dict[str, str]]:
  """Returns the checkpoint metadata of the model's trainable variables and aliases.

  Matches the saved trainable variables like the restore does: by path for V3
  checkpoints (following the aliases of shared variables), and by order for V2
  checkpoints. The checkpoint version must be passed explicitly (e.g. from the
  checkpoint manager or `keras_utils` version detection); it is never guessed
  from the structure of the saved metadata.

  Args:
    model: The model being restored.
    checkpoint_path: The resolved checkpoint directory path of one step.
    version: The `keras_utils.CheckpointVersion` of the checkpoint (a `StrEnum`,
      so its "v2"/"v3" string values are accepted too): `V3` for trainable
      variables keyed by path (saved by `KerasOrbaxCheckpointManagerV3`), or
      `V2` for trainable variables in a list (saved by
      `KerasOrbaxCheckpointManagerV2`). V1 checkpoints are not supported.

  Returns:
    A tuple of:
    - Variable path to its Orbax `ArrayMetadata`.
    - The V3 `shared_variable_map` (alias variable path to the canonical path it
      is stored under), or `{}` for V2 checkpoints or if none was saved.

  Raises:
    ValueError: If `version` is not V2 or V3, if the checkpoint metadata can't
      be read, if the checkpoint has no saved trainable variables, if the saved
      trainable variables don't have the layout of the checkpoint version, or
      if a V2 checkpoint has another number of trainable variables than the
      model. Without the metadata, the SparseCore tables can't be resharded,
      and restoring them as is would fail with a shape mismatch or silently
      load rows sharded for another topology.
  """
  if version not in (_CHECKPOINT_VERSION_V2, _CHECKPOINT_VERSION_V3):
    raise ValueError(
        f"Unsupported checkpoint version '{version}' for restoring the"
        " SparseCore tables across TPU topologies. Expected"
        f" '{_CHECKPOINT_VERSION_V2}' or '{_CHECKPOINT_VERSION_V3}'."
    )
  try:
    saved_trainable_meta, shared_var_map = _read_saved_trainable_meta(
        checkpoint_path, version
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise ValueError(
        f"Failed to read the metadata of the checkpoint in {checkpoint_path} to"
        " restore the SparseCore tables across TPU topologies."
    ) from e

  if saved_trainable_meta is None:
    raise ValueError(
        f"The checkpoint in {checkpoint_path} has no saved trainable variables"
        f" (no '{_STATE_CHECKPOINT_KEY}/{_TRAINABLE_VARIABLES_KEY}' item), so"
        " its SparseCore tables can't be restored across TPU topologies."
    )
  if version == _CHECKPOINT_VERSION_V3:
    return (
        _match_v3_trainable_metadata(
            model, saved_trainable_meta, shared_var_map, checkpoint_path
        ),
        shared_var_map,
    )
  else:
    return (
        _match_v2_trainable_metadata(
            model, saved_trainable_meta, checkpoint_path
        ),
        {},
    )


def _read_saved_trainable_meta(
    checkpoint_path: str, version: str
) -> tuple[Any | None, dict[str, str]]:
  """Reads the saved trainable variable metadata and shared variable map.

  Args:
    checkpoint_path: The resolved checkpoint directory path of one step.
    version: The `keras_utils.CheckpointVersion` of the checkpoint (V2 or V3).
      The shared variable map is only read for V3 checkpoints.

  Returns:
    A tuple of:
    - The metadata PyTree of the `trainable_variables` of the Orbax state item
      (a dict for V3 checkpoints, a list for V2 ones), or None if the
      checkpoint has no state item or no saved trainable variables.
    - The `shared_variable_map` of a V3 checkpoint (alias variable path to the
      canonical path it is stored under), or {} for V2 checkpoints, if it
      wasn't saved, or if there are no saved trainable variables.
  """
  state_dir = epath.Path(checkpoint_path) / _STATE_CHECKPOINT_KEY
  if not state_dir.exists():
    return None, {}
  saved_state_metadata = ocp.handlers.PyTreeCheckpointHandler().metadata(
      state_dir
  )
  saved_trainable_meta = saved_state_metadata.get(_TRAINABLE_VARIABLES_KEY)
  if saved_trainable_meta is None or version != _CHECKPOINT_VERSION_V3:
    return saved_trainable_meta, {}

  map_path = epath.Path(checkpoint_path) / _SHARED_VARIABLE_MAP_KEY
  if not map_path.exists():
    return saved_trainable_meta, {}
  checkpointer = ocp.Checkpointer(ocp.handlers.JsonCheckpointHandler())
  try:
    shared_var_map = checkpointer.restore(
        os.fspath(map_path), args=ocp.args.JsonRestore()
    )[_SHARED_VARIABLE_MAP_KEY]
  finally:
    checkpointer.close()
  return saved_trainable_meta, shared_var_map


def _match_v3_trainable_metadata(
    model: keras.Model,
    saved_trainable_meta: Any,
    shared_var_map: Mapping[str, str],
    checkpoint_path: str,
) -> dict[str, Any]:
  """Matches the saved trainable variables of a V3 checkpoint by path.

  Variables missing from the checkpoint are skipped. Shared variables are
  looked up under the canonical path they are stored under.

  Args:
    model: The model being restored.
    saved_trainable_meta: The saved trainable variable metadata, keyed by path.
    shared_var_map: Alias variable path to its canonical stored path.
    checkpoint_path: The checkpoint directory path, for error messages.

  Returns:
    Variable path to its Orbax `ArrayMetadata`.

  Raises:
    ValueError: If `saved_trainable_meta` is not keyed by path.
  """
  if not isinstance(saved_trainable_meta, Mapping):
    raise ValueError(
        f"Expected the V3 checkpoint in {checkpoint_path} to save its"
        " trainable variables keyed by path, but got"
        f" {type(saved_trainable_meta).__name__}."
    )
  meta_by_path = {}
  for var in model.trainable_variables:
    stored_path = var.path
    if stored_path not in saved_trainable_meta:
      stored_path = shared_var_map.get(var.path)
    if stored_path is not None and stored_path in saved_trainable_meta:
      meta_by_path[var.path] = saved_trainable_meta[stored_path]
  return meta_by_path


def _match_v2_trainable_metadata(
    model: keras.Model,
    saved_trainable_meta: Any,
    checkpoint_path: str,
) -> dict[str, Any]:
  """Matches the saved trainable variables of a V2 checkpoint by order.

  Args:
    model: The model being restored.
    saved_trainable_meta: The saved trainable variable metadata, in the order of
      `model.trainable_variables` when saved.
    checkpoint_path: The checkpoint directory path, for error messages.

  Returns:
    Variable path to its Orbax `ArrayMetadata`.

  Raises:
    ValueError: If `saved_trainable_meta` is not a list, or has another number
      of variables than the model.
  """
  if isinstance(saved_trainable_meta, Mapping) or not isinstance(
      saved_trainable_meta, Sequence
  ):
    raise ValueError(
        f"Expected the V2 checkpoint in {checkpoint_path} to save its"
        " trainable variables in a list, but got"
        f" {type(saved_trainable_meta).__name__}."
    )
  trainable_variables = model.trainable_variables
  if len(saved_trainable_meta) != len(trainable_variables):
    raise ValueError(
        f"The V2 checkpoint in {checkpoint_path} has"
        f" {len(saved_trainable_meta)} trainable variables, but the model has"
        f" {len(trainable_variables)}. V2 checkpoints are restored by variable"
        " order, so the model must have the same trainable variables."
    )
  return {
      var.path: meta
      for var, meta in zip(trainable_variables, saved_trainable_meta)
  }


class _RestoreValuePlaceholder:
  """Stands in for `keras.Variable._value` to restore a differently shaped value.

  Used by `prepare_sparsecore_restore` for SparseCore variables saved for
  another topology. The restore paths of `keras_utils` build the Orbax restore
  target from `var.value.shape`, `.dtype` and `.sharding`, so these attributes
  make Orbax restore the saved shape. They then call `var.value.delete()` to
  free each variable before restoring, which frees the replaced value. Until
  then, `abort_sparsecore_restore` can put the replaced value back.
  """

  __slots__ = ("shape", "dtype", "sharding", "original")

  def __init__(
      self,
      shape: tuple[int, ...],
      dtype: Any,
      sharding: jax.sharding.Sharding,
      original: jax.Array | None,
  ):
    self.shape = shape
    self.dtype = dtype
    self.sharding = sharding
    self.original = original

  def delete(self) -> None:
    if self.original is not None:
      self.original.delete()
      self.original = None


@dataclasses.dataclass(frozen=True)
class StackRestore:
  """How to restore one stacked SparseCore table and its optimizer slots.

  Attributes:
    variables: The stacked table variable followed by its slot variables.
    saved_shapes: The shape of each variable in the checkpoint.
    table_stack: The (destination) `TableSpec`s of the tables in the stack.
    layout: The SparseCore `TensorLayout` of the variables.
    src_num_shards: The number of SparseCores the checkpoint was saved with.
    src_num_sc_per_device: The SparseCores per chip it was saved with.
    dst_num_shards: The number of SparseCores of the current topology.
    dst_num_sc_per_device: The SparseCores per chip of the current topology.
  """

  variables: Sequence[keras.Variable]
  saved_shapes: Sequence[tuple[int, ...]]
  table_stack: Sequence[embedding_spec.TableSpec]
  layout: keras.distribution.TensorLayout
  src_num_shards: int
  src_num_sc_per_device: int
  dst_num_shards: int
  dst_num_sc_per_device: int

  @property
  def needs_reshard(self) -> bool:
    """Whether the checkpoint was saved for another SparseCore topology."""
    return (self.src_num_shards, self.src_num_sc_per_device) != (
        self.dst_num_shards,
        self.dst_num_sc_per_device,
    )


def _stack_shape(
    table_stack: Sequence[embedding_spec.TableSpec], num_shards: int
) -> tuple[int, int]:
  """Returns the shape of the stacked `table_stack` for `num_shards`."""
  _, table_to_padded_vocab_size = (
      jte_table_stacking.round_up_dim_and_vocab_size(
          {spec.name: spec for spec in table_stack}, num_shards
      )
  )
  return (
      sum(table_to_padded_vocab_size.values()),
      table_stack[0].setting_in_stack.padded_embedding_dim,
  )


def _plan_stack_restore(
    *,
    stack_name: str,
    feature_specs: Any,
    table_stacks: dict[str, Sequence[embedding_spec.TableSpec]],
    variables: Sequence[keras.Variable],
    saved_shapes: Sequence[tuple[int, ...]],
    layout: keras.distribution.TensorLayout,
    src_topology: Mapping[str, int] | None,
    dst_num_shards: int,
    dst_num_sc_per_device: int,
) -> StackRestore | None:
  """Validates saved stack shapes and returns a `StackRestore` if resharding is needed."""
  if src_topology is None:
    shapes = [tuple(var.shape) for var in variables]
    # If the topology wasn't saved, the stack can only be restored if its
    # shapes match the current ones.
    if list(saved_shapes) != shapes:
      raise ValueError(
          f"The SparseCore stack '{stack_name}' was saved with shapes"
          f" {list(saved_shapes)} but without its SparseCore topology, so"
          f" it can't be resharded for the current shapes {shapes}."
          " Restore it on the TPU topology it was saved on, and save it"
          " again with `KerasOrbaxCheckpointManagerV2/V3`."
      )
    logging.warning(
        "The SparseCore stack '%s' was saved without its SparseCore"
        " topology. Restoring it as is, assuming it was saved on the"
        " current one (%d SparseCores, %d per chip); if not, the restored"
        " SparseCore tables are wrong.",
        stack_name,
        dst_num_shards,
        dst_num_sc_per_device,
    )
    return None

  src_num_shards = int(src_topology["num_shards"])
  src_num_sc_per_device = int(src_topology["num_sc_per_device"])
  if (src_num_shards, src_num_sc_per_device) == (
      dst_num_shards,
      dst_num_sc_per_device,
  ):
    # Same topology: leave the stack untouched so Orbax restores it directly
    # (and raises ValueError if its shape changed).
    return None

  if not table_stacks:
    table_stacks.update(
        jte_table_stacking.get_table_stacks(
            jte_embedding.get_table_specs(feature_specs)
        )
    )
  table_stack = table_stacks[stack_name]
  # The stack can only be resharded if it holds the same tables, i.e. if its
  # saved shapes match the current tables stacked for `src_num_shards`.
  expected_shape = _stack_shape(table_stack, src_num_shards)
  if any(shape != expected_shape for shape in saved_shapes):
    raise ValueError(
        f"The SparseCore stack '{stack_name}' was saved with shapes"
        f" {list(saved_shapes)} for {src_num_shards} SparseCores, but its"
        f" current tables stacked for them have shape {expected_shape}. The"
        " tables of the stack changed since the checkpoint was saved."
    )
  return StackRestore(
      variables=variables,
      saved_shapes=saved_shapes,
      table_stack=table_stack,
      layout=layout,
      src_num_shards=src_num_shards,
      src_num_sc_per_device=src_num_sc_per_device,
      dst_num_shards=dst_num_shards,
      dst_num_sc_per_device=dst_num_sc_per_device,
  )


def plan_sparsecore_restore(
    model: keras.Model,
    trainable_metadata: Mapping[str, Any],
    saved_topology: Mapping[str, Mapping[str, int]] | None,
    shared_var_map: Mapping[str, str] | None = None,
) -> list[StackRestore]:
  """Returns the SparseCore stacks of `model` that must be resharded.

  Stacks saved for the current topology are skipped early so Orbax restores them
  as is without inspecting `TableSpec` stacking math. Stacks of checkpoints
  saved without their topology are restored as is if their shapes match.

  Args:
    model: The model being restored.
    trainable_metadata: Path of each trainable variable of `model` to its Orbax
      `ArrayMetadata` in the checkpoint.
    saved_topology: The `sparsecore_topology` saved with the checkpoint (see
      `saved_sparsecore_topology`), or None if it wasn't saved.
    shared_var_map: Optional V3 `shared_variable_map` mapping alias variable
      paths to the canonical stored paths used as keys in `saved_topology`.

  Raises:
    ValueError: If a stack saved with another shape has no saved topology, if
      the checkpoint has a saved topology but not for a stack, or if a saved
      stack doesn't hold the current tables of the stack.
  """
  sc_layer_states = sparsecore_layer_states(model)
  if not sc_layer_states or not trainable_metadata:
    return []
  if not model._jax_state_synced:  # pylint: disable=protected-access
    model.jax_state_sync()

  plans = []
  for state in sc_layer_states:
    dst_num_sc_per_device = state.config.num_sc_per_device
    dst_num_shards = state.config.mesh.devices.size * dst_num_sc_per_device
    table_stacks: dict[str, Sequence[embedding_spec.TableSpec]] = {}
    for stack_name, emb_vars in state.table_and_slot_variables.items():
      stored_meta = trainable_metadata.get(emb_vars.table.path)
      if stored_meta is None:
        continue
      src_topology = None
      if saved_topology is not None:
        src_topology = saved_topology.get(emb_vars.table.path)
        if src_topology is None and shared_var_map is not None:
          # `sparsecore_topology` is keyed only by the canonical `var.path` at
          # save time; resolve alias paths of shared SparseCore layers in V3
          # checkpoints through `shared_variable_map`.
          canonical_path = shared_var_map.get(emb_vars.table.path)
          if canonical_path is not None:
            src_topology = saved_topology.get(canonical_path)
        if src_topology is None:
          # E.g. the variable path changed since the checkpoint was saved.
          raise ValueError(
              "The checkpoint has no saved SparseCore topology for"
              f" {emb_vars.table.path}, only for"
              f" {sorted(saved_topology)}."
          )
      slot_vars = [
          v for v in keras.tree.flatten(emb_vars.slot) if v is not None
      ]
      variables = [emb_vars.table, *slot_vars]
      # Slots have the shape of their table.
      saved_shapes = [
          tuple(trainable_metadata.get(var.path, stored_meta).shape)
          for var in variables
      ]
      plan = _plan_stack_restore(
          stack_name=stack_name,
          feature_specs=state.config.feature_specs,
          table_stacks=table_stacks,
          variables=variables,
          saved_shapes=saved_shapes,
          layout=state.layout,
          src_topology=src_topology,
          dst_num_shards=dst_num_shards,
          dst_num_sc_per_device=dst_num_sc_per_device,
      )
      if plan is not None:
        plans.append(plan)
  return plans


def prepare_sparsecore_restore(
    model: keras.Model,
    checkpoint_path: str,
    version: str,
) -> list[StackRestore]:
  """Prepares the SparseCore tables of `model`, if any, for a cross-topology restore.

  The restore paths of `keras_utils` restore each variable into
  `jax.ShapeDtypeStruct(var.value.shape, ...)`, so restoring a checkpoint saved
  on another topology as is would fail with a shape mismatch, or load rows
  sharded for the wrong topology when the shapes happen to match.

  Call this before building the Orbax restore target and
  `finish_sparsecore_restore` after the restore. This first compares the
  checkpoint's saved SparseCore topology (see `sparsecore_topology`) with the
  current one and returns immediately when they match, without reading the
  checkpoint's state metadata. Otherwise, it reads the trainable variable
  metadata and, for each stacked variable saved with another shape, replaces its
  value with a placeholder of the saved shape so that Orbax restores the raw
  saved tensor. Stacks saved for the current topology are not touched.

  The current values are only freed when the restore paths delete the restored
  variables. If the restore fails before that, `abort_sparsecore_restore`
  undoes this; after that, the model must be rebuilt, like for any failed
  restore.

  Args:
    model: The model being restored.
    checkpoint_path: The resolved checkpoint directory path of one step.
    version: The `keras_utils.CheckpointVersion` of the checkpoint (V2 or V3),
      see `saved_trainable_metadata`. Only used if the checkpoint's state
      metadata must be read.

  Returns:
    The stacks to reshard, to pass to `finish_sparsecore_restore`.

  Raises:
    ValueError: See `saved_trainable_metadata` and `plan_sparsecore_restore`.
  """
  if not has_sparsecore_tables(model):
    return []
  saved_topology = saved_sparsecore_topology(checkpoint_path)
  if saved_topology is not None and saved_topology == sparsecore_topology(
      model
  ):
    return []
  trainable_metadata, shared_var_map = saved_trainable_metadata(
      model, checkpoint_path, version=version
  )
  if not trainable_metadata:
    return []
  plans = plan_sparsecore_restore(
      model, trainable_metadata, saved_topology, shared_var_map=shared_var_map
  )
  for plan in plans:
    sc_sharding = plan.layout.backend_layout.sharding
    for var, saved_shape in zip(plan.variables, plan.saved_shapes):
      # Restore the raw saved value instead of laying it out for the current
      # topology.
      var._layout = None  # pylint: disable=protected-access
      if saved_shape != tuple(var.shape):
        dtype = var.value.dtype
        sharding = row_sharding(sc_sharding, saved_shape[0])
        num_devices = sc_sharding.mesh.devices.size
        num_row_shards = sharding.mesh.devices.shape[0]
        if num_row_shards < num_devices:
          # TODO(b/577354074): Shard the saved rows unevenly instead, so that
          # every device holds 1/num_devices of the stack.
          logging.warning(
              "Restoring SparseCore variable %s with saved shape %s in %d row"
              " shards, each replicated on %d of the %d devices (%.2f GiB per"
              " device), since its rows are not divisible by the device count.",
              var.path,
              saved_shape,
              num_row_shards,
              num_devices // num_row_shards,
              num_devices,
              math.prod(saved_shape)
              * np.dtype(dtype).itemsize
              / num_row_shards
              / 2**30,
          )
        var._value = _RestoreValuePlaceholder(  # pylint: disable=protected-access
            shape=saved_shape,
            dtype=dtype,
            sharding=sharding,
            original=var.value,
        )
  return plans


def abort_sparsecore_restore(plans: Sequence[StackRestore]) -> None:
  """Undoes `prepare_sparsecore_restore` if the restore fails early.

  Only valid before the restore paths delete the restored variables.

  Args:
    plans: The result of `prepare_sparsecore_restore`.
  """
  for plan in plans:
    for var in plan.variables:
      value = var._value  # pylint: disable=protected-access
      if isinstance(value, _RestoreValuePlaceholder):
        var._value = value.original  # pylint: disable=protected-access
      var._layout = plan.layout  # pylint: disable=protected-access


def finish_sparsecore_restore(plans: Sequence[StackRestore]) -> None:
  """Reshards the restored SparseCore stacks for the current topology.

  Args:
    plans: The result of `prepare_sparsecore_restore`, after the restore.
  """
  for plan in plans:
    if plan.needs_reshard:
      # TODO(b/577354074): Validate the cross-topology restore on multi-host
      # TPU topologies (e.g. 16x16 train -> 2x4 eval and back).
      logging.info(
          "Resharding SparseCore stack %s (saved shape %s) from %d SparseCores"
          " (%d per chip) to %d (%d per chip) across %d processes.",
          plan.table_stack[0].stacked_table_spec.stack_name,
          plan.saved_shapes[0],
          plan.src_num_shards,
          plan.src_num_sc_per_device,
          plan.dst_num_shards,
          plan.dst_num_sc_per_device,
          jax.process_count(),
      )
    for var in plan.variables:
      var._layout = plan.layout  # pylint: disable=protected-access
      restored = var._value  # pylint: disable=protected-access
      if plan.needs_reshard or tuple(restored.shape) != tuple(var.shape):
        restored = reshard_stacked_array(
            restored,
            plan.table_stack,
            src_num_shards=plan.src_num_shards,
            src_num_sc_per_device=plan.src_num_sc_per_device,
            dst_num_shards=plan.dst_num_shards,
            dst_num_sc_per_device=plan.dst_num_sc_per_device,
            # The SparseCore `Format` (with its TPU tiling), so that
            # `var.assign` doesn't copy the resharded stack to relayout it.
            out_sharding=plan.layout.backend_layout,
        )
      var.assign(restored)
