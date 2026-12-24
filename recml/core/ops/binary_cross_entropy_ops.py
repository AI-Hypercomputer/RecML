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
"""Binary cross-entropy loss implementation with optimized memory footprint.

Provides unmaterialized chunked BCE (`cut_binary_cross_entropy`), sparse-target
BCE over materialized logits (`sparse_binary_cross_entropy_from_logits`), and
target deduplication (`unique_valid_targets`).
"""

from collections.abc import Callable
import dataclasses
import functools
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

EPS = 1e-8
_BYTES_IN_MB = 1024 * 1024

# Hyperparameters for Pallas VMEM budgeting and inner-loop tile sizing.
#
# _RESERVE_MB:
#   The safety headroom (in megabytes) subtracted from the live TPU's total
#   hardware VMEM capacity (pltpu.get_tpu_info().vmem_capacity_bytes) to derive
#   the usable Pallas allocation budget (_pallas_vmem_budget). TPU VMEM is
#   shared between user-declared scratch buffers and compiler-generated
#   artifacts. Subtracting 16 MB leaves 112 MB on 128 MB chips (TPU v5e and v6e)
#   and 48 MB on 64 MB chips (TPU v5p and TPU 7/GF) for large vocabulary blocks
#   while preventing compiler layout-assignment VMEM OOMs. On legacy 16 MB VMEM
#   chips where subtracting 16 MB would leave zero, _pallas_vmem_budget floors
#   at 16 MB.
#
# _TARGET_RATIO:
#   The fraction of available VMEM budget allocated to the sequence/token
#   dimension (N = batch * seq_len) in _max_safe_chunk_n when chip total VMEM
#   exceeds 32 MB. The conservative memory formula assumes triple-buffering
#   (1 load + 2 stores) across activations and gradient accumulators. Allocating
#   80% (0.8) maximizes chunk_n, allowing standard recommendation batches
#   to execute in a single Pallas kernel call without falling back to an outer
#   JAX scan loop. On <=32 MB chips, this falls back to _SMALL_VMEM_SHARE.
#
# _BLOCK_N:
#   The inner-loop token/sequence tile size in _bce_bwd_kernel. Default to 128
#   for hardware alignment: 128 matches the TPU vector lane width
#   (num_lanes = 128) across all TPU generations, ensuring slices along N map
#   directly to full vector registers without partial-lane edge masking. This
#   constant is only the fallback used when no TPU is attached; the live lane
#   width is read from tpu_info via _pallas_lane().
#
# VMEM tile inventory (_VOCAB_VMEM_TILES / _LOGIT_VMEM_TILES /
# _TOKEN_VMEM_TILES):
#   Counts of the live buffers the backward kernels keep in VMEM at once, so
#   that the sizing helpers below can derive block sizes from the chip's
#   reported VMEM capacity instead of byte products measured on one generation.
#   The buffer names are those of the baseline kernel (_bce_bwd_kernel_cutbce).
#   The FlashBCE kernel (_bce_bwd_kernel) keeps the same counts with one
#   de_banks / da_banks accumulator each; its three extra accumulator banks are
#   budgeted separately (see _POS_4BANK_VMEM_RATIO).
#   - _VOCAB_VMEM_TILES: per-block_v rows of width padded_d, namely the
#     embedding block (emb_ref), the gradient output block (d_emb_ref), the
#     float32 accumulator (d_emb_scratch) and the two staging buffers Mosaic
#     adds for the grid's double-buffered DMAs.
#   - _LOGIT_VMEM_TILES: per-block_v columns of height block_n, namely the
#     [block_n, block_v] logits intermediate plus the sigmoid, target-match and
#     gradient temporaries derived from it inside loop_body.
#   - _TOKEN_VMEM_TILES: per-token rows of width padded_d that stay resident
#     for the whole vocabulary grid: the activation block plus the two
#     d_act staging/accumulator buffers (1 load + 2 stores for baseline
#     d_act_partials or in-VMEM d_act accumulation).
#
# _VOCAB_VMEM_SHARE / _SMALL_VMEM_SHARE:
#   Fraction of the VMEM budget the vocabulary-side working set may claim. The
#   remainder is left for the token-side buffers and compiler temporaries. On
#   <=32 MB chips this drops to _SMALL_VMEM_SHARE because fixed compiler
#   overhead consumes a much larger fraction of a small VMEM.
#
# _MIN_CHUNK_TILES:
#   Floor on chunk_n, expressed in whole vector-lane tiles rather than a raw
#   element count: a smaller chunk cannot amortize kernel launch and DMA
#   dispatch overhead.

_RESERVE_MB: float = 16.0
_TARGET_RATIO: float = 0.8
_BLOCK_N: int = 128
# Bit-packing layout for SMEM positive-target entries: (local_v << 16) | tok.
_POS_TOKEN_BITS: int = 16
_POS_TOKEN_MASK: int = (1 << _POS_TOKEN_BITS) - 1
_POS_GROUP: int = 16
# Signed int32 upper half leaves 15 bits for local_v (max 32,768).
_MAX_PACKED_DIM: int = 1 << (31 - _POS_TOKEN_BITS)
# Cap SMEM positive list (int32 entries = N * L) at ~640 KB so pos_packed,
# pos_offsets, and pos_scale fit comfortably inside TPU 1 MiB SMEM.
_MAX_SMEM_POS_ENTRIES: int = 163_840
# Leave 12% VMEM headroom for compiler temporaries when allocating 3 extra
# VMEM accumulator banks for unrolled 4-bank positive-target updates.
_POS_4BANK_VMEM_RATIO: float = 0.88
_VOCAB_VMEM_TILES: int = 5
_LOGIT_VMEM_TILES: int = 4
_TOKEN_VMEM_TILES: int = 3
# Forward Pallas kernel has no d_emb/d_act scratch buffers: only double-buffered
# emb_ref (2), logits/softplus temporaries (2), and act_ref (1).
_FWD_VOCAB_VMEM_TILES: int = 2
_FWD_LOGIT_VMEM_TILES: int = 2
_FWD_TOKEN_VMEM_TILES: int = 1
_VOCAB_VMEM_SHARE: float = 0.5
_SMALL_VMEM_SHARE: float = 0.3
_MIN_CHUNK_TILES: int = 4


def _get_mxu_size() -> int:
  """Returns the MXU tile alignment size based on the active TPU generation."""
  if not any(d.platform == "tpu" for d in jax.devices()):
    return 128

  tpu_info = pltpu.get_tpu_info()
  chip = str(tpu_info.chip_version)
  match chip:
    case "v2" | "v3" | "v4" | "v4i" | "v5e" | "v5p":
      return 128
    case "v6e" | "7" | "7x" | "8i" | "8t":
      return 256
    case _:
      raise NotImplementedError(
          f"Unsupported TPU chip version: {chip}. Please explicitly verify MXU "
          "systolic dimensions and extend _get_mxu_size."
      )


def _auto_block_v(
    local_n: int, vocab_size: int, dtype: jax.typing.DTypeLike = jnp.float32
) -> int:
  """Automatically picks block_v for intermediate logits."""
  local_n = max(local_n, 1)

  # Scale target memory based on chip VMEM capacity:
  # - On <=32 MB chips (TPU v3/v4): target 4 MB to leave ample headroom.
  # - On 64 MB chips (TPU v5p, TPU 7): target 16 MB.
  # - On >=128 MB chips (TPU v5e, TPU v6e, TPU v8i, TPU v8t): target 32 MB.
  if any(d.platform == "tpu" for d in jax.devices()):
    vmem_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    if vmem_bytes <= 32 * _BYTES_IN_MB:
      target_bytes = 4 * _BYTES_IN_MB
    elif vmem_bytes <= 64 * _BYTES_IN_MB:
      target_bytes = 16 * _BYTES_IN_MB
    else:
      target_bytes = 32 * _BYTES_IN_MB
  else:
    target_bytes = 32 * _BYTES_IN_MB

  bytes_per_element = jnp.dtype(dtype).itemsize
  target_elements = target_bytes // bytes_per_element
  block_v = target_elements // local_n

  # Align to MXU systolic dimension (128 for legacy TPUs, 256 for TPU v6e+)
  mxu_size = _get_mxu_size()
  block_v = max(mxu_size, (block_v // mxu_size) * mxu_size)
  # Don't exceed vocab_size
  block_v = min(vocab_size, block_v)
  return block_v


def _auto_block_n(local_n: int, hidden: int) -> int:
  """Selects backward token tile size balancing MXU fill and VMEM headroom."""
  lane = _pallas_lane()
  # Only promote block_n above lane on 256x256 MXU chips (v6e / TPU7x+) with
  # sufficient VMEM headroom; 128x128 MXU chips (v5e/v5p) gain no MXU fill from
  # larger block_n while paying higher logit-tile VMEM pressure.
  if _get_mxu_size() < 256 or _pallas_vmem_budget() < 48 * _BYTES_IN_MB:
    return lane
  if hidden <= 128 and 512 <= local_n <= 16_384 and local_n % 512 == 0:
    return 512
  if local_n >= 256 and local_n % 256 == 0:
    return 256
  return lane


def _get_sharding(x: jt.ArrayLike) -> jax.sharding.Sharding | None:
  if hasattr(x, "sharding"):
    return x.sharding
  if hasattr(x, "aval") and hasattr(x.aval, "sharding"):
    return x.aval.sharding
  return None


def _check_not_partially_manual(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> None:
  """Raises if `mesh` mixes manual and non-manual axes."""
  if 0 < len(mesh.manual_axes) < len(mesh.axis_names):
    raise NotImplementedError(
        "Partially-manual shard_map meshes mixing manual and non-manual axes"
        f" are not supported; got {mesh}."
    )


def _has_non_manual_axes(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> bool:
  """Returns whether the active mesh has non-manual axes."""
  ctx_mesh = jax.sharding.get_abstract_mesh()
  effective = ctx_mesh if not ctx_mesh.empty else mesh
  _check_not_partially_manual(effective)
  if effective is not mesh:
    _check_not_partially_manual(mesh)
  return not effective.empty and not effective.manual_axes


def _token_shard_count(
    x: jt.Float[jt.Array, "... D"],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    spec: jax.sharding.PartitionSpec | None = None,
) -> int | None:
  """Returns how many ways the token axes of `x` are sharded, or None."""
  ctx_mesh = jax.sharding.get_abstract_mesh()
  if not ctx_mesh.empty and not _has_non_manual_axes(ctx_mesh):
    return 1
  if mesh is None or spec is None:
    sharding = _get_sharding(x)
    if not isinstance(sharding, jax.sharding.NamedSharding):
      return None
    mesh, spec = sharding.mesh, sharding.spec
  if mesh.empty:
    return None
  if not _has_non_manual_axes(mesh):
    return 1

  # A PartitionSpec may be shorter than `x.ndim`; trailing axes are unsharded.
  factor = 1
  for axis in tuple(spec)[: x.ndim - 1]:
    if axis is None:
      continue
    for name in axis if isinstance(axis, tuple) else (axis,):
      if name not in mesh.shape:  # e.g. PartitionSpec.UNCONSTRAINED
        return None
      factor *= mesh.shape[name]

  if factor == 1 and isinstance(x, jax.core.Tracer):
    return None
  return factor


def _local_tokens(
    x: jt.Float[jt.Array, "... D"],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    spec: jax.sharding.PartitionSpec | None = None,
) -> int:
  """Estimates the number of logits rows a single device holds."""
  n = int(np.prod(x.shape[:-1]))
  shards = _token_shard_count(x, mesh, spec)
  if shards is None:
    shards = jax.device_count()
  return max(n // shards, 1)


def _local_vocab(
    embeddings: jt.Float[jt.Array, "V D"],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    emb_spec: jax.sharding.PartitionSpec | None = None,
) -> int:
  """Estimates the number of vocabulary rows a single device holds."""
  vocab = embeddings.shape[0]
  if mesh is None or emb_spec is None:
    sharding = _get_sharding(embeddings)
    if isinstance(sharding, jax.sharding.NamedSharding):
      mesh = mesh or sharding.mesh
      emb_spec = emb_spec or sharding.spec
  if mesh is None or emb_spec is None or not _has_non_manual_axes(mesh):
    return vocab
  axis0 = tuple(emb_spec)[0] if len(emb_spec) > 0 else None
  if axis0 is None:
    return vocab
  factor = 1
  for name in axis0 if isinstance(axis0, tuple) else (axis0,):
    if name not in mesh.shape:
      return vocab
    factor *= mesh.shape[name]
  return max(vocab // factor, 1)


def _replicate_hidden_dim(
    x: jt.Float[jt.Array, "... D"],
) -> jt.Float[jt.Array, "... D"]:
  """Replicates the hidden dimension of the input tensor if sharded."""
  sharding = _get_sharding(x)
  if isinstance(sharding, jax.sharding.NamedSharding):
    mesh = sharding.mesh
    if _has_non_manual_axes(mesh):
      spec = sharding.spec
      new_spec_list = list(spec) + [None] * (x.ndim - len(spec))
      if new_spec_list:
        new_spec_list[-1] = None
      new_spec = jax.sharding.PartitionSpec(*new_spec_list)
      return jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, new_spec)
      )
  return x


@dataclasses.dataclass(frozen=True)
class BCEConfig:
  """Configuration for the binary cross-entropy loss.

  This config is passed as a static (non-differentiable) argument to the
  `jax.custom_vjp` wrapped loss, so it is immutable and hashable.

  Attributes:
    block_v: Vocabulary-axis block size used to chunk the logits computation so
      the full ``[N, V]`` logits matrix is never materialized.
    block_n: Sequence/token-axis (``N = B * seq_len``) tile size of the Pallas
      backward kernel inner loop.
    compute_metrics: Whether the forward pass also accumulates the TP, FP, FN
      and TN counts alongside the loss.
    use_pallas: Whether to use the Pallas TPU kernels for the backward pass
      (and forward pass when `use_pallas_fwd=True`). If False, a pure JAX
      implementation is used instead.
    mesh: Optional device mesh describing how the inputs are sharded. Used
      together with `act_spec` and `emb_spec` to shard the backward pass; if
      None, the sharding is inferred from the input arrays.
    act_spec: Optional partition spec of the activations, of the same rank as
      the activations.
    emb_spec: Optional partition spec of the embeddings. Sharding along the
      hidden dimension ``D`` is not supported.
    global_vocab: Size of the full vocabulary. Under `_bce_bwd_sharded` the
      backward helpers run inside a `shard_map` and only observe this shard's
      slice of the embedding table, but the forward pass normalizes the loss by
      the full vocabulary, so the backward must use this value rather than
      ``embeddings.shape[0]``.
    optimize_large_l: Whether to use the target-free vocabulary pass + sparse
      positive-target correction. Defaults to False.
    force_bwd_block_v: Whether to force the backward pass to use `block_v`
      directly (aligned to lane width and capped by vocabulary size) instead of
      clamping to `_max_safe_block_v`. The Pallas forward kernel always sizes
      its own `block_v`. Defaults to False.
    use_pallas_fwd: Whether to use the 2D pipelined Pallas forward kernel on
      TPU v5+ instead of the baseline XLA `lax.scan` forward. Defaults to False.
    accumulate_d_act_in_vmem: Whether to accumulate `d_activations` across
      vocabulary blocks in VMEM inside the Pallas backward kernel instead of
      materializing `[v_blocks, N, D]` `d_act_partials` in HBM. Defaults to
      False.
    fuse_bwd_pos_correction: Whether to fuse sparse positive-target gradient
      updates into the Pallas backward kernel via SMEM-bucketed VMEM updates
      (requires `accumulate_d_act_in_vmem=True` and `optimize_large_l=True`).
      Defaults to False.
    use_balanced_block_v: Whether `_effective_block_v` searches balanced
      vocabulary divisors to minimize tail padding. Defaults to False.
    use_sublane_vocab_alignment: Whether the Pallas kernels read the table
      without padding its rows to `v_blocks * block_v` (see
      `_table_hbm_rows`). Defaults to False.
    compact_active_rows: Whether `cut_binary_cross_entropy` runs the kernels
      only on the rows that its `weights` or `row_mask` mark active (see
      `_cut_binary_cross_entropy_compacted`). Defaults to False.

  Raises:
    ValueError: If `fuse_bwd_pos_correction=True` without
      `accumulate_d_act_in_vmem=True`.
  """

  block_v: int
  block_n: int = _BLOCK_N
  compute_metrics: bool = False
  use_pallas: bool = True
  global_vocab: int | None = None
  optimize_large_l: bool = False
  force_bwd_block_v: bool = False
  use_pallas_fwd: bool = False
  accumulate_d_act_in_vmem: bool = False
  fuse_bwd_pos_correction: bool = False
  use_balanced_block_v: bool = False
  use_sublane_vocab_alignment: bool = False
  compact_active_rows: bool = False

  # Sharding specs for VJP backward pass optimization
  mesh: jax.sharding.Mesh | None = None
  act_spec: jax.sharding.PartitionSpec | None = None
  emb_spec: jax.sharding.PartitionSpec | None = None

  def __post_init__(self):
    if self.fuse_bwd_pos_correction and not self.accumulate_d_act_in_vmem:
      raise ValueError(
          "`fuse_bwd_pos_correction=True` requires"
          " `accumulate_d_act_in_vmem=True`."
      )


def unique_valid_targets(
    targets: jt.Integer[jt.Array, "... L"],
    vocab: int,
) -> tuple[jt.Integer[jt.Array, "... L"], jt.Bool[jt.Array, "... L"]]:
  """Sorts target indices along the last axis and masks unique in-bounds ids.

  Args:
    targets: Integer ids of shape ``[..., L]`` (rank ``>= 1``). Ids outside
      ``[0, vocab)`` and duplicates are masked out.
    vocab: Positive integer vocabulary size (booleans are rejected).

  Returns:
    Tuple ``(safe_targets, valid_pos)`` of shape ``[..., L]``. ``safe_targets``
    is sorted ascending along the last axis with invalid or duplicate entries
    replaced by ``0`` (widening integer dtypes narrower than 32 bits to
    ``int32``); ``valid_pos`` is ``True`` only for each unique in-bounds
    id's first slot.

  Raises:
    ValueError: If ``vocab`` is not a positive integer (including booleans), or
      ``targets`` is not an integer array with rank ``>= 1``.
  """
  is_int_vocab = isinstance(vocab, (int, np.integer)) and not isinstance(
      vocab, (bool, np.bool_)
  )
  if not is_int_vocab or vocab <= 0:
    raise ValueError(f"`vocab` must be a positive integer, got {vocab!r}.")
  vocab = int(vocab)
  targets_arr = jnp.asarray(targets)
  if targets_arr.ndim < 1 or not jnp.issubdtype(targets_arr.dtype, jnp.integer):
    raise ValueError(
        "`targets` must be an integer array with rank >= 1, got"
        f" shape={targets_arr.shape}, dtype={targets_arr.dtype}."
    )
  # Widen narrow ints so `sorted_t < vocab` cannot wrap when vocab exceeds max.
  if targets_arr.dtype.itemsize < 4:
    targets_arr = targets_arr.astype(jnp.int32)
  sorted_t = jnp.sort(targets_arr, axis=-1)
  valid_pos = (sorted_t >= 0) & (sorted_t < vocab)
  if sorted_t.shape[-1] > 1:
    is_first = jnp.ones_like(valid_pos[..., :1])
    valid_pos &= jnp.concatenate(
        [is_first, sorted_t[..., 1:] != sorted_t[..., :-1]], axis=-1
    )
  return jnp.where(valid_pos, sorted_t, 0), valid_pos


def _fwd_pos_correction(
    activations_2d: jt.Float[jt.Array, "N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets_2d: jt.Int[jt.Array, "N L"],
    loss_diff_fn: (
        Callable[[jt.Float[jt.Array, "N L"]], jt.Float[jt.Array, "N L"]] | None
    ) = None,
) -> tuple[
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N"],
]:
  """Returns (delta_loss_sum, tp_pos, num_pos) for positive targets."""
  safe_t, valid_pos = unique_valid_targets(targets_2d, embeddings.shape[0])
  pos_logits = jnp.einsum(
      "nd,nld->nl",
      activations_2d,
      embeddings[safe_t],
      preferred_element_type=jnp.float32,
      precision=jax.lax.Precision.DEFAULT,
  )
  delta = -pos_logits if loss_diff_fn is None else loss_diff_fn(pos_logits)
  delta_loss_sum = jnp.sum(jnp.where(valid_pos, delta, 0.0), axis=-1)
  tp_pos = jnp.sum((pos_logits > 0.0) & valid_pos, axis=-1).astype(jnp.float32)
  num_pos = jnp.sum(valid_pos, axis=-1).astype(jnp.float32)
  return delta_loss_sum, tp_pos, num_pos


def _bce_fwd_chunk(
    activations_2d: jt.Float[jt.Array, "N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets_2d: jt.Int[jt.Array, "N L"],
    j: jt.Int[jt.Array, ""],
    block_v: int,
    vocab: int,
) -> tuple[
    jt.Float[jt.Array, "N"],
    jt.Float[jt.Array, "N block_v"],
    jt.Bool[jt.Array, "N block_v"],
    jt.Bool[jt.Array, "block_v"],
]:
  """Computes logits and base fused BCE loss for a single vocabulary chunk."""
  if block_v > vocab:
    raise ValueError(
        f"block_v ({block_v}) must not exceed the vocabulary size ({vocab});"
        " callers must clamp block_v before chunking."
    )
  actual_start = jnp.maximum(0, jnp.minimum(j * block_v, vocab - block_v))
  emb_chunk = jax.lax.dynamic_slice_in_dim(embeddings, actual_start, block_v)
  logits = jax.lax.dot(
      activations_2d,
      emb_chunk,
      dimension_numbers=(((1,), (1,)), ((), ())),
      preferred_element_type=jnp.float32,
      precision=jax.lax.Precision.DEFAULT,
  )

  chunk_indices = actual_start + jnp.arange(block_v)
  valid_mask = chunk_indices >= j * block_v
  # Fused BCE Loss: BCE(x, y) = BCE(x, 0) - y * x
  loss_zero = jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits)))

  n = activations_2d.shape[0]
  targets_chunk = jnp.zeros((n, block_v), dtype=jnp.bool_)
  rel_targets = targets_2d - actual_start
  chunk_cols = jnp.arange(block_v)[None, :]
  for l_idx in range(targets_2d.shape[-1]):
    targets_chunk = targets_chunk | (
        rel_targets[:, l_idx : l_idx + 1] == chunk_cols
    )

  loss_chunk = loss_zero - targets_chunk * logits
  loss_chunk = loss_chunk * valid_mask[None, :]
  loss_sum = jnp.sum(loss_chunk, axis=-1)
  return loss_sum, logits, targets_chunk, valid_mask


_FwdOut = (
    tuple[
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
    ]
    | jt.Float[jt.Array, "... B N"]
)


def _pad_2d(
    x: jax.Array, rows: int, cols: int, pad_val: int | float = 0
) -> jax.Array:
  """Pads a 2D array to `(rows, cols)`, returning `x` unchanged if exact."""
  r_pad, c_pad = rows - x.shape[0], cols - x.shape[1]
  if r_pad == 0 and c_pad == 0:
    return x
  return jnp.pad(x, ((0, r_pad), (0, c_pad)), constant_values=pad_val)


def _table_hbm_rows(
    config: BCEConfig, vocab: int, block_v: int, v_blocks: int
) -> int:
  """Returns the number of table rows the Pallas kernels are given in HBM.

  Padding the table to a whole number of `block_v` tiles copies it, and so
  does padding it by a few rows. With `use_sublane_vocab_alignment`, a table
  of at least `block_v` rows is therefore passed as it is. The last tile then
  reaches past the end of the table, and the kernels mask the rows at and
  after `vocab`.

  Args:
    config: Configuration of the kernels.
    vocab: Number of rows of the table.
    block_v: Vocabulary tile size of the kernel.
    v_blocks: Number of vocabulary tiles.

  Returns:
    The row count to pad the table to. Equal to `vocab` when no copy is
    needed.
  """
  if config.use_sublane_vocab_alignment and not _pallas_interpret():
    return max(vocab, block_v)
  return v_blocks * block_v


def _prepare_pallas_targets(
    targets_2d: jax.Array,
    labels: int,
    padded_n: int,
    block_n: int,
    num_sublanes: int,
    is_2d_grid: bool,
) -> tuple[jax.Array | None, pl.BlockSpec | None]:
  """Transposes and pads `[N, labels]` targets for Pallas VMEM streaming."""
  if labels <= 0:
    return None, None
  l_padded = max(num_sublanes, pl.align_to(labels, num_sublanes))
  tgt_t = jnp.transpose(targets_2d[:, :labels], (1, 0))
  tgt_padded = _pad_2d(tgt_t, l_padded, padded_n, -1).astype(jnp.int32)
  idx_map = (lambda i, j: (0, i)) if is_2d_grid else (lambda v: (0, 0))
  return tgt_padded, pl.BlockSpec((l_padded, block_n), idx_map)


def _match_tile_targets(
    tgt_sub: jax.Array, col_ids: jax.Array, labels: int, tile_n: int
) -> jax.Array:
  """Returns boolean `[tile_n, block_v]` mask matching positive target IDs."""
  y_true = jnp.zeros((tile_n, col_ids.shape[1]), dtype=jnp.bool_)
  for l_idx in range(labels):
    y_true = y_true | (tgt_sub[l_idx : l_idx + 1, :].T == col_ids)
  return y_true


def _select_block_n(n: int, max_block_n: int, lane: int) -> int:
  """Picks the largest tile in {512, 256, lane} <= max_block_n dividing `n`."""
  if n < lane:
    return lane
  for candidate in (512, 256, lane):
    if candidate <= max_block_n and candidate >= lane and n % candidate == 0:
      return candidate
  return lane


def _bce_fwd_kernel(
    act_ref: jax.Ref,
    emb_ref: jax.Ref,
    tgt_ref: jax.Ref | None,
    out_refs: tuple[jax.Ref, ...],
    scratch_refs: tuple[jax.Ref, ...],
    *,
    chunk_n: int,
    fwd_block_n: int,
    block_v: int,
    v_blocks: int,
    vocab: int,
    labels: int,
    compute_metrics: bool,
) -> None:
  """2D-tiled Pallas TPU forward kernel with full-block MXU/VPU pipelining."""
  j = pl.program_id(1)
  num_sublanes = scratch_refs[0].shape[0]

  @pl.when(j == 0)
  def _init_accumulators():
    z = jnp.zeros(scratch_refs[0].shape, jnp.float32)
    for ref in scratch_refs:
      ref[...] = z

  n_sub_blocks = chunk_n // fwd_block_n
  col_ids = j * block_v + jax.lax.broadcasted_iota(jnp.int32, (1, block_v), 1)
  valid_v = col_ids < vocab if vocab % block_v != 0 else None
  emb_block = (
      jnp.where(valid_v.T, emb_ref[...], 0.0)
      if valid_v is not None
      else emb_ref[...]
  )

  def n_loop_body(nc: jax.Array, _: None) -> None:
    n_slice = pl.ds(nc * fwd_block_n, fwd_block_n)

    def _acc(ref: jax.Ref, vals_1d: jax.Array) -> None:
      ref[:, n_slice] = ref[:, n_slice] + jnp.broadcast_to(
          vals_1d[None, :], (num_sublanes, fwd_block_n)
      )

    logits = jax.lax.dot(
        act_ref[n_slice, :],
        emb_block,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.DEFAULT,
    )
    loss_chunk = jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits)))

    y_true = None
    if labels > 0:
      assert tgt_ref is not None
      y_true = _match_tile_targets(
          tgt_ref[:, n_slice], col_ids, labels, fwd_block_n
      )
      loss_chunk = loss_chunk - jnp.where(y_true, logits, 0.0)

    if valid_v is not None:
      loss_chunk = jnp.where(valid_v, loss_chunk, 0.0)
    _acc(scratch_refs[0], jnp.sum(loss_chunk, axis=-1))
    if not compute_metrics:
      return

    preds = (logits > 0.0) & valid_v if valid_v is not None else (logits > 0.0)
    if labels == 0:
      _acc(scratch_refs[1], jnp.sum(preds, axis=-1).astype(jnp.float32))
      return

    assert y_true is not None
    tgt_masked = y_true & valid_v if valid_v is not None else y_true
    tp = tgt_masked & preds
    tn_raw = ~(tgt_masked | preds)
    tn = tn_raw & valid_v if valid_v is not None else tn_raw
    for ref, m in zip(scratch_refs[1:], (tp, preds ^ tp, tgt_masked ^ tp, tn)):
      _acc(ref, jnp.sum(m, axis=-1).astype(jnp.float32))

  if n_sub_blocks == 1:
    n_loop_body(jnp.int32(0), None)
  else:
    jax.lax.fori_loop(0, n_sub_blocks, n_loop_body, None)

  @pl.when(j == v_blocks - 1)
  def _store_outputs():
    for out_ref, scratch_ref in zip(out_refs, scratch_refs):
      out_ref[...] = scratch_ref[...]


def _bce_fwd_pallas(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
) -> _FwdOut:
  """Computes forward BCE loss and optional metrics using a 2D Pallas kernel."""
  batch, seq_len, hidden = activations.shape
  vocab = embeddings.shape[0]
  n = batch * seq_len
  lane, num_sublanes = _pallas_lane(), _pallas_sublane()

  labels = 0 if config.optimize_large_l else targets.shape[-1]
  num_outs = 1 if not config.compute_metrics else (2 if labels == 0 else 5)
  est_block_n = _select_block_n(pl.align_to(max(n, lane), lane), 512, lane)
  padded_d, block_v = _fwd_effective_block_v(
      config, hidden, vocab, est_block_n
  )
  max_chunk_n = _max_safe_fwd_chunk_n(
      _pallas_vmem_budget(),
      padded_d,
      block_v,
      est_block_n,
      labels=labels,
      num_outs=num_outs,
  )
  chunk_n = (
      pl.align_to(max(n, lane), lane)
      if n <= max_chunk_n
      else _balanced_chunk_n(n, max_chunk_n)
  )
  n_outer = (n + chunk_n - 1) // chunk_n
  padded_n = n_outer * chunk_n
  # Keep `block_v` fixed to the size `chunk_n` was budgeted against (lowering
  # `fwd_block_n` only shrinks logit tiles and never increases VMEM pressure).
  fwd_block_n = _select_block_n(chunk_n, est_block_n, lane)
  v_blocks = (vocab + block_v - 1) // block_v
  vocab_hbm = _table_hbm_rows(config, vocab, block_v, v_blocks)

  activations_2d = jnp.reshape(activations, (n, hidden))
  targets_2d = jnp.reshape(targets, (n, -1))
  activations_padded = _pad_2d(activations_2d, padded_n, padded_d)
  embeddings_padded = _pad_2d(embeddings, vocab_hbm, padded_d)
  targets_padded, tgt_spec = _prepare_pallas_targets(
      targets_2d, labels, padded_n, chunk_n, num_sublanes, is_2d_grid=True
  )

  vec_shape = jax.ShapeDtypeStruct((num_sublanes, padded_n), jnp.float32)
  vec_spec = pl.BlockSpec((num_sublanes, chunk_n), lambda i, j: (0, i))
  vec_vmem = pltpu.VMEM((num_sublanes, chunk_n), jnp.float32)

  (outs,) = pl.pallas_call(
      functools.partial(
          _bce_fwd_kernel,
          chunk_n=chunk_n,
          fwd_block_n=fwd_block_n,
          block_v=block_v,
          v_blocks=v_blocks,
          vocab=vocab,
          labels=labels,
          compute_metrics=config.compute_metrics,
      ),
      out_shape=((vec_shape,) * num_outs,),
      grid=(n_outer, v_blocks),
      in_specs=(
          pl.BlockSpec((chunk_n, padded_d), lambda i, j: (i, 0)),
          pl.BlockSpec((block_v, padded_d), lambda i, j: (j, 0)),
          tgt_spec,
      ),
      out_specs=((vec_spec,) * num_outs,),
      scratch_shapes=((vec_vmem,) * num_outs,),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          vmem_limit_bytes=_pallas_vmem_budget(),
      ),
      interpret=_pallas_interpret(),
  )(activations_padded, embeddings_padded, targets_padded)

  loss_final = outs[0][0, :n]
  if not config.compute_metrics:
    if config.optimize_large_l:
      loss_final += _fwd_pos_correction(
          activations_2d, embeddings, targets_2d
      )[0]
    return jnp.reshape(loss_final, (batch, seq_len))

  if labels == 0:
    fp_zero = outs[1][0, :n]
    delta_loss, tp_final, num_pos = _fwd_pos_correction(
        activations_2d, embeddings, targets_2d
    )
    loss_final = loss_final + delta_loss
    fp_final = fp_zero - tp_final
    fn_final = num_pos - tp_final
    tn_final = (float(vocab) - fp_zero) - fn_final
    metrics = (loss_final, tp_final, fp_final, fn_final, tn_final)
  else:
    metrics = tuple(o[0, :n] for o in outs)
  loss_out, tp_out, fp_out, fn_out, tn_out = (
      jnp.reshape(m, (batch, seq_len)) for m in metrics
  )
  return (loss_out, tp_out, fp_out, fn_out, tn_out)


def _bce_fwd_local(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
) -> (
    tuple[
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
    ]
    | jt.Float[jt.Array, "B N"]
):
  """Computes the sum of Loss(x_v, target_v) over all V block-wise, and metrics."""
  if (
      config.use_pallas
      and config.use_pallas_fwd
      and _supports_pallas_sublane_gather()
  ):
    return _bce_fwd_pallas(config, activations, embeddings, targets)

  block_v = config.block_v
  batch, seq_len, hidden = activations.shape
  vocab = embeddings.shape[0]

  n = batch * seq_len
  # NOMUTANTS -- v_blocks is calculated from block_v and vocab.
  v_blocks = int(np.ceil(vocab / block_v))

  activations_2d = jnp.reshape(activations, (n, hidden))
  targets_2d = jnp.reshape(targets, (n, -1))
  scan_targets = targets_2d[:, :0] if config.optimize_large_l else targets_2d

  if config.compute_metrics:

    def v_body(
        carry: tuple[jt.Float[jt.Array, "N"], ...],
        j: jt.Int[jt.Array, ""],
    ) -> tuple[tuple[jt.Float[jt.Array, "N"], ...], None]:
      loss_acc, tp_acc, fp_acc, fn_acc, tn_acc = carry
      loss_sum, logits, targets_chunk, valid_mask = _bce_fwd_chunk(
          activations_2d, embeddings, scan_targets, j, block_v, vocab
      )

      predictions_chunk = (logits > 0.0) & valid_mask[None, :]
      targets_chunk = targets_chunk & valid_mask[None, :]

      tp_chunk = targets_chunk & predictions_chunk
      fp_chunk = predictions_chunk ^ tp_chunk
      fn_chunk = targets_chunk ^ tp_chunk
      tn_chunk = valid_mask[None, :] & (~(targets_chunk | predictions_chunk))

      tp_sum = jnp.sum(tp_chunk, axis=-1).astype(jnp.float32)
      fp_sum = jnp.sum(fp_chunk, axis=-1).astype(jnp.float32)
      fn_sum = jnp.sum(fn_chunk, axis=-1).astype(jnp.float32)
      tn_sum = jnp.sum(tn_chunk, axis=-1).astype(jnp.float32)

      return (
          loss_acc + loss_sum,
          tp_acc + tp_sum,
          fp_acc + fp_sum,
          fn_acc + fn_sum,
          tn_acc + tn_sum,
      ), None

    init = (
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.float32),
    )
    (loss_final, tp_final, fp_final, fn_final, tn_final), _ = jax.lax.scan(
        v_body, init, jnp.arange(v_blocks)
    )
    if config.optimize_large_l:
      delta_loss, tp_final, num_pos = _fwd_pos_correction(
          activations_2d, embeddings, targets_2d
      )
      loss_final = loss_final + delta_loss
      fp_final = fp_final - tp_final
      fn_final = num_pos - tp_final
      tn_final = tn_final - fn_final
    return (
        jnp.reshape(loss_final, (batch, seq_len)),
        jnp.reshape(tp_final, (batch, seq_len)),
        jnp.reshape(fp_final, (batch, seq_len)),
        jnp.reshape(fn_final, (batch, seq_len)),
        jnp.reshape(tn_final, (batch, seq_len)),
    )
  else:

    def v_body_no_metrics(
        loss_acc: jt.Float[jt.Array, "N"],
        j: jt.Int[jt.Array, ""],
    ) -> tuple[jt.Float[jt.Array, "N"], None]:
      loss_sum, _, _, _ = _bce_fwd_chunk(
          activations_2d, embeddings, scan_targets, j, block_v, vocab
      )
      return loss_acc + loss_sum, None

    init = jnp.zeros((n,), dtype=jnp.float32)
    loss_final, _ = jax.lax.scan(v_body_no_metrics, init, jnp.arange(v_blocks))
    if config.optimize_large_l:
      loss_final = (
          loss_final
          + _fwd_pos_correction(activations_2d, embeddings, targets_2d)[0]
      )
    return jnp.reshape(loss_final, (batch, seq_len))


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _cut_binary_cross_entropy(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
) -> (
    tuple[
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"],
    ]
    | jt.Float[jt.Array, "... B N"]
):
  """Computes the non-differentiable path of cut BCE loss and metrics."""
  outputs, _ = _cut_binary_cross_entropy_fwd(
      config, activations, embeddings, targets
  )
  return outputs


def _run_fwd_unsharded(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
) -> _FwdOut:
  """Runs `_bce_fwd_local` on per-shard 3D or 4D inputs."""
  # `_bce_fwd_local` is written against a 3D `[B, N, D]` array: it unpacks
  # exactly three dims and flattens `[B, N]` into the `N` rows of the blocked
  # matmul. 4D `[X, B, N, D]` inputs are therefore mapped rather than reshaped
  # to `[X * B, N, D]`, which keeps the shared-targets case (3D `[B, N, L]`
  # alongside 4D activations) a plain `in_axes=None` instead of an explicit
  # broadcast. The two spellings cost the same memory: vmap vectorizes, so one
  # chunk of logits is a single `[X, B * N, block_v]` buffer rather than `X`
  # separate `[B * N, block_v]` tiles, exactly as a reshape to `[X * B, N, D]`
  # would give `[X * B * N, block_v]`. `block_v` is budgeted against those
  # `X * B * N` rows (see `_local_tokens`); vmap does not sequence the `X`
  # slices.
  if activations.ndim == 4:
    if targets.ndim == 3:
      targets_in_axis = None
    else:
      targets_in_axis = 0
    fwd_vmap = jax.vmap(
        functools.partial(_bce_fwd_local, config),
        in_axes=(0, None, targets_in_axis),
    )
    return fwd_vmap(activations, embeddings, targets)
  return _bce_fwd_local(config, activations, embeddings, targets)


def _bce_fwd_sharded(
    config: BCEConfig,
    replicated_activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
) -> _FwdOut:
  """Sharding-aware dispatcher wrapping Pallas forward in `jax.shard_map`."""
  _check_not_partially_manual(jax.sharding.get_abstract_mesh())
  if (
      not config.use_pallas
      or not config.use_pallas_fwd
      or not _supports_pallas_sublane_gather()
  ):
    return _run_fwd_unsharded(
        config, replicated_activations, embeddings, targets
    )

  mesh, act_spec = config.mesh, config.act_spec
  if mesh is None or act_spec is None:
    act_sh, emb_sh = _get_sharding(replicated_activations), _get_sharding(
        embeddings
    )
    if isinstance(act_sh, jax.sharding.NamedSharding) and _has_non_manual_axes(
        act_sh.mesh
    ):
      mesh, act_spec = act_sh.mesh, act_sh.spec
    elif isinstance(
        emb_sh, jax.sharding.NamedSharding
    ) and _has_non_manual_axes(emb_sh.mesh):
      mesh, act_spec = emb_sh.mesh, jax.sharding.PartitionSpec()

  if mesh is None or act_spec is None or not _has_non_manual_axes(mesh):
    return _run_fwd_unsharded(
        config, replicated_activations, embeddings, targets
    )

  pad_axes = (None,) * (replicated_activations.ndim - len(act_spec))
  full_act = tuple(act_spec) + pad_axes
  local_act_spec = jax.sharding.PartitionSpec(*(full_act[:-1] + (None,)))
  local_tgt_spec = (
      local_act_spec
      if targets.ndim == replicated_activations.ndim
      else jax.sharding.PartitionSpec(*local_act_spec[1:])
  )
  rep_emb_spec = jax.sharding.PartitionSpec()
  embeddings_rep = jax.lax.with_sharding_constraint(
      embeddings, jax.sharding.NamedSharding(mesh, rep_emb_spec)
  )
  pos_out_spec = jax.sharding.PartitionSpec(*local_act_spec[:-1])
  out_specs = (pos_out_spec,) * 5 if config.compute_metrics else pos_out_spec
  return jax.shard_map(
      functools.partial(_run_fwd_unsharded, config),
      mesh=mesh,
      in_specs=(local_act_spec, rep_emb_spec, local_tgt_spec),
      out_specs=out_specs,
      check_vma=False,
  )(replicated_activations, embeddings_rep, targets)


def _cut_binary_cross_entropy_fwd(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
) -> tuple[
    tuple[
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
        jt.Float[jt.Array, "B N"],
    ]
    | jt.Float[jt.Array, "B N"],
    tuple[
        jt.Float[jt.Array, "B N D"],
        jt.Float[jt.Array, "V D"],
        jt.Int[jt.Array, "B N L"],
    ],
]:
  """Computes forward mode of cut BCE loss."""
  replicated_activations = _replicate_hidden_dim(activations)
  res = _bce_fwd_sharded(config, replicated_activations, embeddings, targets)
  vocab_size = embeddings.shape[0]
  if isinstance(res, tuple):
    loss_y0, tp, fp, fn, tn = res
    losses = loss_y0 * (1.0 / vocab_size)
    return (losses, tp, fp, fn, tn), (
        activations,
        embeddings,
        targets,
    )
  else:
    losses = res * (1.0 / vocab_size)
    return losses, (
        activations,
        embeddings,
        targets,
    )


def _cut_binary_cross_entropy_bwd(
    config: BCEConfig,
    res: tuple[
        jt.Float[jt.Array, "... B N D"],
        jt.Float[jt.Array, "V D"],
        jt.Int[jt.Array, "... B N L"],
    ],
    d_outputs: (
        tuple[
            jt.Float[jt.Array, "... B N"],
            jt.Float[jt.Array, "... B N"],
            jt.Float[jt.Array, "... B N"],
            jt.Float[jt.Array, "... B N"],
            jt.Float[jt.Array, "... B N"],
        ]
        | jt.Float[jt.Array, "... B N"]
    ),
) -> tuple[
    jt.Float[jt.Array, "... B N D"],
    jt.Float[jt.Array, "V D"],
    None,
]:
  """Computes the backward mode of cut BCE loss."""
  if isinstance(d_outputs, tuple):
    d_losses = d_outputs[0]
  else:
    d_losses = d_outputs
  activations, embeddings, targets = res
  d_activations, d_embeddings = _bce_bwd_sharded(
      config, d_losses, activations, embeddings, targets
  )
  return d_activations, d_embeddings, None


_cut_binary_cross_entropy.defvjp(
    _cut_binary_cross_entropy_fwd, _cut_binary_cross_entropy_bwd
)


def _compact_n_buckets(n_total: int) -> tuple[int, ...]:
  """Returns MXU-aligned active-row capacity buckets ending at `n_total`."""
  unit = _get_mxu_size()
  if n_total <= unit:
    return (n_total,)
  candidates = []
  for frac in (4, 2):
    c = ((n_total // frac + unit - 1) // unit) * unit
    if unit <= c < n_total and (not candidates or c > candidates[-1]):
      candidates.append(c)
  candidates.append(n_total)
  return tuple(candidates)


def _gather_active_rows(
    act_2d: jt.Float[jt.Array, "N D"],
    tgt_2d: jt.Int[jt.Array, "N L"],
    active: jt.Bool[jt.Array, "N"],
    cap_n: int,
    n_total: int,
) -> tuple[
    jt.Int[jt.Array, "C"], jt.Float[jt.Array, "C D"], jt.Int[jt.Array, "C L"]
]:
  """Gathers up to `cap_n` active rows, padding unused slots with zeros / -1."""
  active_idx = jnp.nonzero(active, size=cap_n, fill_value=n_total)[0]
  # Give unused slots distinct out-of-range row ids, so that scattering back
  # with `unique_indices=True` never sees a repeated index.
  active_idx = jnp.where(
      active_idx < n_total,
      active_idx,
      n_total + jnp.arange(cap_n, dtype=active_idx.dtype),
  )
  act_c = act_2d.at[active_idx].get(mode="fill", fill_value=0)
  tgt_c = tgt_2d.at[active_idx].get(mode="fill", fill_value=-1)
  return active_idx, act_c, tgt_c


def _make_compacted_bucket_configs(
    config: BCEConfig,
    n_buckets: tuple[int, ...],
    vocab_size: int,
    hidden: int,
    *,
    explicit_block_v: int | None,
    explicit_block_n: int | None,
) -> dict[int, BCEConfig]:
  """Builds per-bucket `BCEConfig` instances shared across fwd and bwd."""
  bucket_configs: dict[int, BCEConfig] = {}
  for cap_n in n_buckets:
    eff_block_v = (
        _auto_block_v(cap_n, vocab_size)
        if explicit_block_v is None
        else min(explicit_block_v, vocab_size)
    )
    if explicit_block_n is None:
      eff_block_n = (
          _auto_block_n(cap_n, hidden)
          if config.compact_active_rows
          else _pallas_lane()
      )
    else:
      eff_block_n = explicit_block_n
    # Re-evaluate the positive-fusion crossover at each bucket's compacted
    # token count `cap_n`, so smaller buckets can still fuse positive updates
    # when `vocab_size < 64 * local_n` but `vocab_size >= 64 * cap_n`.
    eff_fuse_pos = config.fuse_bwd_pos_correction or (
        config.compact_active_rows
        and config.optimize_large_l
        and config.accumulate_d_act_in_vmem
        and not _prefers_xla_pos_correction(cap_n, vocab_size)
    )
    bucket_configs[cap_n] = dataclasses.replace(
        config,
        block_v=eff_block_v,
        block_n=eff_block_n,
        compute_metrics=False,
        global_vocab=vocab_size,
        mesh=None,
        act_spec=None,
        emb_spec=None,
        fuse_bwd_pos_correction=eff_fuse_pos,
    )
  return bucket_configs


def _compacted_local_fwd(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    active_mask: jt.Bool[jt.Array, "B N"],
    *,
    explicit_block_v: int | None,
    explicit_block_n: int | None,
) -> tuple[jt.Float[jt.Array, "B N"], jt.Int[jt.Array, ""]]:
  """Forward pass of compacted Cut BCE; returns `(losses, bkt_idx)`."""
  b, n, hidden = activations.shape
  n_total = b * n
  max_l = targets.shape[-1]
  vocab_size = embeddings.shape[0]
  n_buckets = _compact_n_buckets(n_total)
  buckets_arr = jnp.asarray(n_buckets, dtype=jnp.int32)
  bucket_configs = _make_compacted_bucket_configs(
      config,
      n_buckets,
      vocab_size,
      hidden,
      explicit_block_v=explicit_block_v,
      explicit_block_n=explicit_block_n,
  )

  act_2d = jnp.reshape(activations, (n_total, hidden))
  tgt_2d = jnp.reshape(targets, (n_total, max_l))
  active = jnp.reshape(active_mask, (n_total,))
  num_active = jnp.sum(active, dtype=jnp.int32)
  bkt_idx = jnp.searchsorted(buckets_arr, num_active, side="left")

  def _make_fwd_branch(cap_n: int):
    cfg = bucket_configs[cap_n]

    def _branch(args):
      e_s, a2, t2, act_mask = args
      if cap_n == n_total:
        loss_y0 = _bce_fwd_local(cfg, a2[None, :, :], e_s, t2[None, :, :])
        losses = loss_y0[0] * (1.0 / vocab_size)
        return jnp.where(act_mask, losses, jnp.zeros_like(losses))

      active_idx, act_c, tgt_c = _gather_active_rows(
          a2, t2, act_mask, cap_n, n_total
      )
      loss_y0 = _bce_fwd_local(cfg, act_c[None, :, :], e_s, tgt_c[None, :, :])
      losses_c = loss_y0[0] * (1.0 / vocab_size)
      return (
          jnp.zeros((n_total,), dtype=losses_c.dtype)
          .at[active_idx]
          .set(losses_c, mode="drop", unique_indices=True)
      )

    return _branch

  fwd_branches = tuple(_make_fwd_branch(cn) for cn in n_buckets)
  losses_1d = jax.lax.switch(
      bkt_idx, fwd_branches, (embeddings, act_2d, tgt_2d, active)
  )
  return jnp.reshape(losses_1d, (b, n)), bkt_idx


def _compacted_local_bwd(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    active_mask: jt.Bool[jt.Array, "B N"],
    bkt_idx: jt.Int[jt.Array, ""],
    d_losses: jt.Float[jt.Array, "B N"],
    *,
    explicit_block_v: int | None,
    explicit_block_n: int | None,
) -> tuple[jt.Float[jt.Array, "B N D"], jt.Float[jt.Array, "V D"]]:
  """Backward pass of compacted Cut BCE using saved `bkt_idx`."""
  b, n, hidden = activations.shape
  n_total = b * n
  max_l = targets.shape[-1]
  vocab_size = embeddings.shape[0]
  n_buckets = _compact_n_buckets(n_total)
  bucket_configs = _make_compacted_bucket_configs(
      config,
      n_buckets,
      vocab_size,
      hidden,
      explicit_block_v=explicit_block_v,
      explicit_block_n=explicit_block_n,
  )

  act_2d = jnp.reshape(activations, (n_total, hidden))
  tgt_2d = jnp.reshape(targets, (n_total, max_l))
  active = jnp.reshape(active_mask, (n_total,))
  dl_1d = jnp.where(
      active,
      jnp.reshape(d_losses, (n_total,)),
      jnp.zeros((n_total,), d_losses.dtype),
  )

  def _make_bwd_branch(cap_n: int):
    cfg = bucket_configs[cap_n]

    def _branch(args):
      e_s, a2, t2, act_mask, dl = args
      if cap_n == n_total:
        d_act_3d, d_emb = _bce_bwd_sharded(
            cfg, dl[None, :], a2[None, :, :], e_s, t2[None, :, :]
        )
        return d_emb, d_act_3d[0]

      active_idx, act_c, tgt_c = _gather_active_rows(
          a2, t2, act_mask, cap_n, n_total
      )
      dl_c = dl.at[active_idx].get(mode="fill", fill_value=0)
      d_act_3d, d_emb = _bce_bwd_sharded(
          cfg, dl_c[None, :], act_c[None, :, :], e_s, tgt_c[None, :, :]
      )
      d_act_c = d_act_3d[0]
      d_act = (
          jnp.zeros((n_total, hidden), dtype=d_act_c.dtype)
          .at[active_idx]
          .set(d_act_c, mode="drop", unique_indices=True)
      )
      return d_emb, d_act

    return _branch

  bwd_branches = tuple(_make_bwd_branch(cn) for cn in n_buckets)
  d_emb, d_act_2d = jax.lax.switch(
      bkt_idx, bwd_branches, (embeddings, act_2d, tgt_2d, active, dl_1d)
  )
  return jnp.reshape(d_act_2d, (b, n, hidden)), d_emb


def _cut_binary_cross_entropy_compacted_local(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    active_mask: jt.Bool[jt.Array, "B N"],
    *,
    explicit_block_v: int | None,
    explicit_block_n: int | None,
) -> jt.Float[jt.Array, "B N"]:
  """Per-shard Cut BCE that runs the kernels on the active rows only.

  The active rows are gathered into the smallest capacity bucket that holds
  them, and the losses and gradients are scattered back to their positions.
  Inactive rows get loss `0.0` and zero gradient (unlike uncompacted Cut BCE,
  which computes a loss for every row before weighting).

  The `lax.switch` over the buckets sits inside a `jax.custom_vjp` so that the
  backward pass saves only the inputs and the forward bucket index (not
  residuals of every branch) and does not differentiate through `jnp.nonzero`.

  Args:
    config: Configuration of the kernels. Block sizes are set per bucket.
    activations: Hidden-state outputs of shape `[B, N, D]`.
    embeddings: Output embedding weights of shape `[V, D]`.
    targets: Target ids of shape `[B, N, L]`.
    active_mask: Boolean mask of shape `[B, N]`. True marks an active row.
    explicit_block_v: The caller's `block_v`, or None to pick one per bucket.
    explicit_block_n: The caller's `block_n`, or None to pick one per bucket.

  Returns:
    Per-position losses of shape `[B, N]`.
  """

  @jax.custom_vjp
  def _run(
      emb: jax.Array,
      act: jax.Array,
      tgt: jax.Array,
      active: jax.Array,
  ) -> jax.Array:
    losses, _ = _compacted_local_fwd(
        config,
        act,
        emb,
        tgt,
        active,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )
    return losses

  def _run_fwd(
      emb: jax.Array,
      act: jax.Array,
      tgt: jax.Array,
      active: jax.Array,
  ):
    losses, bkt_idx = _compacted_local_fwd(
        config,
        act,
        emb,
        tgt,
        active,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )
    return losses, (emb, act, tgt, active, bkt_idx)

  def _run_bwd(res, d_losses):
    emb, act, tgt, active, bkt_idx = res
    d_act, d_emb = _compacted_local_bwd(
        config,
        act,
        emb,
        tgt,
        active,
        bkt_idx,
        d_losses,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )
    return d_emb, d_act, None, None

  _run.defvjp(_run_fwd, _run_bwd)
  return _run(embeddings, activations, targets, active_mask)


def _cut_binary_cross_entropy_compacted(
    config: BCEConfig,
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    active_mask: jt.Bool[jt.Array, "B N"],
    *,
    explicit_block_v: int | None,
    explicit_block_n: int | None,
) -> jt.Float[jt.Array, "B N"]:
  """Sharding-aware dispatcher for active-row compacted Cut BCE."""
  _check_not_partially_manual(jax.sharding.get_abstract_mesh())
  _check_vocab_replicated_in_d(config.emb_spec)
  if config.emb_spec is not None and any(
      ax is not None for ax in config.emb_spec
  ):
    return _cut_binary_cross_entropy(config, activations, embeddings, targets)
  replicated_activations = _replicate_hidden_dim(activations)

  mesh, act_spec = config.mesh, config.act_spec
  if mesh is None or act_spec is None:
    act_sh = _get_sharding(replicated_activations)
    if isinstance(act_sh, jax.sharding.NamedSharding) and _has_non_manual_axes(
        act_sh.mesh
    ):
      mesh, act_spec = act_sh.mesh, act_sh.spec

  if mesh is None or act_spec is None or not _has_non_manual_axes(mesh):
    return _cut_binary_cross_entropy_compacted_local(
        config,
        replicated_activations,
        embeddings,
        targets,
        active_mask,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )

  pad_axes = (None,) * (replicated_activations.ndim - len(act_spec))
  full_act = tuple(act_spec) + pad_axes
  local_act_spec = jax.sharding.PartitionSpec(*(full_act[:-1] + (None,)))
  local_mask_spec = jax.sharding.PartitionSpec(*local_act_spec[:-1])
  rep_emb_spec = jax.sharding.PartitionSpec()
  embeddings_rep = jax.lax.with_sharding_constraint(
      embeddings, jax.sharding.NamedSharding(mesh, rep_emb_spec)
  )
  # Data-parallel axes along which `d_embeddings` must be summed in backward.
  dp_axes = []
  for axis in local_mask_spec:
    if axis is not None:
      dp_axes.extend(axis if isinstance(axis, tuple) else (axis,))
  dp_axes = tuple(dp_axes)

  bkt_shape = (1,) * len(local_mask_spec)

  def _local_fwd(a_l, e_l, t_l, m_l):
    losses_l, bkt_idx = _compacted_local_fwd(
        config,
        a_l,
        e_l,
        t_l,
        m_l,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )
    return losses_l, jnp.reshape(bkt_idx, bkt_shape)

  @jax.custom_vjp
  def _sharded_run(act, emb, tgt, mask):
    losses, _ = jax.shard_map(
        _local_fwd,
        mesh=mesh,
        in_specs=(
            local_act_spec,
            rep_emb_spec,
            local_act_spec,
            local_mask_spec,
        ),
        out_specs=(local_mask_spec, local_mask_spec),
        check_vma=False,
    )(act, emb, tgt, mask)
    return losses

  def _sharded_fwd(act, emb, tgt, mask):
    losses, bkt_idx = jax.shard_map(
        _local_fwd,
        mesh=mesh,
        in_specs=(
            local_act_spec,
            rep_emb_spec,
            local_act_spec,
            local_mask_spec,
        ),
        out_specs=(local_mask_spec, local_mask_spec),
        check_vma=False,
    )(act, emb, tgt, mask)
    return losses, (act, emb, tgt, mask, bkt_idx)

  def _sharded_bwd(res, d_losses):
    act, emb, tgt, mask, bkt_idx = res

    def _local_bwd(a_l, e_l, t_l, m_l, bkt_l, dl_l):
      da_l, de_l = _compacted_local_bwd(
          config,
          a_l,
          e_l,
          t_l,
          m_l,
          jnp.reshape(bkt_l, ()),
          dl_l,
          explicit_block_v=explicit_block_v,
          explicit_block_n=explicit_block_n,
      )
      if dp_axes:
        de_l = jax.lax.psum(de_l, axis_name=dp_axes)
      return da_l, de_l

    da, de = jax.shard_map(
        _local_bwd,
        mesh=mesh,
        in_specs=(
            local_act_spec,
            rep_emb_spec,
            local_act_spec,
            local_mask_spec,
            local_mask_spec,
            local_mask_spec,
        ),
        out_specs=(local_act_spec, rep_emb_spec),
        check_vma=False,
    )(act, emb, tgt, mask, bkt_idx, d_losses)
    return da, de, None, None

  _sharded_run.defvjp(_sharded_fwd, _sharded_bwd)
  return _sharded_run(
      replicated_activations, embeddings_rep, targets, active_mask
  )


def cut_binary_cross_entropy(
    activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
    weights: jt.Float[jt.Array, "... B N"] | None = None,
    *,
    return_per_target_losses: bool = False,
    return_metrics: bool = False,
    return_per_target_metrics: bool = False,
    block_v: int | None = None,
    block_n: int | None = None,
    mesh: jax.sharding.Mesh | None = None,
    act_spec: jax.sharding.PartitionSpec | None = None,
    emb_spec: jax.sharding.PartitionSpec | None = None,
    use_pallas: bool = True,
    optimize_large_l: bool = False,
    force_bwd_block_v: bool = False,
    use_flash_bce: bool = False,
    row_mask: jt.Bool[jt.Array, "... B N"] | None = None,
) -> (
    jt.Float[jt.Array, ""]
    | tuple[jt.Float[jt.Array, ""], jt.Float[jt.Array, "... B N"]]
    | tuple[
        jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
    ]
    | tuple[
        jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
        jt.Float[jt.Array, "... B N"] | jt.Float[jt.Array, ""],
    ]
):
  """Computes binary cross entropy loss over unmaterialized logits.

  Only 3D `[B, N, D]` and 4D `[X, B, N, D]` activations are supported; rank 5
  and above raise a `ValueError`. Reshape or vmap over the extra leading axes
  before calling this op.

  When calling this op inside `jax.shard_map` with ``use_pallas=True``, set
  ``check_vma=False`` on `jax.shard_map` because the Pallas forward and
  backward kernels declare ``ShapeDtypeStruct`` outputs without
  ``manual_axis_type``.

  Args:
    activations: Hidden-state outputs of shape ``[B, N, D]``, or ``[X, B, N,
      D]`` with a single extra leading axis.
    embeddings: Output embedding / unembedding weights of shape ``[V, D]``.
    targets: Target token ids of shape ``[B, N, L]``, i.e. the ``L`` positive
      labels of each sequence position. For 4D activations, either a matching 4D
      ``[X, B, N, L]`` array or a 3D ``[B, N, L]`` array shared across the
      leading axis.
    weights: Per-sequence-position loss weights, typically a padding/validity
      mask. Must have exactly the shape of the per-position losses, i.e.
      ``activations.shape[:-1]`` (``[B, N]``, or ``[X, B, N]`` for 4D
      activations); any other shape raises. This is one weight per position,
      *not* per target id: the ``L`` target ids of a position all share that
      position's weight.
    return_per_target_losses: If True, also return the per-target loss tensor.
    return_metrics: If True, also return TP, FP, FN, TN metric counts.
    return_per_target_metrics: If True (with ``return_metrics=True``), return
      per-position TP, FP, FN, TN tensors instead of summing them to scalars.
    block_v: Vocab-axis block size. Auto-picked if omitted.
    block_n: Sequence-axis block size for the Pallas kernels. If omitted, the
      hardware lane width (128); with ``use_flash_bce=True``, `_auto_block_n`
      instead picks 256 or 512 on 256x256-MXU chips when that divides the
      per-device token count, and the lane width otherwise.
    mesh: Optional mesh to use for sharding.
    act_spec: Optional partition spec for activations.
    emb_spec: Optional partition spec for embeddings.
    use_pallas: If True, use Pallas TPU kernels for the backward pass (and
      forward pass when ``use_flash_bce=True``); if False, use pure JAX
      implementation.
    optimize_large_l: If True, use the target-free vocabulary pass + sparse
      positive-target correction. Defaults to False.
    force_bwd_block_v: If True, force the backward pass to use `block_v`
      directly instead of clamping to `_max_safe_block_v`. Defaults to False.
    use_flash_bce: If True, use FlashBCE instead of baseline CutBCE. FlashBCE
      computes the loss with its own kernels: a Pallas forward kernel with its
      own VMEM budget, a backward kernel that accumulates `d_activations` in
      VMEM, MXU-aware ``block_n`` when omitted, vocabulary tiles that divide
      the table evenly, and a table that is read without row padding. With
      ``optimize_large_l=True`` the positive-target updates also move into
      the backward kernel where that is faster (see
      `_prefers_xla_pos_correction`). FlashBCE also compacts the active rows:
      with 3D activations, ``return_metrics=False`` and either ``weights`` or
      ``row_mask``, the kernels run only on the active rows (nonzero weight, or
      True in ``row_mask``), gathered into MXU-aligned capacity buckets, except
      where computing every row is faster (see `_prefers_uncompacted_rows`).
      The flag changes how the loss is computed, not its value. It lowers the
      temporary HBM of the op. When every row is computed, its speedup grows
      with the vocabulary; with a small vocabulary and many tokens it is about
      as fast as the baseline. Defaults to False, which runs baseline CutBCE.
    row_mask: Optional boolean mask of shape ``activations.shape[:-1]``. Rows
      where it is False get per-position loss 0.0 and zero gradient (metric
      counts are still returned for every row), and FlashBCE skips them when
      it compacts rows. Use it when the per-position weights are applied
      outside this op. Defaults to None.

  Returns:
    - ``loss`` if ``return_per_target_losses=False`` and
      ``return_metrics=False``.
    - ``(loss, losses)`` if ``return_per_target_losses=True`` and
      ``return_metrics=False``.
    - ``(loss, tp, fp, fn, tn)`` if ``return_per_target_losses=False`` and
      ``return_metrics=True``.
    - ``(loss, losses, tp, fp, fn, tn)`` if ``return_per_target_losses=True``
      and ``return_metrics=True``.
    Here ``loss`` is a scalar ``[]``, ``losses`` has shape ``[..., B, N]``, and
    ``(tp, fp, fn, tn)`` each have shape ``[..., B, N]`` when
    ``return_per_target_metrics=True`` or scalar shape ``[]`` when ``False``.

  Raises:
    ValueError: If ``activations`` has rank 5 or above, or if ``weights`` or
      ``row_mask`` does not exactly match the per-position loss shape.
    NotImplementedError: If ``embeddings`` are sharded along hidden dim ``D``,
      or if the active mesh mixes manual and non-manual axes.
  """
  # `_bce_fwd_local` operates on a single `[B, N, D]` array and the forward
  # pass only vmaps over one extra leading axis, so ranks >= 5 are unsupported.
  if activations.ndim >= 5:
    raise ValueError(
        "`activations` must be a 3D `[B, N, D]` or 4D `[X, B, N, D]` array;"
        f" rank {activations.ndim} is not supported. Got shape"
        f" {activations.shape}. Reshape or vmap over the extra leading axes"
        " before calling this op."
    )

  vocab_size = embeddings.shape[0]
  # The per-position losses have one entry per `[..., B, N]` position.
  losses_shape = tuple(activations.shape[:-1])

  if weights is not None and tuple(weights.shape) != losses_shape:
    # `losses * weights` would broadcast, but `jnp.sum(weights)` would not, so a
    # mismatch silently normalizes the loss by the wrong number of elements.
    raise ValueError(
        f"`weights` must have shape {losses_shape}, i.e. one weight per"
        " sequence position (not one per target id). Got shape"
        f" {tuple(weights.shape)}."
    )

  if row_mask is not None and tuple(row_mask.shape) != losses_shape:
    raise ValueError(
        f"`row_mask` must have shape {losses_shape}, matching"
        f" `activations.shape[:-1]`. Got shape {tuple(row_mask.shape)}."
    )

  _check_not_partially_manual(jax.sharding.get_abstract_mesh())

  # Prevent collective communications inside the loop by forcing replication of
  # weights.
  sharding = _get_sharding(embeddings)
  if isinstance(
      sharding, jax.sharding.NamedSharding
  ) and _has_non_manual_axes(sharding.mesh):
    replicated_sharding = jax.sharding.NamedSharding(
        sharding.mesh, jax.sharding.PartitionSpec()
    )
    embeddings = jax.lax.with_sharding_constraint(
        embeddings, replicated_sharding
    )

  explicit_block_v = block_v
  explicit_block_n = block_n
  local_n = _local_tokens(activations, mesh, act_spec)
  local_vocab = _local_vocab(embeddings, mesh, emb_spec)
  if block_v is None:
    block_v = _auto_block_v(local_n, vocab_size)
  else:
    block_v = min(block_v, vocab_size)

  if block_n is None:
    effective_block_n = (
        _auto_block_n(local_n, activations.shape[-1])
        if use_flash_bce
        else _pallas_lane()
    )
  else:
    effective_block_n = block_n

  # FlashBCE compacts the active rows whenever it can, except on chips where
  # computing every row is faster.
  compact_active_rows = use_flash_bce and not _prefers_uncompacted_rows()
  if compact_active_rows:
    active_mask = (
        jnp.asarray(row_mask, dtype=jnp.bool_)
        if row_mask is not None
        else (weights != 0 if weights is not None else None)
    )
  else:
    active_mask = None
  compact = (
      compact_active_rows
      and active_mask is not None
      and not return_metrics
      and activations.ndim == 3
  )
  config = BCEConfig(
      block_v=block_v,
      block_n=effective_block_n,
      compute_metrics=return_metrics,
      mesh=mesh,
      act_spec=act_spec,
      emb_spec=emb_spec,
      use_pallas=use_pallas,
      global_vocab=vocab_size,
      optimize_large_l=optimize_large_l,
      force_bwd_block_v=force_bwd_block_v,
      use_pallas_fwd=use_flash_bce,
      accumulate_d_act_in_vmem=use_flash_bce,
      fuse_bwd_pos_correction=(
          use_flash_bce
          and optimize_large_l
          and not _prefers_xla_pos_correction(local_n, local_vocab)
      ),
      use_balanced_block_v=use_flash_bce,
      use_sublane_vocab_alignment=use_flash_bce,
      compact_active_rows=compact_active_rows,
  )

  if compact and active_mask is not None:
    res = _cut_binary_cross_entropy_compacted(
        config,
        activations,
        embeddings,
        targets if targets.ndim == 3 else targets[..., None],
        active_mask,
        explicit_block_v=explicit_block_v,
        explicit_block_n=explicit_block_n,
    )
  else:
    res = _cut_binary_cross_entropy(
        config,
        activations,
        embeddings,
        targets,
    )

  if return_metrics:
    losses, tp, fp, fn, tn = res
    if row_mask is not None:
      # Rows outside `row_mask` have no loss, whether or not they were skipped.
      losses = jnp.where(row_mask, losses, 0.0)

    if weights is not None:
      losses = losses * weights
      weight_sum = jnp.sum(weights)
      tp = tp * weights
      fp = fp * weights
      fn = fn * weights
      tn = tn * weights
    else:
      weight_sum = np.prod(losses_shape)

    loss = jnp.sum(losses) / (weight_sum + EPS)

    if not return_per_target_metrics:
      tp = jnp.sum(tp)
      fp = jnp.sum(fp)
      fn = jnp.sum(fn)
      tn = jnp.sum(tn)

    if return_per_target_losses:
      return loss, losses, tp, fp, fn, tn
    return loss, tp, fp, fn, tn
  else:
    losses = res
    if row_mask is not None:
      losses = jnp.where(row_mask, losses, 0.0)

    if weights is not None:
      losses = losses * weights
      weight_sum = jnp.sum(weights)
    else:
      weight_sum = np.prod(losses_shape)

    loss = jnp.sum(losses) / (weight_sum + EPS)

    if return_per_target_losses:
      return loss, losses
    return loss


def _validate_and_gather_positive_logits(
    logits: jt.Float[jt.Array, "... V"],
    targets: jt.Integer[jt.Array, "... L"],
) -> tuple[
    jt.Float[jt.Array, "... V"],
    jt.Float[jt.Array, "... L"],
    jt.Bool[jt.Array, "... L"],
    jax.typing.DTypeLike,
]:
  """Validates inputs, casts to >= float32, and gathers positive logits."""
  logits_arr, targets_arr = jnp.asarray(logits), jnp.asarray(targets)
  if logits_arr.ndim < 1 or not jnp.issubdtype(logits_arr.dtype, jnp.floating):
    raise ValueError(
        "`logits` must be a floating-point array with rank >= 1, got"
        f" shape={logits_arr.shape}, dtype={logits_arr.dtype}."
    )
  if (targets_arr.ndim, targets_arr.shape[:-1]) != (
      logits_arr.ndim,
      logits_arr.shape[:-1],
  ):
    raise ValueError(
        f"`targets` shape {targets_arr.shape} must have rank"
        f" {logits_arr.ndim} and leading shape {logits_arr.shape[:-1]}"
        f" matching `logits` shape {logits_arr.shape}."
    )
  safe_t, valid_pos = unique_valid_targets(targets_arr, logits_arr.shape[-1])
  # Cast before gathering so backward fan-out sums in acc_dtype, not bf16/f16.
  acc_dtype = jnp.result_type(logits_arr.dtype, jnp.float32)
  logits_acc = logits_arr.astype(acc_dtype)
  pos_logits_acc = jnp.take_along_axis(logits_acc, safe_t, axis=-1)
  return logits_acc, pos_logits_acc, valid_pos, logits_arr.dtype


def sparse_binary_cross_entropy_from_logits(
    logits: jt.Float[jt.Array, "... V"],
    targets: jt.Integer[jt.Array, "... L"],
) -> jt.Float[jt.Array, "..."]:
  """Computes per-position mean BCE from materialized logits and sparse targets.

  Follows this module's predictions-before-targets order (matching
  ``cut_binary_cross_entropy(activations, embeddings, targets)`` rather than
  Keras's ``(y_true, y_pred)``). Computes and accumulates in ``acc_dtype =
  jnp.result_type(logits.dtype, jnp.float32)``, divides by ``V``, and casts
  back to ``logits.dtype``. Negative-class (``y = 0``) ``-inf`` logits
  contribute ``0.0`` (not ``NaN``), positive-class (``y = 1``) ``+inf`` logits
  yield ``NaN``, and large positive-class logits incur cancellation proportional
  to ``sum(pos_logits) * eps(acc_dtype)``.

  Args:
    logits: Floating-point logits of shape ``[..., V]`` with ``V >= 1``.
    targets: Integer positive-class indices of shape ``[..., L]`` matching
      ``logits`` rank and leading shape; ids outside ``[0, V)`` and duplicates
      are ignored, and ``L = 0`` treats all classes as negative.

  Returns:
    Per-position mean BCE loss of shape ``[...]`` and dtype ``logits.dtype``.

  Raises:
    ValueError: If ``logits`` is not floating-point with rank ``>= 1`` and
      ``V >= 1``, or if ``targets`` has invalid dtype, rank, or leading shape.
  """
  logits_acc, pos_logits_acc, valid_pos, out_dtype = (
      _validate_and_gather_positive_logits(logits, targets)
  )
  acc_dtype = logits_acc.dtype
  neg_sum = jnp.sum(jax.nn.softplus(logits_acc), axis=-1, dtype=acc_dtype)
  pos_sum = jnp.sum(
      jnp.where(valid_pos, pos_logits_acc, 0.0), axis=-1, dtype=acc_dtype
  )
  return ((neg_sum - pos_sum) / logits_acc.shape[-1]).astype(out_dtype)


def _pallas_lane() -> int:
  """TPU MXU lane width - VMEM minor-axis tile constraint."""
  if any(d.platform == "tpu" for d in jax.devices()):
    return pltpu.get_tpu_info().num_lanes
  return 128


def _pallas_vmem_budget(reserve_mb: float | None = None) -> int:
  """Per-scoped Pallas allocation VMEM budget for the live TPU."""
  if reserve_mb is None:
    reserve_mb = _RESERVE_MB
  if any(d.platform == "tpu" for d in jax.devices()):
    cap = pltpu.get_tpu_info().vmem_capacity_bytes - int(
        reserve_mb * _BYTES_IN_MB
    )
    return max(16 * _BYTES_IN_MB, cap)
  return 16 * _BYTES_IN_MB


def _pallas_sublane() -> int:
  """TPU VMEM sublane count - second-minor-axis tile constraint."""
  if any(d.platform == "tpu" for d in jax.devices()):
    return pltpu.get_tpu_info().num_sublanes
  return 8


def _balanced_block_v(
    vocab: int, max_block_v: int, alignment: int | None = None
) -> int:
  """Spreads `vocab` evenly over the fewest aligned blocks <= `max_block_v`."""
  if vocab <= max_block_v:
    return vocab
  if alignment is None:
    alignment = _pallas_lane()
  v_blocks = (vocab + max_block_v - 1) // max_block_v
  if vocab % alignment == 0:
    tiles = vocab // alignment
    for k in range(v_blocks, v_blocks + 4):
      if tiles % k == 0 and (tiles // k) * alignment <= max_block_v:
        return (tiles // k) * alignment
  return _balanced_chunk_n(vocab, max_block_v, alignment=alignment)


def _fwd_vocab_bytes_per_block_v(
    padded_d: int,
    block_n: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
  """VMEM bytes `_bce_fwd_kernel` needs per unit of `block_v`."""
  bytes_per_element = jnp.dtype(dtype).itemsize
  return (
      _FWD_VOCAB_VMEM_TILES * padded_d + _FWD_LOGIT_VMEM_TILES * block_n
  ) * bytes_per_element


def _fwd_effective_block_v(
    config: BCEConfig, hidden: int, vocab: int, fwd_block_n: int
) -> tuple[int, int]:
  """Resolves `(padded_d, block_v)` using forward's lighter VMEM inventory."""
  lane = _pallas_lane()
  padded_d = pl.align_to(hidden, lane)
  vmem_budget = _pallas_vmem_budget()
  share = (
      _SMALL_VMEM_SHARE
      if vmem_budget <= 32 * _BYTES_IN_MB
      else _VOCAB_VMEM_SHARE
  )
  max_safe = int(vmem_budget * share) // _fwd_vocab_bytes_per_block_v(
      padded_d, fwd_block_n
  )
  mxu_size = _get_mxu_size()
  max_safe = max(mxu_size, (max_safe // mxu_size) * mxu_size)
  capped_v = min(config.block_v, vocab, max_safe)
  if config.use_balanced_block_v and (
      config.block_v > max_safe
      or (vocab > capped_v and vocab % lane == 0 and vocab % capped_v != 0)
  ):
    balanced_v = _balanced_block_v(vocab, capped_v, lane)
  else:
    balanced_v = capped_v
  block_v = pl.align_to(balanced_v, lane)
  return padded_d, min(block_v, pl.align_to(vocab, lane), max_safe)


def _max_safe_fwd_chunk_n(
    vmem_budget: int,
    padded_d: int,
    block_v: int,
    fwd_block_n: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
    labels: int = 0,
    num_outs: int = 1,
) -> int:
  """Returns maximum safe `chunk_n` for `_bce_fwd_kernel`."""
  bytes_per_element = jnp.dtype(dtype).itemsize
  share = (
      _SMALL_VMEM_SHARE if vmem_budget <= 32 * _BYTES_IN_MB else _TARGET_RATIO
  )
  vocab_bytes = (
      _fwd_vocab_bytes_per_block_v(padded_d, fwd_block_n, dtype) * block_v
  )
  available = max(0, int(vmem_budget * share) - vocab_bytes)
  num_sublanes = _pallas_sublane()
  l_padded = (
      max(num_sublanes, pl.align_to(labels, num_sublanes)) if labels > 0 else 0
  )
  bytes_per_token = (
      _FWD_TOKEN_VMEM_TILES * padded_d * bytes_per_element
      + l_padded * 4
      + 2 * num_outs * num_sublanes * 4
  )
  lane = _pallas_lane()
  max_safe = (available // bytes_per_token // lane) * lane
  return max(_MIN_CHUNK_TILES * lane, max_safe)


def _vocab_bytes_per_block_v(
    padded_d: int,
    block_n: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
  """VMEM bytes the backward kernel needs per unit of `block_v`.

  Every extra vocabulary column adds `_VOCAB_VMEM_TILES` rows of width
  `padded_d` (embeddings, gradients, accumulator and staging buffers) plus
  `_LOGIT_VMEM_TILES` columns of height `block_n` (the logits intermediate and
  the temporaries derived from it).

  Args:
    padded_d: Hidden size padded up to the vector lane width.
    block_n: Token-axis tile size of the kernel's inner loop.
    dtype: Element type of the activations and embeddings.

  Returns:
    The number of VMEM bytes consumed by one vocabulary column.
  """
  bytes_per_element = jnp.dtype(dtype).itemsize
  return (
      _VOCAB_VMEM_TILES * padded_d + _LOGIT_VMEM_TILES * block_n
  ) * bytes_per_element


def _max_safe_block_v(
    vmem_budget: int,
    padded_d: int,
    block_n: int = _BLOCK_N,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
  """Returns maximum safe block_v to prevent VMEM OOM.

  Dividing the share of the VMEM budget reserved for the vocabulary-side
  working set by its per-column cost yields the largest `block_v` the live chip
  can hold. This scales with the chip's reported VMEM capacity instead of
  encoding byte products measured on one particular generation.

  Args:
    vmem_budget: Usable Pallas VMEM allocation budget, in bytes.
    padded_d: Hidden size padded up to the vector lane width.
    block_n: Token-axis tile size of the kernel's inner loop.
    dtype: Element type of the activations and embeddings.

  Returns:
    The largest MXU-aligned `block_v` that fits the budget.
  """
  share = (
      _SMALL_VMEM_SHARE
      if vmem_budget <= 32 * _BYTES_IN_MB
      else _VOCAB_VMEM_SHARE
  )

  # NOMUTANTS -- max_safe is calculated based on VMEM budget.
  max_safe = int(vmem_budget * share) // _vocab_bytes_per_block_v(
      padded_d, block_n, dtype
  )

  # Round down to a multiple of the MXU systolic dimension. `pl.align_to`
  # rounds up, which would overshoot a ceiling, so take the multiple directly.
  mxu_size = _get_mxu_size()
  return max(mxu_size, (max_safe // mxu_size) * mxu_size)


def _effective_block_v(
    config: BCEConfig, hidden: int, vocab: int
) -> tuple[int, int]:
  """Resolves the padded hidden size and the block_v the kernel will run with.

  Shared by `_bce_bwd_pallas` and `_bce_bwd_pallas_chunked_n` so that the token
  chunking is sized against the same vocabulary tile the kernel actually uses.

  Args:
    config: Backward-pass configuration supplying the requested `block_v`.
    hidden: Unpadded hidden size ``D`` of the activations.
    vocab: Shard-local vocabulary size ``V``.

  Returns:
    A ``(padded_d, block_v)`` pair, both aligned to the hardware tiling.
  """
  lane = _pallas_lane()
  padded_d = pl.align_to(hidden, lane)
  if config.force_bwd_block_v:
    block_v = pl.align_to(min(config.block_v, vocab), lane)
    return padded_d, min(block_v, pl.align_to(vocab, lane))
  max_safe = _max_safe_block_v(_pallas_vmem_budget(), padded_d, config.block_n)
  capped_v = min(config.block_v, vocab, max_safe)
  if config.use_balanced_block_v and (
      config.block_v > max_safe
      or (vocab > capped_v and vocab % lane == 0 and vocab % capped_v != 0)
  ):
    balanced_v = _balanced_block_v(vocab, capped_v, lane)
  else:
    balanced_v = capped_v
  block_v = pl.align_to(balanced_v, lane)
  return padded_d, min(block_v, pl.align_to(vocab, lane), max_safe)


def _pallas_interpret() -> bool:
  """Run Pallas in interpret mode whenever no TPU is present (dev / CI)."""
  return not any(d.platform == "tpu" for d in jax.devices())


def _supports_pallas_sublane_gather() -> bool:
  """Returns True on TPU v5+, which supports Pallas v5+ forward & SMEM gather.

  Gates both `_bce_fwd_pallas` (2D pipelined forward kernel) and
  SMEM-indexed sublane gathers in fused backward positive-target updates;
  legacy TPU v3/v4 generations fall back to scan forward and post-kernel
  positive correction.
  """
  if not any(d.platform == "tpu" for d in jax.devices()):
    return False
  return pltpu.get_tpu_info().generation >= 5


_MIN_FUSED_POS_VOCAB_PER_TOKEN: int = 64


def _prefers_xla_pos_correction(
    n_tokens: int | None = None,
    vocab_size: int | None = None,
) -> bool:
  """Returns True when out-of-kernel XLA positive updates beat in-kernel fusion.

  On TPU 7x, the post-kernel positive correction is cheap, and doing the
  positive updates inside the backward kernel instead makes value-and-grad
  slower. On v5e and v6e, in-kernel fusion wins when the vocabulary is large
  relative to the per-device token count (`vocab_size >= 64 * n_tokens`),
  where skipping the extra HBM table pass outweighs SMEM bucketing and
  sublane-gather work; when `vocab_size < 64 * n_tokens` (small vocabularies
  or large per-device token counts), out-of-kernel XLA is faster. Other
  generations have not been measured.

  Args:
    n_tokens: Optional per-device token count.
    vocab_size: Optional vocabulary size.
  """
  if not any(d.platform == "tpu" for d in jax.devices()):
    return False
  if str(pltpu.get_tpu_info().chip_version) == "7x":
    return True
  if (
      n_tokens is not None
      and vocab_size is not None
      and vocab_size < _MIN_FUSED_POS_VOCAB_PER_TOKEN * n_tokens
  ):
    return True
  return False


def _prefers_uncompacted_rows() -> bool:
  """Returns True on chips where active-row compaction is a slowdown.

  On TPU 7x, with about a thousand rows per device, value-and-grad over all
  rows is faster than over the compacted active rows, even when only a quarter
  of the rows are active. On v5e and v6e compaction is faster. Other
  generations have not been measured.

  This is decided per chip, not per shape. With a few thousand rows per
  device, compaction was faster on TPU 7x as well in a one-off measurement, so
  a row-count threshold could replace this check.
  """
  if not any(d.platform == "tpu" for d in jax.devices()):
    return False
  return str(pltpu.get_tpu_info().chip_version) == "7x"


def _check_vocab_replicated_in_d(
    emb_spec: jax.sharding.PartitionSpec | None,
) -> None:
  if emb_spec is not None and len(emb_spec) > 1 and emb_spec[1] is not None:
    raise NotImplementedError(
        "Embeddings sharded along the hidden dimension D are not supported; "
        f"got embedding sharding {emb_spec}."
    )


def _bce_bwd_kernel_cutbce(
    emb_ref: jax.Ref,  # [block_v, padded_d] VMEM
    act_ref: jax.Ref,  # [padded_n, padded_d] VMEM, resident across the grid
    tgt_ref: jax.Ref,  # [l_padded, padded_n] VMEM, resident across the grid
    dloss_ref: jax.Ref,  # [1, padded_n] VMEM, resident across the grid
    d_emb_ref: jax.Ref,  # [block_v, padded_d] VMEM output block
    d_act_partials_ref: jax.Ref,  # [1, padded_n, padded_d] VMEM output block
    d_emb_scratch: jax.Ref,  # [block_v, padded_d] VMEM scratch
    *,
    block_v: int,
    block_n: int,
    n_blocks: int,
    vocab: int,
    labels: int,
    n_real: int,
    global_vocab: int,
):
  """Baseline CutBCE Pallas backward kernel writing `d_act_partials` to HBM."""
  v_idx = pl.program_id(0)

  # Initialize accumulators in VMEM to 0
  d_emb_scratch[...] = jnp.zeros(d_emb_scratch.shape, jnp.float32)

  # Valid vocab mask and local vocab ids: (1, block_v)
  chunk_indices_local = v_idx * block_v + jnp.arange(block_v)[None, :]
  valid_vocab_mask = chunk_indices_local < vocab
  valid_vocab_mask_t = valid_vocab_mask.T

  # Load inputs from VMEM
  emb = emb_ref[...]
  emb = jnp.where(valid_vocab_mask_t, emb, 0.0)

  # `vocab` is shard-local; the forward normalizes by the global vocab size.
  inv_vocab = 1.0 / global_vocab
  local_n_iota = jnp.arange(block_n)[:, None]

  def loop_body(n_idx, _):
    act = act_ref[pl.ds(n_idx * block_n, block_n), :]
    dloss_val = dloss_ref[0, pl.ds(n_idx * block_n, block_n)]  # (block_n,)

    # Compute logits: (block_n, block_v)
    logits = jax.lax.dot(
        act,
        emb,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    probs = jax.nn.sigmoid(logits)

    # Target matching across labels: (block_n, block_v)
    if labels > 0:
      tgt_val = tgt_ref[:labels, pl.ds(n_idx * block_n, block_n)]
      y_true_chunk = jnp.any(tgt_val[:, :, None] == chunk_indices_local, axis=0)
      g = probs - y_true_chunk.astype(probs.dtype)
    else:
      g = probs

    # Valid batch mask for this loop step: (block_n, 1)
    batch_indices_local = n_idx * block_n + local_n_iota
    valid_batch_mask = batch_indices_local < n_real

    # Gradients w.r.t logits, masked: (block_n, block_v)
    scale = jnp.where(valid_batch_mask, (dloss_val * inv_vocab)[:, None], 0.0)
    deriv = scale * g

    # Accumulate d_emb
    d_emb_contrib = jax.lax.dot(
        deriv.astype(act.dtype),
        act,
        dimension_numbers=(((0,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    d_emb_scratch[...] = d_emb_scratch[...] + d_emb_contrib

    # Compute d_act and write directly to HBM
    d_act_contrib = jax.lax.dot(
        deriv.astype(emb.dtype),
        emb,
        dimension_numbers=(((1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    d_act_partials_ref[0, pl.ds(n_idx * block_n, block_n), :] = d_act_contrib

    return None

  # Run reduction loop over n_blocks
  jax.lax.fori_loop(0, n_blocks, loop_body, None)

  # Store accumulated results to HBM
  d_emb_ref[...] = d_emb_scratch[...]


def _apply_bwd_pos_correction(
    d_act_2d: jt.Float[jt.Array, "N D"],
    d_emb: jt.Float[jt.Array, "V D"],
    activations_2d: jt.Float[jt.Array, "N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets_2d: jt.Int[jt.Array, "N L"],
    dloss_2d: jt.Float[jt.Array, "N 1"],
    inv_vocab: float,
    grad_diff_fn: (
        Callable[[jt.Float[jt.Array, "N L"]], jt.Float[jt.Array, "N L"]] | None
    ) = None,
) -> tuple[jt.Float[jt.Array, "N D"], jt.Float[jt.Array, "V D"]]:
  """Applies the sparse positive-target gradient correction."""
  safe_t, valid_pos = unique_valid_targets(targets_2d, embeddings.shape[0])
  pos_emb = embeddings[safe_t]
  raw_diff = (
      -1.0
      if grad_diff_fn is None
      else grad_diff_fn(
          jnp.einsum(
              "nd,nld->nl",
              activations_2d,
              pos_emb,
              preferred_element_type=jnp.float32,
              precision=jax.lax.Precision.DEFAULT,
          )
      )
  )
  scale_2d = (dloss_2d * inv_vocab).astype(jnp.float32)
  delta_deriv = jnp.where(valid_pos, raw_diff * scale_2d, 0.0).astype(
      embeddings.dtype
  )
  d_act_pos = jnp.einsum(
      "nl,nld->nd",
      delta_deriv,
      pos_emb,
      preferred_element_type=jnp.float32,
      precision=jax.lax.Precision.DEFAULT,
  ).astype(d_act_2d.dtype)
  unique_t = jnp.where(valid_pos, safe_t, -1)
  d_emb_updates = delta_deriv[:, :, None] * activations_2d[:, None, :].astype(
      embeddings.dtype
  )
  return d_act_2d + d_act_pos, d_emb.at[unique_t].add(
      d_emb_updates, mode="drop"
  )


def _bce_bwd_pallas_cutbce(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "B N"],
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    vocab_offset: int = 0,
) -> tuple[
    jt.Float[jt.Array, "B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Baseline CutBCE Pallas per-shard backward using `d_act_partials` + sum."""
  block_n = config.block_n
  batch, seq_len, hidden = activations.shape
  vocab = embeddings.shape[0]
  padded_d, block_v = _effective_block_v(config, hidden, vocab)
  global_vocab = vocab if config.global_vocab is None else config.global_vocab
  n = batch * seq_len
  n_blocks = (n + block_n - 1) // block_n
  v_blocks = (vocab + block_v - 1) // block_v
  vocab_padded = _table_hbm_rows(config, vocab, block_v, v_blocks)
  labels = 0 if config.optimize_large_l else targets.shape[-1]

  # Rebase global target ids onto this shard's local rows here rather than
  # inside the kernel: under vocab sharding `vocab_offset` is a tracer, and a
  # tracer cannot be bound into a Pallas kernel as a static argument. Ids
  # belonging to other shards land outside [0, vocab) and simply never match.
  targets = targets - vocab_offset

  # Pad activations, targets, d_loss to multiples of block_n if necessary
  padded_n = n_blocks * block_n
  if padded_n > n:
    pad_len = padded_n - n
    activations_2d = jnp.pad(
        jnp.reshape(activations, (n, hidden)), ((0, pad_len), (0, 0))
    )
    dloss_2d = jnp.pad(jnp.reshape(d_loss, (n, 1)), ((0, pad_len), (0, 0)))
    targets_2d = jnp.pad(
        jnp.reshape(targets[..., :labels], (n, labels)),
        ((0, pad_len), (0, 0)),
        constant_values=-1,
    )
  else:
    activations_2d = jnp.reshape(activations, (n, hidden))
    dloss_2d = jnp.reshape(d_loss, (n, 1))
    targets_2d = jnp.reshape(targets[..., :labels], (n, labels))
  # Pad activations and embeddings to padded_d columns
  if padded_d > hidden:
    activations_padded = jnp.pad(
        activations_2d, ((0, 0), (0, padded_d - hidden))
    )
  else:
    activations_padded = activations_2d

  if vocab_padded > vocab or padded_d > hidden:
    embeddings_padded = jnp.pad(
        embeddings, ((0, vocab_padded - vocab), (0, padded_d - hidden))
    )
  else:
    embeddings_padded = embeddings

  # Transpose and pad targets: (n, labels) -> (labels, n) ->
  # (l_padded, padded_n)
  num_sublanes = _pallas_sublane()
  l_padded = max(num_sublanes, pl.align_to(labels, num_sublanes))
  targets_t = jnp.transpose(targets_2d, (1, 0))
  if l_padded > labels or padded_n > n:
    targets_padded = jnp.pad(
        targets_t,
        ((0, l_padded - labels), (0, padded_n - n)),
        constant_values=-1,
    ).astype(jnp.int32)
  else:
    targets_padded = targets_t.astype(jnp.int32)

  # Transpose and pad dloss: (n, 1) -> (1, n) -> (1, padded_n)
  dloss_t = jnp.transpose(dloss_2d, (1, 0))
  if padded_n > n:
    dloss_padded = jnp.pad(dloss_t, ((0, 0), (0, padded_n - n))).astype(
        embeddings.dtype
    )
  else:
    dloss_padded = dloss_t.astype(embeddings.dtype)

  d_emb_padded, d_act_partials = pl.pallas_call(
      functools.partial(
          _bce_bwd_kernel_cutbce,
          block_v=block_v,
          block_n=block_n,
          n_blocks=n_blocks,
          vocab=vocab,
          labels=labels,
          n_real=n,
          global_vocab=global_vocab,
      ),
      out_shape=[
          jax.ShapeDtypeStruct((vocab_padded, padded_d), embeddings.dtype),
          jax.ShapeDtypeStruct(
              (v_blocks, padded_n, padded_d), activations.dtype
          ),
      ],
      grid=(v_blocks,),
      in_specs=[
          pl.BlockSpec((block_v, padded_d), lambda v: (v, 0)),  # emb
          pl.BlockSpec((padded_n, padded_d), lambda v: (0, 0)),  # act
          pl.BlockSpec((l_padded, padded_n), lambda v: (0, 0)),  # tgt
          pl.BlockSpec((1, padded_n), lambda v: (0, 0)),  # dloss
      ],
      out_specs=[
          pl.BlockSpec((block_v, padded_d), lambda v: (v, 0)),  # d_emb
          pl.BlockSpec((1, padded_n, padded_d), lambda v: (v, 0, 0)),  # d_act
      ],
      scratch_shapes=[
          pltpu.VMEM((block_v, padded_d), jnp.float32),  # d_emb_scratch
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=_pallas_vmem_budget(),
      ),
      interpret=_pallas_interpret(),
  )(
      embeddings_padded,
      activations_padded,
      targets_padded,
      dloss_padded,
  )

  if vocab < vocab_padded or hidden < padded_d:
    d_emb = d_emb_padded[:vocab, :hidden]
  else:
    d_emb = d_emb_padded

  if hidden < padded_d:
    d_act_2d = jnp.sum(d_act_partials[:, :, :hidden], axis=0)
  else:
    d_act_2d = jnp.sum(d_act_partials, axis=0)

  if padded_n > n:
    d_act_2d = d_act_2d[:n, :]

  if config.optimize_large_l:
    d_act_2d, d_emb = _apply_bwd_pos_correction(
        d_act_2d,
        d_emb,
        activations_2d[:n],
        embeddings,
        jnp.reshape(targets, (n, -1)),
        dloss_2d[:n],
        1.0 / global_vocab,
    )

  d_activations = jnp.reshape(d_act_2d, (batch, seq_len, hidden))
  return d_activations, d_emb


def _build_bwd_pos_buckets(
    targets_2d: jt.Int[jt.Array, "N L"],
    vocab: int,
    block_v: int,
    v_blocks: int,
) -> tuple[jt.Int[jt.Array, "B"], jt.Int[jt.Array, "M"]]:
  """Sorts and buckets unique in-bounds positive targets per v_block tile."""
  n, num_l = targets_2d.shape
  safe_t, valid_pos = unique_valid_targets(targets_2d, vocab)
  flat_t = jnp.reshape(jnp.where(valid_pos, safe_t, vocab), (-1,)).astype(
      jnp.int32
  )
  flat_tok = jnp.reshape(
      jax.lax.broadcasted_iota(jnp.int32, (n, num_l), 0), (-1,)
  )
  sorted_t, sorted_tok = jax.lax.sort([flat_t, flat_tok], num_keys=1)
  boundaries = jnp.minimum(
      jnp.arange(v_blocks + 1, dtype=jnp.int32) * block_v, vocab
  )
  offsets = jnp.searchsorted(sorted_t, boundaries, side="left").astype(
      jnp.int32
  )
  local_v = jnp.where(
      sorted_t < vocab, jnp.remainder(sorted_t, block_v), 0
  ).astype(jnp.int32)
  packed = jnp.bitwise_or(
      jnp.left_shift(local_v, _POS_TOKEN_BITS), sorted_tok
  ).astype(jnp.int32)
  padded_packed = jnp.pad(packed, (0, _POS_GROUP), constant_values=0)
  return offsets, padded_packed


def _sum_banks(banks: tuple[jax.Ref, ...]) -> jax.Array:
  """Sums 1-bank or 4-bank VMEM scratch accumulators via pairwise tree add."""
  if len(banks) == 4:
    return (banks[0][...] + banks[1][...]) + (banks[2][...] + banks[3][...])
  return banks[0][...]


def _bce_bwd_kernel(
    emb_ref: jax.Ref,
    act_ref: jax.Ref,
    tgt_ref: jax.Ref | None,
    dloss_ref: jax.Ref,
    pos_refs: tuple[jax.Ref, jax.Ref, jax.Ref] | None,
    d_emb_ref: jax.Ref,
    d_act_ref: jax.Ref,
    de_banks: tuple[jax.Ref, ...],
    da_banks: tuple[jax.Ref, ...],
    *,
    block_n: int,
    block_v: int,
    padded_d: int,
    num_sublanes: int,
    n_blocks: int,
    v_blocks: int,
    vocab: int,
    labels: int,
    n_real: int,
    padded_n: int,
    global_vocab: int,
):
  """Pipelined Pallas backward kernel with VMEM d_act and sparse pos fusion."""
  v_idx = pl.program_id(0)

  @pl.when(v_idx == 0)
  def _init_d_act():
    z_act = jnp.zeros(da_banks[0].shape, jnp.float32)
    for b in da_banks:
      b[...] = z_act

  z_emb = jnp.zeros(de_banks[0].shape, jnp.float32)
  for b in de_banks:
    b[...] = z_emb

  inv_vocab = 1.0 / global_vocab
  col_ids = v_idx * block_v + jax.lax.broadcasted_iota(
      jnp.int32, (1, block_v), 1
  )
  valid_v = col_ids < vocab if vocab % block_v != 0 else None
  emb_block = (
      jnp.where(valid_v.T, emb_ref[...], 0.0)
      if valid_v is not None
      else emb_ref[...]
  )
  local_n_iota = jax.lax.broadcasted_iota(jnp.int32, (block_n, 1), 0)

  def n_loop_body(nc: jax.Array, _: None) -> None:
    n_slice = pl.ds(nc * block_n, block_n)
    act_sub = act_ref[n_slice, :]
    raw_scale = (dloss_ref[0, n_slice] * inv_vocab)[:, None]
    scale = (
        jnp.where(nc * block_n + local_n_iota < n_real, raw_scale, 0.0)
        if padded_n > n_real
        else raw_scale
    )

    logits = jax.lax.dot(
        act_sub,
        emb_block,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    probs = jax.nn.sigmoid(logits)
    if labels > 0:
      assert tgt_ref is not None
      y_true = _match_tile_targets(
          tgt_ref[:, n_slice], col_ids, labels, block_n
      )
      g = probs - y_true.astype(probs.dtype)
    else:
      g = probs
    if valid_v is not None:
      g = jnp.where(valid_v, g, 0.0)
    deriv = scale * g

    de_banks[0][...] = de_banks[0][...] + jax.lax.dot(
        deriv.astype(act_sub.dtype),
        act_sub,
        dimension_numbers=(((0,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    da_banks[0][n_slice, :] = da_banks[0][n_slice, :] + jax.lax.dot(
        deriv.astype(emb_block.dtype),
        emb_block,
        dimension_numbers=(((1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )

  if n_blocks == 1:
    n_loop_body(jnp.int32(0), None)
  else:
    jax.lax.fori_loop(0, n_blocks, n_loop_body, None)

  if pos_refs is not None:
    pos_offsets_ref, pos_packed_ref, pos_scale_ref = pos_refs
    start, end = pos_offsets_ref[v_idx], pos_offsets_ref[v_idx + 1]
    sub_iota = jax.lax.broadcasted_iota(jnp.int32, (num_sublanes, 1), 0)

    def _apply_pos(
        idx: jax.Array, valid: jax.Array | None, bank_idx: int
    ) -> None:
      packed_entry = pos_packed_ref[idx]
      local_v = jnp.right_shift(packed_entry, _POS_TOKEN_BITS)
      tok = jnp.bitwise_and(packed_entry, _POS_TOKEN_MASK)
      raw_s = pos_scale_ref[tok]
      s = jnp.where(valid, raw_s, 0.0) if valid is not None else raw_s
      v_sl = pl.ds(
          pl.multiple_of(
              (local_v // num_sublanes) * num_sublanes, num_sublanes
          ),
          num_sublanes,
      )
      t_sl = pl.ds(
          pl.multiple_of((tok // num_sublanes) * num_sublanes, num_sublanes),
          num_sublanes,
      )
      t_eq = sub_iota == (tok % num_sublanes)
      v_eq = sub_iota == (local_v % num_sublanes)
      t_mask = (valid & t_eq) if valid is not None else t_eq
      v_mask = (valid & v_eq) if valid is not None else v_eq
      act_row = jnp.broadcast_to(
          jnp.sum(
              jnp.where(t_mask, act_ref[t_sl, :].astype(jnp.float32), 0.0),
              axis=0,
              keepdims=True,
          ),
          (num_sublanes, padded_d),
      )
      emb_row = jnp.broadcast_to(
          jnp.sum(
              jnp.where(v_mask, emb_ref[v_sl, :].astype(jnp.float32), 0.0),
              axis=0,
              keepdims=True,
          ),
          (num_sublanes, padded_d),
      )
      de_b, da_b = de_banks[bank_idx], da_banks[bank_idx]
      de_b[v_sl, :] = de_b[v_sl, :] + jnp.where(v_eq, s * act_row, 0.0)
      da_b[t_sl, :] = da_b[t_sl, :] + jnp.where(t_eq, s * emb_row, 0.0)

    if len(de_banks) == 4:

      def pos_group_body(g_idx: jax.Array, _: None) -> None:
        base = start + g_idx * _POS_GROUP
        for u in range(_POS_GROUP):
          _apply_pos(base + u, base + u < end, u % len(de_banks))

      jax.lax.fori_loop(
          0,
          (end - start + _POS_GROUP - 1) // _POS_GROUP,
          pos_group_body,
          None,
      )
    else:
      jax.lax.fori_loop(start, end, lambda k, _: _apply_pos(k, None, 0), None)

  d_emb_ref[...] = _sum_banks(de_banks).astype(d_emb_ref.dtype)

  @pl.when(v_idx == v_blocks - 1)
  def _store_d_act():
    d_act_ref[...] = _sum_banks(da_banks).astype(d_act_ref.dtype)


def _bce_bwd_pallas(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "B N"],
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    vocab_offset: int = 0,
) -> tuple[
    jt.Float[jt.Array, "B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Pallas TPU per-shard chunked backward for BCE."""
  if not config.accumulate_d_act_in_vmem:
    return _bce_bwd_pallas_cutbce(
        config, d_loss, activations, embeddings, targets, vocab_offset
    )

  lane = _pallas_lane()
  num_sublanes = _pallas_sublane()
  batch, seq_len, hidden = activations.shape
  n = batch * seq_len
  block_n = pl.align_to(min(config.block_n, max(n, lane)), lane)
  if n >= lane and n % block_n != 0:
    block_n = _select_block_n(n, block_n, lane)
  vocab = embeddings.shape[0]
  # Keep `config`'s `block_v` so `_bce_bwd_pallas` agrees with
  # `_bce_bwd_pallas_chunked_n` (lowering `block_n` only shrinks logit tiles).
  padded_d, block_v = _effective_block_v(config, hidden, vocab)
  global_vocab = vocab if config.global_vocab is None else config.global_vocab
  n_blocks = (n + block_n - 1) // block_n
  v_blocks = (vocab + block_v - 1) // block_v
  vocab_hbm = _table_hbm_rows(config, vocab, block_v, v_blocks)
  raw_labels = targets.shape[-1]
  labels = 0 if config.optimize_large_l else raw_labels

  # Rebase global target ids onto this shard's local rows here rather than
  # inside the kernel: under vocab sharding `vocab_offset` is a tracer, and a
  # tracer cannot be bound into a Pallas kernel as a static argument. Ids
  # belonging to other shards land outside [0, vocab) and simply never match.
  targets = targets - vocab_offset

  padded_n = n_blocks * block_n
  vmem_budget = _pallas_vmem_budget()
  # Bound combined 4-byte SMEM entries: padded_packed (n * raw_labels +
  # _POS_GROUP), pos_offsets (v_blocks + 1), and pos_scale (padded_n).
  smem_pos_entries = n * raw_labels + _POS_GROUP + v_blocks + 1 + padded_n
  fuse_pos = (
      config.fuse_bwd_pos_correction
      and config.optimize_large_l
      and _supports_pallas_sublane_gather()
      and raw_labels > 0
      and block_v <= _MAX_PACKED_DIM
      and padded_n <= _MAX_PACKED_DIM
      and smem_pos_entries <= _MAX_SMEM_POS_ENTRIES
  )
  # Use float32 for logit/accumulator VMEM budgeting even when embeddings are
  # bf16 so 4-bank selection never undercounts float32 scratch tiles.
  base_vmem_bytes = (
      _vocab_bytes_per_block_v(padded_d, block_n, jnp.float32) * block_v
      + _TOKEN_VMEM_TILES * padded_n * padded_d * 4
  )
  extra_4bank_bytes = 3 * (block_v + padded_n) * padded_d * 4
  fits_4banks = fuse_pos and (base_vmem_bytes + extra_4bank_bytes) <= int(
      vmem_budget * _POS_4BANK_VMEM_RATIO
  )
  pos_banks = 4 if fits_4banks else 1

  activations_2d = _pad_2d(
      jnp.reshape(activations, (n, hidden)), padded_n, hidden
  )
  activations_padded = _pad_2d(activations_2d, padded_n, padded_d)
  dloss_2d = _pad_2d(jnp.reshape(d_loss, (n, 1)), padded_n, 1)
  embeddings_padded = _pad_2d(embeddings, vocab_hbm, padded_d)
  targets_2d = jnp.reshape(targets, (n, -1))
  targets_padded, tgt_spec = _prepare_pallas_targets(
      targets_2d, labels, padded_n, padded_n, num_sublanes, is_2d_grid=False
  )

  if fuse_pos:
    pos_args = (
        *_build_bwd_pos_buckets(targets_2d, vocab, block_v, v_blocks),
        (-dloss_2d[:, 0] * (1.0 / global_vocab)).astype(jnp.float32),
    )
    pos_specs = tuple(
        pl.BlockSpec(x.shape, lambda v: (0,), memory_space=pltpu.SMEM)
        for x in pos_args
    )
  else:
    pos_args, pos_specs = None, None

  dloss_padded = jnp.transpose(dloss_2d, (1, 0)).astype(embeddings.dtype)
  emb_vmem = pltpu.VMEM((block_v, padded_d), jnp.float32)
  act_vmem = pltpu.VMEM((padded_n, padded_d), jnp.float32)

  d_emb_padded, d_act_padded = pl.pallas_call(
      functools.partial(
          _bce_bwd_kernel,
          block_n=block_n,
          block_v=block_v,
          padded_d=padded_d,
          num_sublanes=num_sublanes,
          n_blocks=n_blocks,
          v_blocks=v_blocks,
          vocab=vocab,
          labels=labels,
          n_real=n,
          padded_n=padded_n,
          global_vocab=global_vocab,
      ),
      out_shape=(
          jax.ShapeDtypeStruct((vocab_hbm, padded_d), embeddings.dtype),
          jax.ShapeDtypeStruct((padded_n, padded_d), activations.dtype),
      ),
      grid=(v_blocks,),
      in_specs=(
          pl.BlockSpec((block_v, padded_d), lambda v: (v, 0)),
          pl.BlockSpec((padded_n, padded_d), lambda v: (0, 0)),
          tgt_spec,
          pl.BlockSpec((1, padded_n), lambda v: (0, 0)),
          pos_specs,
      ),
      out_specs=(
          pl.BlockSpec((block_v, padded_d), lambda v: (v, 0)),
          pl.BlockSpec((padded_n, padded_d), lambda v: (0, 0)),
      ),
      scratch_shapes=((emb_vmem,) * pos_banks, (act_vmem,) * pos_banks),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=vmem_budget,
      ),
      interpret=_pallas_interpret(),
  )(
      embeddings_padded,
      activations_padded,
      targets_padded,
      dloss_padded,
      pos_args,
  )

  d_emb = d_emb_padded[:vocab, :hidden]
  d_act_2d = d_act_padded[:n, :hidden]

  if config.optimize_large_l and not fuse_pos:
    d_act_2d, d_emb = _apply_bwd_pos_correction(
        d_act_2d,
        d_emb,
        activations_2d[:n],
        embeddings,
        targets_2d,
        dloss_2d[:n],
        1.0 / global_vocab,
    )

  d_activations = jnp.reshape(d_act_2d, (batch, seq_len, hidden))
  return d_activations, d_emb


def _max_safe_chunk_n(
    vmem_budget: int,
    padded_d: int,
    block_v: int,
    block_n: int = _BLOCK_N,
    target_ratio: float | None = None,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
  """Returns maximum safe chunk_n to prevent VMEM OOM.

  The vocabulary-side buffers stay resident in VMEM for the whole vocabulary
  grid, so the token axis may only use what they leave behind. Subtracting that
  working set from the budget gives the token axis a ceiling derived from the
  chip's actual VMEM capacity, rather than a fixed element count that happens
  to fit one particular generation.

  Args:
    vmem_budget: Usable Pallas VMEM allocation budget, in bytes.
    padded_d: Hidden size padded up to the vector lane width.
    block_v: Vocabulary tile size the kernel will run with.
    block_n: Token-axis tile size of the kernel's inner loop.
    target_ratio: Fraction of `vmem_budget` the backward pass may claim.
    dtype: Element type of the activations and embeddings.

  Returns:
    The largest lane-aligned token chunk that fits alongside the vocabulary
    working set.
  """
  if target_ratio is None:
    target_ratio = _TARGET_RATIO
  bytes_per_element = jnp.dtype(dtype).itemsize
  share = (
      _SMALL_VMEM_SHARE if vmem_budget <= 32 * _BYTES_IN_MB else target_ratio
  )

  # NOMUTANTS -- max_safe is calculated based on VMEM budget.
  vocab_bytes = _vocab_bytes_per_block_v(padded_d, block_n, dtype) * block_v
  available = max(0, int(vmem_budget * share) - vocab_bytes)

  # Conservative VMEM usage approx: chunk_n * padded_d * bytes_per_element * 3.
  # This allocates space for double buffering (1 load + 2 stores) to safely
  # accommodate future optimizations, even though it is currently
  # single-buffered.
  bytes_per_token = _TOKEN_VMEM_TILES * padded_d * bytes_per_element
  max_safe = available // bytes_per_token

  # Round down to the hardware vector register lane size. `pl.align_to` rounds
  # up, which would overshoot a ceiling, so the multiple is taken explicitly.
  lane = _pallas_lane()
  max_safe = (max_safe // lane) * lane

  # Floor at `_MIN_CHUNK_TILES` full vector-lane tiles so that a chunk is always
  # large enough to amortize kernel launch and DMA dispatch overhead.
  return max(_MIN_CHUNK_TILES * lane, max_safe)


def _balanced_chunk_n(
    n: int, max_chunk_n: int, alignment: int | None = None
) -> int:
  """Spreads `n` elements evenly over the fewest chunks <= `max_chunk_n`.

  `max_chunk_n` is a VMEM ceiling, not a target. Running at the ceiling pads
  `n` up to a multiple of it and can waste close to a full chunk of compute:
  N=65536 against a 48768 ceiling processes 97536 rows, ~49% overhead, which
  measured ~46% slower end-to-end than an evenly balanced split. Dividing the
  tokens across the same number of chunks stays inside the budget while
  keeping total padding below one alignment unit per chunk.

  Args:
    n: Total number of elements (tokens or vocab rows).
    max_chunk_n: Largest chunk the VMEM budget allows.
    alignment: Alignment unit; defaults to `_pallas_lane()`.

  Returns:
    An aligned chunk size no larger than `max_chunk_n`.
  """
  if alignment is None:
    alignment = _pallas_lane()
  n_chunks = (n + max_chunk_n - 1) // max_chunk_n
  balanced = pl.align_to((n + n_chunks - 1) // n_chunks, alignment)
  return min(max_chunk_n, balanced)


def _bce_bwd_pallas_chunked_n(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "B N"],
    activations: jt.Float[jt.Array, "B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "B N L"],
    vocab_offset: int = 0,
) -> tuple[
    jt.Float[jt.Array, "B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Wraps _bce_bwd_pallas by chunking the N (sequence) dimension in JAX."""
  batch, seq_len, hidden = activations.shape
  n = batch * seq_len

  vocab = embeddings.shape[0]
  padded_d, block_v = _effective_block_v(config, hidden, vocab)
  vmem_budget = _pallas_vmem_budget()
  max_chunk_n = _max_safe_chunk_n(
      vmem_budget, padded_d, block_v, config.block_n
  )
  if n <= max_chunk_n:
    return _bce_bwd_pallas(
        config, d_loss, activations, embeddings, targets, vocab_offset
    )

  chunk_n = _balanced_chunk_n(n, max_chunk_n)

  # Reshape inputs to 2D
  activations_2d = jnp.reshape(activations, (n, hidden))
  dloss_2d = jnp.reshape(d_loss, (n, 1))
  targets_2d = jnp.reshape(targets, (n, -1))

  n_chunks = (n + chunk_n - 1) // chunk_n
  padded_n = n_chunks * chunk_n

  if padded_n > n:
    pad_len = padded_n - n
    activations_padded = jnp.pad(activations_2d, ((0, pad_len), (0, 0)))
    dloss_padded = jnp.pad(dloss_2d, ((0, pad_len), (0, 0)))
    targets_padded = jnp.pad(
        targets_2d, ((0, pad_len), (0, 0)), constant_values=-1
    )
  else:
    activations_padded = activations_2d
    dloss_padded = dloss_2d
    targets_padded = targets_2d

  act_chunks = jnp.reshape(activations_padded, (n_chunks, chunk_n, hidden))
  dloss_chunks = jnp.reshape(dloss_padded, (n_chunks, chunk_n))
  tgt_chunks = jnp.reshape(targets_padded, (n_chunks, chunk_n, -1))

  act_chunks_3d = jnp.reshape(act_chunks, (n_chunks, 1, chunk_n, hidden))
  dloss_chunks_3d = jnp.reshape(dloss_chunks, (n_chunks, 1, chunk_n))
  tgt_chunks_3d = jnp.reshape(tgt_chunks, (n_chunks, 1, chunk_n, -1))

  def loop_body(carry, x):
    (d_emb_acc,) = carry
    act_chunk, dloss_chunk, tgt_chunk = x

    d_act_chunk, d_emb_contrib = _bce_bwd_pallas(
        config,
        dloss_chunk,
        act_chunk,
        embeddings,
        tgt_chunk,
        vocab_offset=vocab_offset,
    )

    return (d_emb_acc + d_emb_contrib,), d_act_chunk

  init = (jnp.zeros_like(embeddings),)
  (d_embeddings,), d_act_chunks = jax.lax.scan(
      loop_body,
      init,
      (act_chunks_3d, dloss_chunks_3d, tgt_chunks_3d),
  )

  d_act_padded = jnp.reshape(d_act_chunks, (padded_n, hidden))
  if padded_n > n:
    d_act_2d = d_act_padded[:n, :]
  else:
    d_act_2d = d_act_padded

  d_activations = jnp.reshape(d_act_2d, (batch, seq_len, hidden))
  return d_activations, d_embeddings


def _bce_bwd_scan_groups(
    step_fn: Callable[
        [
            jt.Float[jt.Array, "B N"],
            jt.Float[jt.Array, "B N D"],
            jt.Int[jt.Array, "B N L"],
        ],
        tuple[jt.Float[jt.Array, "B N D"], jt.Float[jt.Array, "V D"]],
    ],
    d_loss: jt.Float[jt.Array, "X B N"],
    activations: jt.Float[jt.Array, "X B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "X B N L"] | jt.Int[jt.Array, "B N L"],
) -> tuple[
    jt.Float[jt.Array, "X B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Runs a 3D backward `step_fn` over the leading group axis of a 4D input.

  A Python ``for`` over ``activations.shape[0]`` emits one independent program
  per group, so XLA is free to run the groups concurrently and hold one
  ``[V, D]`` embedding-gradient buffer live per group; measured peak temp then
  grows as ``groups * V * D * 4`` bytes and does not shrink with ``block_v``.
  ``jax.lax.scan`` emits a single loop body with one carried accumulator
  instead, which bounds the embedding gradient to one ``[V, D]`` buffer however
  many groups there are (and compiles the body once rather than ``groups``
  times).

  Groups are visited in index order and summed into the carry in that same
  order, exactly as the unrolled loop did, so the result is unchanged
  element-for-element.

  Args:
    step_fn: The 3D backward pass to apply to one group, called as ``step_fn(
      d_loss_g, activations_g, targets_g)`` and returning ``(d_activations_g,
      d_embeddings_g)``.
    d_loss: Gradient of the loss with respect to the per-position losses, of
      shape ``[X, B, N]``.
    activations: Hidden-state outputs of shape ``[X, B, N, D]``.
    embeddings: Output embedding / unembedding weights of shape ``[V, D]``.
    targets: Target token ids, either ``[X, B, N, L]`` or a 3D ``[B, N, L]``
      array shared across the group axis.

  Returns:
    Gradient of the loss with respect to the activations and embeddings.
  """
  # A 3D `targets` is shared across groups, so it stays a closed-over constant
  # rather than being sliced per iteration; only the group-major arrays are
  # scanned over.
  shared_targets = targets.ndim == 3

  def scan_body(
      d_emb_acc: jt.Float[jt.Array, "V D"],
      xs: tuple[jt.Array, ...],
  ) -> tuple[jt.Float[jt.Array, "V D"], jt.Float[jt.Array, "B N D"]]:
    if shared_targets:
      d_loss_g, act_g = xs
      tgt_g = targets
    else:
      d_loss_g, act_g, tgt_g = xs
    d_act_g, d_emb_g = step_fn(d_loss_g, act_g, tgt_g)
    return d_emb_acc + d_emb_g, d_act_g

  xs = (
      (d_loss, activations)
      if shared_targets
      else (d_loss, activations, targets)
  )
  d_embeddings, d_activations = jax.lax.scan(
      scan_body, jnp.zeros_like(embeddings), xs
  )
  return d_activations, d_embeddings


def _bce_bwd_pure_jax(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "... B N"],
    activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
    vocab_offset: int = 0,
) -> tuple[
    jt.Float[jt.Array, "... B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Pure JAX backward pass for binary cross entropy."""
  if activations.ndim == 4:
    return _bce_bwd_scan_groups(
        lambda d_loss_g, act_g, tgt_g: _bce_bwd_pure_jax(
            config, d_loss_g, act_g, embeddings, tgt_g, vocab_offset
        ),
        d_loss,
        activations,
        embeddings,
        targets,
    )

  batch, seq_len, hidden = activations.shape
  vocab, _ = embeddings.shape
  n = batch * seq_len
  # `vocab` is shard-local; the forward normalizes by the global vocab size.
  global_vocab = vocab if config.global_vocab is None else config.global_vocab
  inv_vocab = 1.0 / global_vocab
  block_v = min(config.block_v, vocab)

  activations_2d = jnp.reshape(activations, (n, hidden))
  targets_2d = jnp.reshape(targets, (n, -1))
  dloss_2d = jnp.reshape(d_loss, (n, 1))

  # Chunked scan backward pass without tensor padding
  v_blocks = int(np.ceil(vocab / block_v))
  scan_targets = targets_2d[:, :0] if config.optimize_large_l else targets_2d

  def scan_body(carry, j):
    d_act_acc, d_emb_acc = carry
    actual_start = jnp.maximum(0, jnp.minimum(j * block_v, vocab - block_v))
    emb_chunk = jax.lax.dynamic_slice_in_dim(embeddings, actual_start, block_v)

    logits = jax.lax.dot(
        activations_2d,
        emb_chunk,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.DEFAULT,
    )
    probs = jax.nn.sigmoid(logits)

    chunk_indices = actual_start + jnp.arange(block_v)
    valid_mask = chunk_indices >= j * block_v

    targets_chunk = jnp.zeros((n, block_v), dtype=jnp.bool_)
    rel_targets = scan_targets - (actual_start + vocab_offset)
    chunk_cols = jnp.arange(block_v)[None, :]
    for l_idx in range(scan_targets.shape[-1]):
      targets_chunk = targets_chunk | (
          rel_targets[:, l_idx : l_idx + 1] == chunk_cols
      )

    d_logits_chunk = (
        jnp.where(targets_chunk, probs - 1.0, probs)
        * valid_mask[None, :]
        * (dloss_2d * inv_vocab)
    )

    d_act_contrib = jax.lax.dot(
        d_logits_chunk,
        emb_chunk,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=activations.dtype,
        precision=jax.lax.Precision.DEFAULT,
    )
    d_emb_chunk = jax.lax.dot(
        d_logits_chunk,
        activations_2d,
        dimension_numbers=(((0,), (0,)), ((), ())),
        preferred_element_type=embeddings.dtype,
        precision=jax.lax.Precision.DEFAULT,
    )

    curr_slice = jax.lax.dynamic_slice(
        d_emb_acc, (actual_start, 0), (block_v, hidden)
    )
    d_emb_acc = jax.lax.dynamic_update_slice(
        d_emb_acc, curr_slice + d_emb_chunk, (actual_start, 0)
    )

    return (d_act_acc + d_act_contrib, d_emb_acc), None

  init = (jnp.zeros_like(activations_2d), jnp.zeros_like(embeddings))
  (d_act_final, d_embeddings), _ = jax.lax.scan(
      scan_body, init, jnp.arange(v_blocks)
  )

  if config.optimize_large_l:
    d_act_final, d_embeddings = _apply_bwd_pos_correction(
        d_act_final,
        d_embeddings,
        activations_2d,
        embeddings,
        targets_2d - vocab_offset,
        dloss_2d,
        inv_vocab,
    )

  d_activations = jnp.reshape(d_act_final, (batch, seq_len, hidden))
  return d_activations, d_embeddings


def _bce_bwd_sharded(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "... B N"],
    activations: jt.Float[jt.Array, "... B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "... B N L"],
) -> tuple[
    jt.Float[jt.Array, "... B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Sharding-aware dispatcher for BCE backward."""
  _check_not_partially_manual(jax.sharding.get_abstract_mesh())
  mesh = None
  act_spec = None
  emb_spec = None

  if config.mesh is not None and config.act_spec is not None:
    mesh = config.mesh
    act_spec = config.act_spec
    emb_spec = config.emb_spec or jax.sharding.PartitionSpec()
    act_sharding = jax.sharding.NamedSharding(mesh, act_spec)
    is_sharded = _has_non_manual_axes(mesh)
  else:
    act_sharding = _get_sharding(activations)
    emb_sharding = _get_sharding(embeddings)
    is_sharded = (
        isinstance(act_sharding, jax.sharding.NamedSharding)
        and _has_non_manual_axes(act_sharding.mesh)
        and isinstance(emb_sharding, jax.sharding.NamedSharding)
    )
    if is_sharded:
      act_spec = act_sharding.spec  # pyrefly: ignore[missing-attribute]
      emb_spec = emb_sharding.spec
      mesh = act_sharding.mesh  # pyrefly: ignore[missing-attribute]

  if not is_sharded:
    if not config.use_pallas:
      return _bce_bwd_pure_jax(config, d_loss, activations, embeddings, targets)
    if activations.ndim == 4:
      return _bce_bwd_loop_fallback(
          config, d_loss, activations, embeddings, targets
      )
    return _bce_bwd_pallas_chunked_n(
        config, d_loss, activations, embeddings, targets
    )

  if emb_spec is None:
    emb_spec = jax.sharding.PartitionSpec()
  _check_vocab_replicated_in_d(emb_spec)

  full_act_spec = tuple(act_spec) + (None,) * (  # pyrefly: ignore[bad-argument-type]
      activations.ndim - len(act_spec)  # pyrefly: ignore[bad-argument-type]
  )
  act_spec = jax.sharding.PartitionSpec(*full_act_spec)

  hidden_axis_name = act_spec[-1]
  if hidden_axis_name is not None:
    replicated_activations = _replicate_hidden_dim(activations)
    new_spec_list = list(act_spec)
    new_spec_list[-1] = None
    local_act_spec = jax.sharding.PartitionSpec(*new_spec_list)
  else:
    replicated_activations = activations
    local_act_spec = act_spec

  vocab_axis_name = emb_spec[0] if emb_spec else None

  dp_axes = []
  for axis in local_act_spec:
    if axis is not None and axis != vocab_axis_name:
      dp_axes.append(axis)

  def _bwd_local_with_reduction(d_loss_, act_, emb_, tgt_):
    if vocab_axis_name is not None:
      vocab_offset = jax.lax.axis_index(vocab_axis_name) * emb_.shape[0]
    else:
      vocab_offset = 0
    if not config.use_pallas:
      d_act, d_emb = _bce_bwd_pure_jax(
          config, d_loss_, act_, emb_, tgt_, vocab_offset=vocab_offset
      )
    else:
      if act_.ndim == 4:
        d_act, d_emb = _bce_bwd_loop_fallback(
            config, d_loss_, act_, emb_, tgt_, vocab_offset=vocab_offset
        )
      else:
        d_act, d_emb = _bce_bwd_pallas_chunked_n(
            config, d_loss_, act_, emb_, tgt_, vocab_offset=vocab_offset
        )
    if dp_axes:
      d_emb = jax.lax.psum(d_emb, axis_name=dp_axes)
    if vocab_axis_name is not None:
      d_act = jax.lax.psum(d_act, axis_name=vocab_axis_name)
    return d_act, d_emb

  # A 3D `[B, N, L]` `targets` is shared across the leading group axis of 4D
  # activations, so it needs its own spec: reusing `local_act_spec` would hand
  # `shard_map` a rank-4 spec for a rank-3 operand. Dropping the leading entry
  # also expresses the right semantics, replicating `targets` over whatever
  # mesh axis the group axis is sharded on.
  if targets.ndim == replicated_activations.ndim:
    local_tgt_spec = local_act_spec
  else:
    local_tgt_spec = jax.sharding.PartitionSpec(*local_act_spec[1:])

  d_act_replicated, d_emb = jax.shard_map(
      _bwd_local_with_reduction,
      mesh=mesh,
      in_specs=(
          jax.sharding.PartitionSpec(*local_act_spec[:-1]),
          local_act_spec,
          emb_spec,
          local_tgt_spec,
      ),
      out_specs=(
          local_act_spec,
          emb_spec,
      ),
      check_vma=False,
  )(
      d_loss,
      replicated_activations,
      embeddings,
      targets,
  )

  if hidden_axis_name is not None:
    d_activations = jax.lax.with_sharding_constraint(
        d_act_replicated, act_sharding
    )
  else:
    d_activations = d_act_replicated

  return d_activations, d_emb


def _bce_bwd_loop_fallback(
    config: BCEConfig,
    d_loss: jt.Float[jt.Array, "X B N"],
    activations: jt.Float[jt.Array, "X B N D"],
    embeddings: jt.Float[jt.Array, "V D"],
    targets: jt.Int[jt.Array, "X B N L"] | jt.Int[jt.Array, "B N L"],
    vocab_offset: int = 0,
) -> tuple[
    jt.Float[jt.Array, "X B N D"],
    jt.Float[jt.Array, "V D"],
]:
  """Sequential loop fallback over the group dimension.

  Applicable to activations with an extra dimension before the batch axis;
  `_bce_bwd_pallas_chunked_n` only accepts a 3D `[B, N, D]` array. The groups
  are serialized by `_bce_bwd_scan_groups` so that only one `[V, D]` embedding
  gradient is live at a time.

  Args:
    config: BCE config.
    d_loss: Gradient of the loss with respect to the per-position losses, of
      shape ``[X, B, N]``.
    activations: Hidden-state outputs of shape ``[X, B, N, D]``.
    embeddings: Output embedding / unembedding weights of shape ``[V, D]``.
    targets: Target token ids, either ``[X, B, N, L]`` or a 3D ``[B, N, L]``
      array shared across the group axis.
    vocab_offset: Vocab offset for the current chunk.

  Returns:
    Gradient of the loss with respect to the activations and embeddings.
  """
  return _bce_bwd_scan_groups(
      lambda d_loss_g, act_g, tgt_g: _bce_bwd_pallas_chunked_n(
          config, d_loss_g, act_g, embeddings, tgt_g, vocab_offset
      ),
      d_loss,
      activations,
      embeddings,
      targets,
  )
