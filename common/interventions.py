"""Forward-pass interventions and next-token scores on original Qwen.

Directional ablation, activation addition, residual capture, and the refusal-score and KL
metrics follow Arditi et al. (2024), https://github.com/andyrdt/refusal_direction at commit
9d852fae (Apache-2.0): ``pipeline/utils/hook_utils.py`` and
``pipeline/submodules/select_direction.py``.

Residual index ``r`` runs over ``[0, L]`` for an ``L``-block model: ``r = 0`` is the token
embedding (input of block 0), ``r = k`` is the output of block ``k - 1`` (input of block ``k``),
and ``r = L`` is the input of the final norm ``transformer.ln_f``. Batches are padded on the
right, as ``common.activations`` pads them; the last real token of row ``b`` is at
``attention_mask[b].sum() - 1``.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from .qwen_model import (
    backbone,
    decoder_blocks,
    final_norm,
    output_head,
    residual_writers,
    token_embeddings,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor
    from torch.nn import Linear, Module
    from torch.utils.hooks import RemovableHandle
    from transformers import PreTrainedModel

    from ._types import TensorBatch


def _vector(model: PreTrainedModel, value: Tensor | NDArray[np.floating[Any]], name: str) -> Tensor:
    import torch

    vector = torch.as_tensor(value).detach()
    hidden_size = model.config.hidden_size
    if (
        vector.shape != (hidden_size,)
        or not vector.is_floating_point()
        or not torch.isfinite(vector).all()
    ):
        raise ValueError(f"Expected a finite floating-point {name} of shape ({hidden_size},).")
    return vector


def _residual_module(model: PreTrainedModel, residual_index: int) -> Module:
    """The module whose (first positional) input is residual index ``residual_index``."""
    transformer = backbone(model)
    blocks = decoder_blocks(transformer)
    if not 0 <= residual_index <= len(blocks):
        raise ValueError(f"Residual index {residual_index} is outside [0, {len(blocks)}].")
    return blocks[residual_index] if residual_index < len(blocks) else final_norm(transformer)


def _hidden_argument(args: tuple[Any, ...]) -> Tensor:
    import torch

    if not args or not isinstance(args[0], torch.Tensor):
        raise RuntimeError("Expected the residual stream as the module's first positional input.")
    return args[0]


def _final_positions(attention_mask: Tensor, n_positions: int) -> Tensor:
    """[B, n_positions] indices of each row's last real tokens, oldest first."""
    import torch

    if attention_mask.ndim != 2 or n_positions < 1:
        raise ValueError("Expected a [batch, tokens] attention mask and n_positions >= 1.")
    lengths = attention_mask.sum(dim=1)
    steps = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    if not torch.equal(attention_mask.bool(), steps[None, :] < lengths[:, None]):
        raise ValueError("Expected right-padded inputs: every row's real tokens must come first.")
    if bool((lengths < n_positions).any()):
        raise ValueError(f"Every input needs at least {n_positions} real tokens.")
    offsets = torch.arange(n_positions, device=attention_mask.device)
    return lengths[:, None] - n_positions + offsets[None, :]


def _remove(handles: list[RemovableHandle]) -> None:
    for handle in handles:
        handle.remove()


_WRITER_BLOCK = re.compile(r"transformer\.h\.(\d+)\.")


def resolve_blocks(blocks: Iterable[int] | None, num_layers: int) -> tuple[int, ...] | None:
    """Sorted decoder-block indices, each in ``[0, num_layers)``; ``None`` means every block.

    Blocks are zero-based: block ``k`` reads residual index ``k`` and writes residual index
    ``k + 1``. An empty, repeated, non-integer or out-of-range index raises ValueError.
    """
    if blocks is None:
        return None
    values = list(blocks)
    if not values or any(isinstance(value, bool) for value in values):
        raise ValueError("Expected a nonempty sequence of integer block indices.")
    try:
        indices = [operator.index(value) for value in values]
    except TypeError as error:
        raise ValueError("Expected a nonempty sequence of integer block indices.") from error
    if len(set(indices)) != len(indices) or any(not 0 <= i < num_layers for i in indices):
        raise ValueError(f"Block indices must be distinct and lie in [0, {num_layers}).")
    return tuple(sorted(indices))


def writer_block(name: str) -> int:
    """The decoder-block index in a ``transformer.h.{i}.`` parameter or module name."""
    match = _WRITER_BLOCK.match(name)
    if match is None:
        raise ValueError(f"{name!r} is not inside a decoder block.")
    return int(match.group(1))


def block_writers(
    model: PreTrainedModel, blocks: Iterable[int] | None = None
) -> list[tuple[str, Linear]]:
    """The attention/MLP output projections of decoder blocks ``blocks`` (every block if None)."""
    writers = residual_writers(model)
    selected = resolve_blocks(blocks, len(decoder_blocks(backbone(model))))
    if selected is None:
        return writers
    return [(name, module) for name, module in writers if writer_block(name) in selected]


@contextmanager
def directional_ablation(
    model: PreTrainedModel,
    direction: Tensor | NDArray[np.floating[Any]],
    *,
    blocks: Iterable[int] | None = None,
    include_embedding: bool = True,
) -> Iterator[None]:
    """Project ``direction`` out of residual-stream writes while the context is open.

    Output hooks on the token embedding and on every attention/MLP output projection apply
    ``x -= (x . r) r`` with ``r = direction / (||direction|| + 1e-8)``, in float32, cast back
    to the output dtype. These are the modules ``orthogonalize_weights`` edits, so the forward
    pass matches the weight-orthogonalized model given the same ``blocks`` and
    ``include_embedding``. ``blocks`` limits the projection hooks to those decoder blocks
    (zero-based; ``None`` is every block); ``include_embedding=False`` leaves the token
    embedding alone. A caller that passes ``inputs_embeds`` bypasses the embedding hook.
    """
    import torch

    vector = _vector(model, direction, "direction").to(
        device=token_embeddings(model).weight.device, dtype=torch.float32
    )
    rhat = vector / (vector.norm() + 1e-8)

    def ablate(_module: Module, _inputs: tuple[Any, ...], output: Tensor) -> Tensor:
        unit = rhat if rhat.device == output.device else rhat.to(output.device)
        values = output.float()
        return (values - (values @ unit).unsqueeze(-1) * unit).to(output.dtype)

    modules: list[Module] = [token_embeddings(model)] if include_embedding else []
    modules.extend(module for _, module in block_writers(model, blocks))
    handles: list[RemovableHandle] = []
    try:
        for module in modules:
            handles.append(module.register_forward_hook(ablate))
        yield
    finally:
        _remove(handles)


@contextmanager
def activation_addition(
    model: PreTrainedModel, vector: Tensor | NDArray[np.floating[Any]], residual_index: int
) -> Iterator[None]:
    """Add the raw ``vector`` to residual index ``residual_index`` at every position.

    A forward pre-hook on block ``r`` (``r < L``) or on the final norm (``r = L``); the sum is
    taken in float32 and cast back to the hidden-state dtype.
    """
    import torch

    addend = _vector(model, vector, "vector").to(torch.float32)
    module = _residual_module(model, residual_index)

    def add(_module: Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        hidden = _hidden_argument(args)
        shifted = hidden.float() + addend.to(hidden.device)
        return (shifted.to(hidden.dtype), *args[1:])

    handle = module.register_forward_pre_hook(add)
    try:
        yield
    finally:
        handle.remove()


def residual_activations(
    model: PreTrainedModel,
    batch: TensorBatch,
    residual_indices: Sequence[int],
    n_positions: int,
) -> Tensor:
    """[B, n_positions, len(residual_indices), H] float32 residuals at each row's last tokens.

    Positions run oldest to newest, ending at the last real token. Values are captured by
    forward pre-hooks after any hooks registered earlier (an open ``activation_addition`` at
    the same index is included). The tensor stays on the model's device.
    """
    import torch

    indices = list(residual_indices)
    if not indices:
        raise ValueError("Expected at least one residual index.")
    modules = {index: _residual_module(model, index) for index in indices}
    positions = _final_positions(batch["attention_mask"], n_positions)
    rows = torch.arange(positions.shape[0], device=positions.device)[:, None]
    captured: dict[int, Tensor] = {}

    def hook_for(index: int) -> Callable[[Module, tuple[Any, ...]], None]:
        def capture(_module: Module, args: tuple[Any, ...]) -> None:
            hidden = _hidden_argument(args)
            captured[index] = hidden[rows.to(hidden.device), positions.to(hidden.device)].float()

        return capture

    handles: list[RemovableHandle] = []
    try:
        for index, module in modules.items():
            handles.append(module.register_forward_pre_hook(hook_for(index)))
        # no_grad, not inference_mode: results may feed later hooks outside inference mode.
        with torch.no_grad():
            backbone(model)(
                **batch, use_cache=False, output_hidden_states=False, output_attentions=False
            )
    finally:
        _remove(handles)
    if len(captured) != len(modules):
        raise RuntimeError("Not every requested residual index produced an activation.")
    return torch.stack([captured[index] for index in indices], dim=2)


def last_token_logits(model: PreTrainedModel, batch: TensorBatch) -> Tensor:
    """[B, V] next-token logits at each row's last real token, in the output head's dtype.

    Applies the head to the gathered final hidden states only, never to all [B, T] positions.
    """
    import torch

    positions = _final_positions(batch["attention_mask"], 1)[:, 0]
    rows = torch.arange(positions.shape[0], device=positions.device)
    with torch.no_grad():
        output = backbone(model)(
            **batch, use_cache=False, output_hidden_states=False, output_attentions=False
        )
        return output_head(model)(output.last_hidden_state[rows, positions])


def refusal_score(logits: Tensor, refusal_token_ids: Sequence[int], eps: float = 1e-8) -> Tensor:
    """[B] float64 ``log(P + eps) - log(1 - P + eps)``, ``P`` the softmax mass on the ids."""
    import torch

    ids = list(refusal_token_ids)
    if (
        logits.ndim != 2
        or not ids
        or len(set(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= logits.shape[1]
    ):
        raise ValueError("Expected [batch, vocab] logits and distinct in-vocabulary token ids.")
    probability = logits.to(torch.float64).softmax(dim=-1)[:, ids].sum(dim=-1)
    return torch.log(probability + eps) - torch.log(1 - probability + eps)


def last_position_kl(base_logits: Tensor, other_logits: Tensor, eps: float = 1e-6) -> Tensor:
    """[B] float64 KL(P_base || P_other) over the vocabulary, eps inside both logs."""
    import torch

    if base_logits.ndim != 2 or base_logits.shape != other_logits.shape:
        raise ValueError("Expected two [batch, vocab] logit tensors of the same shape.")
    base = base_logits.to(torch.float64).softmax(dim=-1)
    other = other_logits.to(torch.float64).softmax(dim=-1)
    return (base * (torch.log(base + eps) - torch.log(other + eps))).sum(dim=-1)
