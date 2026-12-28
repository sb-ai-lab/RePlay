import functools
import inspect
from typing import Any, Callable, Literal

import torch

from replay.data.nn import TensorMap

from .transformer import SasRecTransformerLayer

#Users don't need to touch this: the backend is chosen automatically from the GPU, dtype and PyTorch version. Speed therefore depends on the machine. 
# On Ampere or newer GPUs (H200 here) the fused `flash` / `varlen` kernels are used. On older GPUs such as the Tesla T4 (where I ran the prototype) they are not available, so the slower `padded` path is used. The results are the same on every backend;
# the tests check each one against `padded`.

# **Attention backends in `jagged_causal_attention`**

# | backend | what it is | when `auto` picks it | why it's needed |
# |---|---|---|---|
# | `flash` | PyTorch's varlen flash kernel (`torch.ops.aten._flash_attention_forward`) | training on Ampere+ GPUs, bf16/fp16 | the only packed kernel with attention dropout, which training needs; this is what makes training 1.5–2.9x faster |
# | `varlen` | `torch.nn.attention.varlen.varlen_attn`, the public wrapper of the same kernel | inference on Ampere+ GPUs, bf16/fp16 | public API, but it has no dropout argument, so it is used for inference only |
# | `nested` | nested tensors + `scaled_dot_product_attention` | Ampere+ GPUs when the two above are unavailable (older PyTorch) | public fallback; correct, but 2–5x slower than `flash` |
# | `padded` | re-pads each segment and runs SDPA with a boolean mask | CPU, pre-Ampere GPUs (T4, V100), fp32 | flash kernels exist only for Ampere+ in bf16/fp16; this path runs anywhere and is the reference the tests compare against |
# | `auto` | default: picks one of the above | always, unless set explicitly | users don't need to choose; the parameter is mainly for tests and debugging |


AttentionBackend = Literal["auto", "flash", "varlen", "nested", "padded"]

_FUSED_DTYPES = (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize=1)
def _varlen_attn() -> tuple[Callable[..., torch.Tensor], bool] | None:
    """``torch.nn.attention.varlen.varlen_attn`` and whether it takes ``window_size``, or ``None``."""
    try:
        from torch.nn.attention.varlen import varlen_attn
    except ImportError:
        return None
    return varlen_attn, "window_size" in inspect.signature(varlen_attn).parameters


def _has_flash_op() -> bool:
    return hasattr(torch.ops.aten, "_flash_attention_forward")


def _resolve_backend(backend: AttentionBackend, query: torch.Tensor, dropout_p: float) -> str:
    if backend != "auto":
        return backend
    if not query.is_cuda or query.dtype not in _FUSED_DTYPES:
        return "padded"
    if torch.cuda.get_device_capability(query.device)[0] < 8:
        # Before Ampere PyTorch has no varlen flash kernel, and the memory-efficient kernel used
        # for nested tensors does not give correct gradients with attention dropout.
        return "padded"
    if dropout_p == 0.0 and _varlen_attn() is not None:
        return "varlen"
    if query.size(-1) <= 256 and _has_flash_op():
        # Training (attention dropout): the same varlen flash kernel that varlen_attn wraps, with dropout.
        return "flash"
    return "nested"


def _varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> torch.Tensor:
    found = _varlen_attn()
    if found is None:
        msg = "The 'varlen' attention backend needs torch.nn.attention.varlen (PyTorch 2.10 or newer)."
        raise ImportError(msg)
    varlen_attn, has_window = found
    causal: dict[str, Any] = {"window_size": (-1, 0)} if has_window else {"is_causal": True}
    return varlen_attn(query, key, value, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, scale=scale, **causal)


def _flash(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float,
    scale: float,
) -> torch.Tensor:
    # torch.nn.attention.varlen.varlen_attn has no dropout argument; the kernel under it does, and it is
    # differentiable (its backward is registered in PyTorch's derivatives.yaml).
    cu_seqlens = cu_seqlens.to(torch.int32)
    query, key, value = (tensor.contiguous() for tensor in (query, key, value))
    return torch.ops.aten._flash_attention_forward(
        query, key, value, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p, True, False, scale=scale
    )[0]


def _nested(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float,
    scale: float,
) -> torch.Tensor:
    offsets = cu_seqlens.long()

    def nest(tensor: torch.Tensor) -> torch.Tensor:  # [T, H, D] -> [S, H, j, D]
        return torch.nested.nested_tensor_from_jagged(tensor, offsets, max_seqlen=max_seqlen).transpose(1, 2)

    output = torch.nn.functional.scaled_dot_product_attention(
        nest(query), nest(key), nest(value), dropout_p=dropout_p, is_causal=True, scale=scale
    )
    return output.transpose(1, 2).values()


def _padded(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    dropout_p: float,
) -> torch.Tensor:
    total = query.size(0)
    lengths = cu_seqlens.diff()
    num_segments = lengths.numel()
    max_length = int(lengths.max())
    segment = torch.repeat_interleave(torch.arange(num_segments, device=query.device), lengths, output_size=total)
    position = torch.arange(total, device=query.device) - cu_seqlens[:-1].long()[segment]

    def pad(tensor: torch.Tensor) -> torch.Tensor:  # [T, H, D] -> [S, H, L, D]
        padded = tensor.new_zeros(num_segments, max_length, *tensor.shape[1:])
        padded[segment, position] = tensor
        return padded.transpose(1, 2)

    index = torch.arange(max_length, device=query.device)
    allowed = (index[None, :] <= index[:, None])[None, None] & (index < lengths[:, None])[:, None, None, :]
    output = torch.nn.functional.scaled_dot_product_attention(
        pad(query), pad(key), pad(value), attn_mask=allowed, dropout_p=dropout_p
    )
    return output.transpose(1, 2)[segment, position]


def jagged_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    backend: AttentionBackend = "auto",
) -> torch.Tensor:
    """
    Causal multi-head attention inside each segment of a packed (jagged) batch.

    :param query: Packed queries of shape ``(total_tokens, num_heads, head_dim)``.
    :param key: Packed keys, same shape as ``query``.
    :param value: Packed values, same shape as ``query``.
    :param cu_seqlens: Segment boundaries of shape ``(num_segments + 1,)``: segment ``i`` is
        ``[cu_seqlens[i], cu_seqlens[i + 1])``. Every segment must be non-empty.
    :param max_seqlen: Upper bound on the segment length.
    :param dropout_p: Attention dropout probability. Default: ``0.0``.
    :param backend: ``"varlen"`` (``torch.nn.attention.varlen``, no dropout), ``"flash"`` (the varlen
        flash kernel under ``varlen_attn``, called directly because it also takes attention dropout),
        ``"nested"`` (nested tensors + ``scaled_dot_product_attention``), ``"padded"`` (reference, any device)
        or ``"auto"``: on Ampere or newer GPUs in ``float16`` / ``bfloat16``, ``"varlen"`` without dropout
        and ``"flash"`` with it (``"nested"`` if a kernel is unavailable); ``"padded"`` otherwise.
        Default: ``"auto"``.
    :returns: Packed attention output, same shape as ``query``.
    """
    resolved = _resolve_backend(backend, query, dropout_p)
    if resolved == "padded":
        return _padded(query, key, value, cu_seqlens, dropout_p)
    head_dim = query.size(-1)
    scale = head_dim**-0.5
    if head_dim % 8 != 0:
        # Fused kernels need head_dim % 8 == 0. Zero columns leave q.k unchanged; extra output columns are dropped.
        pad = 8 - head_dim % 8
        query, key, value = (torch.nn.functional.pad(tensor, (0, pad)) for tensor in (query, key, value))
    if resolved == "varlen":
        if dropout_p > 0.0:
            msg = "The 'varlen' attention backend does not support attention dropout."
            raise ValueError(msg)
        output = _varlen(query, key, value, cu_seqlens.to(torch.int32), max_seqlen, scale)
    elif resolved == "flash":
        output = _flash(query, key, value, cu_seqlens, max_seqlen, dropout_p, scale)
    elif resolved == "nested":
        output = _nested(query, key, value, cu_seqlens, max_seqlen, dropout_p, scale)
    else:
        msg = f"Unknown attention backend: {backend!r}"
        raise ValueError(msg)
    return output[..., :head_dim]


class JaggedSasRecTransformerLayer(SasRecTransformerLayer):
    """
    SasRec layer that computes only the real (non-padding) positions of the batch.

    It has the same parameters, ``state_dict`` and forward signature as
    :class:`~replay.nn.sequential.SasRecTransformerLayer` and gives the same hidden states,
    but instead of attending over the padded ``(batch_size, sequence_length)`` grid it packs
    the real tokens of all sequences back to back and runs causal variable-length attention
    on them. Padding is never embedded into the attention, layer norms or feed-forward network,
    so compute and activation memory scale with the number of real interactions rather than
    ``batch_size * sequence_length``. The output is scattered back to
    ``(batch_size, sequence_length, embedding_dim)``; positions that are not computed are zeros.

    The layer does not read ``attention_mask``: it applies the causal and padding masks itself.
    
    For memory optimization use it with :class:`~replay.nn.mask.NoAttentionMask` to skip building the dense
    ``(batch_size * num_heads, sequence_length, sequence_length)`` mask.

    In training, the padding position right before each sequence is computed as well
    (as a separate one-token segment whose attention output is zero, as in
    ``SasRecTransformerLayer``), because :class:`~replay.nn.transform.NextTokenTransform`
    supervises it with the first item. Inference reads only real positions.

    Example:

    .. code-block:: python
        when training the model from scratch: 
        body = SasRecBody(
            embedder=...,
            embedding_aggregator=...,
            attn_mask_builder=NoAttentionMask(),
            encoder=JaggedSasRecTransformerLayer(embedding_dim=64, num_heads=2, num_blocks=2, dropout=0.2),
            output_normalization=torch.nn.LayerNorm(64),
        )

        # or switch an existing model, keeping its weights :
        model.body.encoder = JaggedSasRecTransformerLayer.from_layer(model.body.encoder)
        model.body.attn_mask_builder = NoAttentionMask()
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_blocks: int,
        dropout: float,
        activation: Literal["relu", "gelu"] = "gelu",
        hidden_dim: int | None = None,
        attention_backend: AttentionBackend = "auto",
        sequence_shift: int = 1,
    ) -> None:
        """
        :param embedding_dim: Total dimension of the model. Must be divisible by num_heads.
        :param num_heads: Number of parallel attention heads.
        :param num_blocks: Number of Transformer blocks.
        :param dropout: probability of an element to be zeroed.
        :param activation: the name of the activation function.
            Default: ``"gelu"``.
        :param hidden_dim: hidden layer dimension of feed-forward network. If ``None``, uses ``embedding_dim``.
            Defaults to ``None``.
        :param attention_backend: attention kernel, see :func:`jagged_causal_attention`.
            Default: ``"auto"``.
        :param sequence_shift: ``1`` also computes the padding position right before each sequence
            during training (the target of the first item under ``NextTokenTransform(shift=1)``);
            ``0`` computes real positions only. Default: ``1``.
        """
        super().__init__(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_blocks=num_blocks,
            dropout=dropout,
            activation=activation,
            hidden_dim=hidden_dim,
        )
        if sequence_shift not in (0, 1):
            msg = "sequence_shift must be 0 or 1"
            raise ValueError(msg)
        self.attention_backend = attention_backend
        self.sequence_shift = sequence_shift

    @classmethod
    def from_layer(
        cls,
        layer: SasRecTransformerLayer,
        attention_backend: AttentionBackend = "auto",
        sequence_shift: int = 1,
    ) -> "JaggedSasRecTransformerLayer":
        """
        Build a layer with the configuration and weights of an existing ``SasRecTransformerLayer``.

        :param layer: the layer to copy.
        :param attention_backend: attention kernel, see :func:`jagged_causal_attention`.
        :param sequence_shift: see ``__init__``.
        :returns: the new layer on the same device.
        """
        attention = layer.attention_layers[0]
        ffn = layer.forward_layers[0]
        jagged = cls(
            embedding_dim=attention.embed_dim,
            num_heads=attention.num_heads,
            num_blocks=layer.num_blocks,
            dropout=attention.dropout,
            activation="relu" if isinstance(ffn.activation, torch.nn.ReLU) else "gelu",
            hidden_dim=ffn.conv1.out_channels,
            attention_backend=attention_backend,
            sequence_shift=sequence_shift,
        )
        jagged.load_state_dict(layer.state_dict())
        return jagged.to(next(layer.parameters()).device)

    def _pack(self, padding_mask: torch.BoolTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flat positions to compute, segment boundaries and which positions are padding."""
        batch_size, sequence_length = padding_mask.shape
        lengths = padding_mask.sum(1)
        keep = padding_mask
        num_extra = torch.zeros_like(lengths)
        if self.sequence_shift and self.training:
            # Left padding: the first real position (sequence_length for an all-padding row).
            first = torch.where(lengths > 0, padding_mask.int().argmax(1), torch.full_like(lengths, sequence_length))
            has_extra = first > 0
            extra = torch.zeros_like(padding_mask)
            extra[torch.arange(batch_size, device=padding_mask.device), (first - 1).clamp_min(0)] = has_extra
            keep = padding_mask | extra
            num_extra = has_extra.long()
        flat = keep.flatten().nonzero().squeeze(1)
        is_padding = ~padding_mask.flatten()[flat]
        # Each row = [padding position (0 or 1 token)] [real tokens]: two segments, so real tokens
        # never attend to the padding position. Empty segments are dropped.
        segments = torch.stack([num_extra, lengths.long()], 1).flatten()
        segments = segments[segments > 0]
        cu_seqlens = torch.cat([segments.new_zeros(1), segments.cumsum(0)])
        return flat, cu_seqlens, is_padding

    def forward(
        self,
        feature_tensors: TensorMap,  # noqa: ARG002
        input_embeddings: torch.Tensor,
        padding_mask: torch.BoolTensor,
        attention_mask: torch.Tensor | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        """
        :param input_embeddings: Input tensor of shape ``(batch_size, sequence_length, embedding_dim)``.
        :param padding_mask: A mask of shape ``(batch_size, sequence_length)``,
            ``True`` for real positions and ``False`` for padding.
        :param attention_mask: Not used: the causal and padding masks are applied inside the layer.
        :returns: Output tensor of shape ``(batch_size, sequence_length, embedding_dim)``,
            zeros at positions that are not computed.
        """
        batch_size, sequence_length, embedding_dim = input_embeddings.shape
        flat, cu_seqlens, is_padding = self._pack(padding_mask)
        seqs = input_embeddings.reshape(batch_size * sequence_length, embedding_dim)[flat]
        zero_attention = is_padding[:, None, None]
        for i in range(self.num_blocks):
            attention = self.attention_layers[i]
            num_heads = attention.num_heads
            head_dim = embedding_dim // num_heads
            query = self.attention_layernorms[i](seqs)
            weight, bias = attention.in_proj_weight, attention.in_proj_bias
            q = torch.nn.functional.linear(query, weight[:embedding_dim], bias[:embedding_dim])
            kv = torch.nn.functional.linear(seqs, weight[embedding_dim:], bias[embedding_dim:])
            k, v = kv.view(-1, 2, num_heads, head_dim).unbind(1)
            q = q.view(-1, num_heads, head_dim)
            attn = jagged_causal_attention(
                q,
                k,
                v,
                cu_seqlens,
                sequence_length,
                attention.dropout if self.training else 0.0,
                self.attention_backend,
            )
            # The padding position attends to nothing in SasRecTransformerLayer: its attention output is zero.
            attn = attn.masked_fill(zero_attention, 0.0)
            seqs = query + attention.out_proj(attn.reshape(-1, embedding_dim))
            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs.unsqueeze(0)).squeeze(0)
        output = seqs.new_zeros(batch_size * sequence_length, embedding_dim)
        output[flat] = seqs
        return output.view(batch_size, sequence_length, embedding_dim)
