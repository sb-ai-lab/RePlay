"""Shared vocabulary of the per-model compilation branches."""

from dataclasses import dataclass
from typing import Protocol

import torch

from replay.data.nn import TensorSchema
from replay.nn.compiled._manifest import FeatureRecord


@dataclass
class GraphInput:
    """One positional input of the exported graph."""

    name: str
    kind: str
    dtype: torch.dtype
    axes: list[str]


def feature_axes(record: FeatureRecord) -> list[str]:
    """Axis names of one feature input; ``tensor_dim``/list width beyond 1 adds a static axis."""
    if record.is_list:
        return ["batch", "seq_len", "list_len"]
    if record.is_categorical or record.tensor_dim in (None, 1):
        return ["batch", "seq_len"]
    return ["batch", "seq_len", "tensor_dim"]


def graph_inputs_for(records: list[FeatureRecord], *, with_candidates: bool = False) -> list[GraphInput]:
    """Positional inputs of a sequential graph: features in schema order, ``padding_mask``, ``candidates``."""
    graph_inputs = [
        GraphInput(
            name=record.name,
            kind="feature",
            dtype=torch.int64 if record.is_categorical else torch.float32,
            axes=feature_axes(record),
        )
        for record in records
    ]
    graph_inputs.append(
        GraphInput(name="padding_mask", kind="padding_mask", dtype=torch.bool, axes=["batch", "seq_len"]),
    )
    if with_candidates:
        graph_inputs.append(
            GraphInput(name="candidates", kind="candidates", dtype=torch.int64, axes=["candidates"]),
        )
    return graph_inputs


class ForwardInferenceGraph(torch.nn.Module):
    """Flat-input wrapper around a model's ``forward_inference``: positional tensors in, logits out.

    The positional inputs are the ``feature`` tensors in schema order, then
    ``padding_mask``, then ``candidates`` when the graph takes it.
    """

    def __init__(self, model, feature_names: list[str], candidates_as_input: bool):
        super().__init__()
        self._model = model
        self._feature_names = feature_names
        self._candidates_as_input = candidates_as_input

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        num_features = len(self._feature_names)
        feature_tensors = dict(zip(self._feature_names, inputs[:num_features], strict=True))
        padding_mask = inputs[num_features]
        candidates = inputs[-1] if self._candidates_as_input else None
        return self._model.forward_inference(
            feature_tensors=feature_tensors,
            padding_mask=padding_mask,
            candidates_to_score=candidates,
        )["logits"]


class InferenceAdapter(Protocol):
    """Everything the generic pipeline needs from one model family.

    A branch is the single place where a model family's compilation
    specifics live: the flat-input wrapper around ``forward_inference``,
    the candidates policies it supports, and how its checkpoints rebuild.
    """

    model_type: str
    output_name: str
    model_cls: type
    uses_item_features_reader: bool
    compiles_item_tower: bool

    def build(
        self,
        model: torch.nn.Module,
        schema: TensorSchema,
        candidates_policy: str,
    ) -> tuple[torch.nn.Module, list[GraphInput], list[FeatureRecord]]: ...
