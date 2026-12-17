"""Generic compilation core: :func:`compile`, :class:`CompiledModel` and :func:`load`.

The serving path (:func:`load`, :meth:`CompiledModel.predict`) is importable
and usable without torch; only :func:`compile` needs the training stack.
Model-specific behavior is delegated to the per-model branches in ``_models``.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from replay.utils import OPENVINO_AVAILABLE

from ._items import (
    ITEM_EMBEDDINGS_FILENAME,
    ITEM_EMBEDDINGS_LAYOUT_FILENAME,
    ITEM_MATRIX_MODEL_TYPE,
    ItemEmbeddings,
)
from ._manifest import (
    CANDIDATES_EXPLICIT,
    CANDIDATES_FULL_VOCAB,
    MANIFEST_FILENAME,
    ExportManifest,
)

if TYPE_CHECKING:
    import torch

MODE_DYNAMIC_BATCH = "dynamic_batch_size"
MODE_BATCH = "batch"
_MODES = (MODE_DYNAMIC_BATCH, MODE_BATCH)
_CANDIDATES_POLICIES = (CANDIDATES_FULL_VOCAB, CANDIDATES_EXPLICIT)

DEFAULT_OPSET_VERSION = 20
ONNX_FILENAME = "model.onnx"
AXIS_BATCH = "batch"
AXIS_SEQUENCE = "seq_len"
_DYNAMIC_AXES = frozenset({AXIS_BATCH, AXIS_SEQUENCE, "candidates"})


def _check_conditional_stack() -> None:
    if not OPENVINO_AVAILABLE:
        msg = (
            "replay.nn.compiled compile requires torch, onnx and openvino; "
            "install the missing packages manually (see the README install notes)"
        )
        raise ImportError(msg)


def _check_load_stack() -> None:
    if find_spec("openvino") is None:
        msg = "loading compiled artifacts requires openvino; install it manually (see the README install notes)"
        raise ImportError(msg)


def _stack_versions() -> dict[str, str]:
    import onnx
    import openvino
    import torch

    return {
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "openvino": openvino.__version__,
    }


def _build_sample(schema, graph_inputs, batch_size, max_seq_len, num_candidates, list_feature_length):
    import torch

    sample = {}
    for graph_input in graph_inputs:
        if graph_input.kind == "feature":
            info = schema[graph_input.name]
            if info.is_list and info.is_cat:
                tensor = torch.randint(0, info.cardinality + 1, (batch_size, max_seq_len, list_feature_length))
            elif info.is_list:
                tensor = torch.randn(batch_size, max_seq_len, info.tensor_dim)
            elif info.is_cat:
                tensor = torch.randint(0, info.cardinality, (batch_size, max_seq_len))
            elif info.tensor_dim == 1:
                tensor = torch.randn(batch_size, max_seq_len)
            else:
                tensor = torch.randn(batch_size, max_seq_len, info.tensor_dim)
        elif graph_input.kind == "padding_mask":
            tensor = torch.ones(batch_size, max_seq_len, dtype=torch.bool)
        else:
            tensor = torch.arange(num_candidates)
        sample[graph_input.name] = tensor.to(graph_input.dtype)
    return sample


def _dynamic_axes(graph_inputs, mode, output_name):
    axes = {}
    for graph_input in graph_inputs:
        dims = {
            index: axis
            for index, axis in enumerate(graph_input.axes)
            if axis in _DYNAMIC_AXES and not (axis == AXIS_BATCH and mode == MODE_BATCH)
        }
        if dims:
            axes[graph_input.name] = dims
    if mode == MODE_DYNAMIC_BATCH:
        axes[output_name] = {0: AXIS_BATCH}
    return axes


def _input_shapes(graph_inputs, sample, mode):
    shapes = {}
    for graph_input in graph_inputs:
        tensor = sample[graph_input.name]
        shapes[graph_input.name] = [
            axis if axis in _DYNAMIC_AXES and not (axis == AXIS_BATCH and mode == MODE_BATCH) else tensor.shape[index]
            for index, axis in enumerate(graph_input.axes)
        ]
    return shapes


def _compile_openvino(onnx_bytes, manifest, num_threads):
    import openvino as ov

    core = ov.Core()
    if num_threads is not None:
        core.set_property("CPU", {"INFERENCE_NUM_THREADS": num_threads})
    # convert_model accepts neither ModelProto nor in-memory bytes: hop through a file
    with tempfile.NamedTemporaryFile(suffix=".onnx") as handle:
        handle.write(onnx_bytes)
        handle.flush()
        input_scheme = [
            (
                name,
                [-1 if isinstance(dim, str) else dim for dim in manifest.input_shapes[name]],
            )
            for name in manifest.input_names
        ]
        ov_model = ov.convert_model(handle.name, input=input_scheme)
    return core.compile_model(ov_model, "CPU")


def _to_numpy(value):
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().numpy()
    return np.asarray(value)


class CompiledModel:
    """CPU-optimized inference over an exported ``replay.nn`` graph.

    Instances are produced by :func:`compile` and :func:`load`;
    the graph contract (input names, shapes, candidates policy) lives in
    the :attr:`manifest`.
    """

    def __init__(self, compiled_model, manifest: ExportManifest, onnx_bytes: bytes):
        self._model = compiled_model
        self._manifest = manifest
        self._onnx_bytes = onnx_bytes

    @property
    def manifest(self) -> ExportManifest:
        """Export manifest describing the compiled graph."""
        return self._manifest

    @property
    def input_names(self) -> list[str]:
        """Names of the graph inputs, in schema order."""
        return list(self._manifest.input_names)

    def predict(self, inputs: dict[str, np.ndarray | torch.Tensor]) -> np.ndarray:
        """Run the compiled graph.

        :param inputs: arrays keyed by graph input name (see :attr:`input_names`);
            ``padding_mask`` and, under the explicit candidates policy,
            ``candidates`` are inputs like any other.
        :return: the graph output as a NumPy array: logits, or query embeddings
            for the ``twotower_query`` graph.
        """
        arrays = {name: _to_numpy(value) for name, value in inputs.items()}
        missing = [name for name in self._manifest.input_names if name not in arrays]
        unknown = [name for name in arrays if name not in self._manifest.input_names]
        if missing or unknown:
            msg = f"Predict inputs do not match the compiled graph: missing={missing}, unexpected={unknown}"
            raise ValueError(msg)
        result = self._model(arrays)
        return np.asarray(result[self._model.output(0)])

    def save(self, path: str | Path, item_embeddings: ItemEmbeddings | None = None) -> None:
        """Persist the ONNX graph and its manifest into directory ``path``.

        With ``item_embeddings`` (TwoTower artifacts) the item-embedding matrix
        and its layout manifest are stored alongside and referenced from
        the export manifest.
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ONNX_FILENAME).write_bytes(self._onnx_bytes)
        manifest = self._manifest
        if item_embeddings is not None:
            if manifest.model_type != ITEM_MATRIX_MODEL_TYPE:
                msg = f"item_embeddings pair only with {ITEM_MATRIX_MODEL_TYPE} artifacts, not {manifest.model_type!r}"
                raise ValueError(msg)
            item_embeddings.save(directory)
            manifest = replace(
                manifest,
                item_matrix={
                    "filename": ITEM_EMBEDDINGS_FILENAME,
                    "layout_manifest": ITEM_EMBEDDINGS_LAYOUT_FILENAME,
                    "num_items": item_embeddings.num_items,
                    "embedding_dim": item_embeddings.embedding_dim,
                    "dtype": str(item_embeddings.matrix.dtype),
                },
            )
        (directory / MANIFEST_FILENAME).write_text(json.dumps(manifest.to_dict(), indent=2))

    def __repr__(self) -> str:
        return f"CompiledModel(model_type={self._manifest.model_type!r}, exporter={self._manifest.exporter!r})"


def compile(
    model: torch.nn.Module | str | Path,
    schema=None,
    *,
    mode: str = MODE_DYNAMIC_BATCH,
    candidates_policy: str = CANDIDATES_FULL_VOCAB,
    num_candidates: int | None = None,
    batch_size: int = 2,
    max_seq_len: int = 32,
    list_feature_length: int = 8,
    opset_version: int = DEFAULT_OPSET_VERSION,
    num_threads: int | None = None,
    config_path: str | Path | None = None,
    item_features_reader=None,
    compile_item_tower: bool = False,
) -> CompiledModel:
    """Export a ``replay.nn`` model's ``forward_inference`` to ONNX and compile it with OpenVINO.

    ``EmbeddingBag`` modules are swapped in-place for exportable equivalents
    with tied weights (identical outputs, training before compile unaffected).

    :param model: a torch module from ``replay.nn`` (``SasRec``, ``TwoTower``),
        or a path to a checkpoint artifact with a config sidecar
        (see :func:`replay.nn.compiled.capture_config`) — the module and its
        schema are then rebuilt automatically.
    :param schema: the model's ``TensorSchema``; graph inputs follow its feature order.
        Required with a module, forbidden with a checkpoint path (the sidecar owns it).
    :param mode: ``dynamic_batch_size`` (batch and sequence length stay dynamic)
        or ``batch`` (batch is fixed at ``batch_size``, sequence length stays dynamic).
    :param candidates_policy: ``full_vocab`` or ``explicit`` (candidates become a graph input).
        Under ``full_vocab`` the graph scores the whole vocabulary (SasRec logits
        over all items; TwoTower query embeddings for the full-catalog matrix,
        or logits over the whole catalog when the item tower is compiled in).
        Under ``explicit`` an int64 ``candidates`` tensor is an extra graph input
        and the graph scores exactly those ids, in the order they are given;
        the candidates axis is dynamic, so candidate sets may differ in size.
        SasRec supports it always, TwoTower only together with
        ``compile_item_tower=True``: the query-tower graph emits embeddings,
        and candidate selection is a row gather over the item matrix in the
        serving layer, so it needs no graph input.
    :param num_candidates: candidate count to trace with; required for
        (and only valid with) the ``explicit`` policy.
    :param batch_size: batch size used for tracing; the fixed size under the ``batch`` mode.
    :param max_seq_len: sequence length used for tracing.
    :param list_feature_length: bag width used for tracing ``CATEGORICAL_LIST`` features.
    :param opset_version: ONNX opset version.
    :param num_threads: CPU threads for OpenVINO compilation; ``None`` lets OpenVino decide.
    :param config_path: explicit config sidecar for the checkpoint path form of ``model``;
        ``None`` reads the sibling ``<ckpt>.config.json``.
    :param item_features_reader: catalog reader for ``TwoTower`` checkpoint paths
        (rebuilds the item tower); the module form takes the reader inside the model.
    :param compile_item_tower: ``TwoTower`` only, ``False`` by default. The default
        exports the query tower alone and the item catalog is exported separately
        as an embedding matrix (:func:`replay.nn.compiled.export_item_embeddings`).
        ``True`` compiles the item tower into the same graph: the catalog's item
        embeddings become constants of the graph and the head's dot product runs
        inside it, so the graph outputs logits directly. The catalog and the
        item-tower weights are fixed at compile time — a change to either needs
        a new compile.
    :return: a :class:`CompiledModel` ready for :meth:`CompiledModel.predict`.
    """
    from ._checkpoint import restore_from_checkpoint
    from ._exporters import DYNAMO, export_onnx
    from ._models import resolve_branch
    from ._swap import swap_embedding_bags

    _check_conditional_stack()
    if mode not in _MODES:
        msg = f"Unknown mode: {mode!r}; expected one of {', '.join(_MODES)}"
        raise ValueError(msg)
    if candidates_policy not in _CANDIDATES_POLICIES:
        msg = f"Unknown candidates policy: {candidates_policy!r}; expected one of {', '.join(_CANDIDATES_POLICIES)}"
        raise ValueError(msg)

    explicit = candidates_policy == CANDIDATES_EXPLICIT
    if explicit and num_candidates is None:
        msg = "num_candidates is required when candidates_policy is 'explicit'"
        raise ValueError(msg)
    if not explicit and num_candidates is not None:
        msg = "num_candidates is only accepted when candidates_policy is 'explicit'"
        raise ValueError(msg)

    if isinstance(model, (str, Path)):
        if schema is not None:
            msg = "schema comes from the checkpoint config sidecar; do not pass schema with a checkpoint path"
            raise ValueError(msg)
        model, schema = restore_from_checkpoint(model, config_path, item_features_reader)
    else:
        if item_features_reader is not None:
            msg = "item_features_reader is only accepted with a checkpoint path"
            raise ValueError(msg)
        if schema is None:
            msg = "schema is required when model is a torch module"
            raise ValueError(msg)

    adapter = resolve_branch(model, compile_item_tower=compile_item_tower)
    wrapper, graph_inputs, features = adapter.build(model, schema, candidates_policy)
    wrapper.eval()
    swap_embedding_bags(wrapper)

    sample = _build_sample(
        schema,
        graph_inputs,
        batch_size,
        max_seq_len,
        num_candidates,
        list_feature_length,
    )
    input_names = [graph_input.name for graph_input in graph_inputs]
    args = tuple(sample[name] for name in input_names)

    onnx_bytes = export_onnx(
        wrapper,
        args,
        input_names,
        [adapter.output_name],
        _dynamic_axes(graph_inputs, mode, adapter.output_name),
        opset_version,
    )

    manifest = ExportManifest(
        model_type=adapter.model_type,
        exporter=DYNAMO,
        opset_version=opset_version,
        input_kinds=[graph_input.kind for graph_input in graph_inputs],
        input_names=input_names,
        output_names=[adapter.output_name],
        candidates_policy=candidates_policy,
        features=features,
        input_shapes=_input_shapes(graph_inputs, sample, mode),
        versions=_stack_versions(),
        max_seq_len=max_seq_len,
    )
    compiled_model = _compile_openvino(onnx_bytes, manifest, num_threads)
    return CompiledModel(compiled_model=compiled_model, manifest=manifest, onnx_bytes=onnx_bytes)


def load(path: str | Path, *, num_threads: int | None = None) -> CompiledModel:
    """Load a saved artifact directory and compile it with OpenVino.

    Requires only numpy and openvino — torch is never imported, so serving
    containers can ship without the training stack.

    :param path: directory holding ``model.onnx`` and ``manifest.json``
        (as written by :meth:`CompiledModel.save`).
    :param num_threads: CPU threads for OpenVINO compilation; ``None`` lets OpenVino decide.
    :return: a :class:`CompiledModel` ready for :meth:`CompiledModel.predict`.
    """
    _check_load_stack()
    directory = Path(path)
    manifest = ExportManifest.from_dict(json.loads((directory / MANIFEST_FILENAME).read_text()))
    onnx_bytes = (directory / ONNX_FILENAME).read_bytes()
    compiled_model = _compile_openvino(onnx_bytes, manifest, num_threads)
    return CompiledModel(compiled_model=compiled_model, manifest=manifest, onnx_bytes=onnx_bytes)
