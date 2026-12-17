"""Per-model compilation branches and the registry that dispatches to them.

Adding compiled support for a model family means one module here plus one
registry row: the generic pipeline (``_core``), the exporter seam
(``_exporters``), the manifest, the graph surgery (``_swap``), the encoding
helper (``_encoding``) and the config capture (``_checkpoint``) all stay
model-agnostic and talk to branches only through
:class:`_base.InferenceAdapter`.

This package requires torch; the torch-free serving path never imports it.
"""

from ._base import ForwardInferenceGraph, GraphInput, InferenceAdapter, feature_axes, graph_inputs_for
from ._sasrec import SasRecAdapter
from ._twotower import TwoTowerAdapter, TwoTowerQueryAdapter, export_item_embeddings

_BRANCHES = (SasRecAdapter(), TwoTowerQueryAdapter(), TwoTowerAdapter())
_BY_TYPE = {branch.model_type: branch for branch in _BRANCHES}


def resolve_branch(model_or_cls, *, compile_item_tower: bool = False) -> InferenceAdapter:
    """The compilation branch matching a model instance or class (isinstance dispatch).

    ``TwoTower`` has two branches, selected by ``compile_item_tower``; every
    other model family has one.
    """
    cls = model_or_cls if isinstance(model_or_cls, type) else model_or_cls.__class__
    branches = [branch for branch in _BRANCHES if issubclass(cls, branch.model_cls)]
    if not branches:
        msg = f"No compiled adapter for model type: {cls.__name__}"
        raise TypeError(msg)
    for branch in branches:
        if branch.compiles_item_tower is compile_item_tower:
            return branch
    msg = f"compile_item_tower is only supported for TwoTower, got: {cls.__name__}"
    raise ValueError(msg)


def branch_by_type(model_type: str) -> InferenceAdapter:
    """The compilation branch registered under a manifest ``model_type``."""
    try:
        return _BY_TYPE[model_type]
    except KeyError:
        msg = f"No rebuild support for model type: {model_type!r}"
        raise ValueError(msg) from None
