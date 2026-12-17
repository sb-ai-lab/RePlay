"""SasRec compilation branch: ``forward_inference`` logits graph."""

from replay.nn.compiled._manifest import (
    CANDIDATES_EXPLICIT,
    CANDIDATES_FULL_VOCAB,
    FeatureRecord,
)
from replay.nn.sequential.sasrec.model import SasRec

from ._base import ForwardInferenceGraph, graph_inputs_for


class SasRecAdapter:
    """Compiles ``SasRec`` into a sequential logits graph.

    Candidates policies (how the scored item set is chosen at inference):

    - ``full_vocab`` — the graph scores every item id: the output logits
      span the whole vocabulary, and the item table is baked into the graph
      as constant initializers. Best for full-catalog ranking.
    - ``explicit`` — an int64 ``candidates`` tensor becomes an extra graph
      input: the graph scores exactly the passed ids, in the order they are
      given. The candidates axis is dynamic, so one graph serves candidate
      sets of any size. Best when a retriever pre-selects a small candidate set.

    Both policies change only the graph boundary; the transformer body and
    the parity contract are identical.
    """

    model_type = "sasrec"
    output_name = "logits"
    model_cls = SasRec
    uses_item_features_reader = False
    compiles_item_tower = False

    def build(self, model, schema, candidates_policy):
        if candidates_policy not in (CANDIDATES_FULL_VOCAB, CANDIDATES_EXPLICIT):
            msg = f"Unknown candidates policy: {candidates_policy!r}"
            raise ValueError(msg)

        records = [FeatureRecord.from_tensor_info(info) for info in schema.values()]
        feature_names = [record.name for record in records]
        explicit = candidates_policy == CANDIDATES_EXPLICIT
        wrapper = ForwardInferenceGraph(model=model, feature_names=feature_names, candidates_as_input=explicit)
        return wrapper, graph_inputs_for(records, with_candidates=explicit), records
