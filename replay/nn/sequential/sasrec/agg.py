import contextlib

import torch

from replay.data.nn.schema import TensorMap
from replay.nn.agg import AggregatorProto


class PositionAwareAggregator(torch.nn.Module, AggregatorProto):
    """
    The layer for aggregating embeddings and adding positional encoding.
    """

    def __init__(
        self,
        embedding_aggregator: AggregatorProto,
        max_sequence_length: int,
        dropout: float,
    ) -> None:
        """
        :param embedding_aggregator: An object of a class that performs the logic of aggregating multiple embeddings.\n
            For example, it can be a ``sum``, a ``mean``, or a ``concatenation``.
        :param max_sequence_length: Maximum length of a sequence.
        :param dropout: probability of an element to be zeroed.
        """
        super().__init__()
        self.embedding_aggregator = embedding_aggregator
        self.pe = torch.nn.Embedding(max_sequence_length, self.embedding_aggregator.embedding_dim)
        self.dropout = torch.nn.Dropout(p=dropout)

    @property
    def embedding_dim(self) -> int:
        return self.embedding_aggregator.embedding_dim

    def reset_parameters(self) -> None:
        self.embedding_aggregator.reset_parameters()
        for _, param in self.pe.named_parameters():
            with contextlib.suppress(ValueError):
                torch.nn.init.xavier_normal_(param.data)

    def forward(self, feature_tensors: TensorMap) -> torch.Tensor:
        """
        :param feature_tensors: a dictionary of tensors to pass to ``embedding_aggregator``.

        :returns: Aggregated embeddings with positional encoding.
        """
        seqs: torch.Tensor = self.embedding_aggregator(feature_tensors)
        assert seqs.dim() == 3
        batch_size, seq_len, embedding_dim = seqs.size()
        assert seq_len <= self.pe.num_embeddings, (
            f"Sequence length = {seq_len} is greater then positional embedding num = {self.pe.num_embeddings}"
        )

        seqs *= embedding_dim**0.5
        seqs += self.pe.weight[-seq_len:].unsqueeze(0).repeat(batch_size, 1, 1)
        seqs = self.dropout(seqs)
        return seqs
