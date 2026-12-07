from typing import Protocol

import torch

from replay.nn.utils import warning_is_not_none


class HeadProto(Protocol):
    def forward(
        self,
        hidden_states: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor: ...

    def reset_parameters(self) -> None: ...


class EmbeddingTyingHead(torch.nn.Module):
    """
    The model head for calculating the output logits as a dot product
    between the model hidden state and the item embeddings.
    The module supports both 2-d and 3-d tensors for the hidden state and the item embeddings.

    As a result of the work, the scores for each item will be obtained.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        hidden_states: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        :param hidden_states: a hidden state of shape
            ``(batch_size, embedding_dim)`` or ``(batch_size, sequence_length, embedding_dim)``.
        :param item_embeddings: item embeddings of shape
            ``(num_items, embedding_dim)`` or ``(batch_size, num_items, embedding_dim)``.
        :return: logits of shape ``(batch_size, num_items)``
            or ``(batch_size, sequence_length, num_items)``.
        """
        if item_embeddings.dim() == 2:
            # hidden states shape [B, *, E]
            # item embeddings shape [I, E]
            # [B, *, E] x [E, I] -> [B, *, I]
            return torch.nn.functional.linear(hidden_states, item_embeddings)
        elif item_embeddings.dim() == 3 and hidden_states.dim() == 2:
            # hidden states shape [B, E]
            # item embeddings shape [B, I, E]
            # [B, I, E] x [B, E, 1] -> [B, I, 1]
            return torch.bmm(item_embeddings, hidden_states.unsqueeze(-1)).squeeze(-1)
        # hidden states and item embeddings shape [B, *, E]
        # [N, 1, E] x [N, E, 1] -> [N, 1, 1], where N combines the leading dimensions.
        return torch.bmm(
            hidden_states.view(-1, 1, hidden_states.size(-1)),
            item_embeddings.view(-1, item_embeddings.size(-1), 1),
        ).view(hidden_states.size(0), *item_embeddings.shape[1:-1])

    def reset_parameters(self) -> None:
        pass


class ClassificationHead(torch.nn.Module):
    """
    Classification head of ``n_classes`` classes.

    The head applies a linear layer to hidden states and returns classification logits
    of shape ``(batch_size, n_classes)`` or ``(batch_size, sequence_length, n_classes)``.
    Item embeddings are not used, logits are always produced for all classes.
    """

    def __init__(self, hidden_size: int, n_classes: int) -> None:
        """
        :param hidden_size: Hidden size of transformer.
        :param n_classes: Number of classes.
        """
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, n_classes, bias=True)

    def reset_parameters(self):
        self.linear.reset_parameters()

    def forward(
        self,
        hidden_states: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        :param hidden_states: Hidden states of shape ``(batch_size, hidden_size)``
            or ``(batch_size, sequence_length, hidden_size)``.
        :param item_embeddings: Item embeddings. This argument is not used by the classification head.
            Consequently, ``candidates_to_score`` has no effect when this head is used in a sequential model.
        :return: Classification logits of shape ``(batch_size, n_classes)``
            or ``(batch_size, sequence_length, n_classes)``.
        """
        all(
            map(
                warning_is_not_none(
                    "Variable `{}` is not None. This will have no effect when using ClassificationHead."
                ),
                [(item_embeddings, "item_embeddings")],
            )
        )
        return self.linear(hidden_states)
