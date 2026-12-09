from collections.abc import Callable
from typing import Any

import torch


class TensorOpTransform(torch.nn.Module):
    """Apply a tensor operation to tensors from a batch.

    The transform accepts any number of input tensor names, so it can be used
    with unary functions, such as :func:`torch.logical_not`, and binary
    functions, such as :func:`torch.logical_and`.
    The input batch is not modified. If ``out`` is omitted, the first input
    tensor is replaced in the returned batch.

    Example:

    .. code-block:: python

        >>> input_batch = {
        ...     "left": torch.tensor([True, True, False]),
        ...     "right": torch.tensor([True, False, False]),
        ... }
        >>> transform = TensorOpTransform(torch.logical_and, "left", "right", out="both")
        >>> transform(input_batch)
        {'left': tensor([ True,  True, False]), 'right': tensor([ True, False, False]),
         'both': tensor([ True, False, False])}

    """

    def __init__(
        self,
        function: Callable[..., torch.Tensor],
        *inputs: str,
        out: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        :param function: Function applied to the selected tensors.
        :param inputs: Names of input tensors in the order in which they are
            passed to ``function``. At least one input is required.
        :param out: Name under which to store the result. If ``None``, the
            result replaces the first input in the returned batch.
        :param kwargs: Additional keyword arguments passed to ``function``.
        """
        super().__init__()

        if not callable(function):
            msg = "The function parameter must be callable."
            raise TypeError(msg)
        if not inputs:
            msg = "At least one input tensor must be specified."
            raise ValueError(msg)

        self.function = function
        self.inputs = inputs
        self.out = inputs[0] if out is None else out
        self.kwargs = kwargs

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        output_batch = dict(batch.items())

        function_args = [output_batch[input_name] for input_name in self.inputs]

        output_batch[self.out] = self.function(*function_args, **self.kwargs)
        return output_batch
