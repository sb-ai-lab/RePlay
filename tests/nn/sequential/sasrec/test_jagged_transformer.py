import copy

import pytest
import torch

from replay.nn.mask import DefaultAttentionMask, NoAttentionMask
from replay.nn.sequential import JaggedSasRecTransformerLayer, SasRecTransformerLayer
from replay.nn.sequential.sasrec import jagged_causal_attention

EMBEDDING_DIM, NUM_HEADS, SEQUENCE_LENGTH = 12, 2, 6
LENGTHS = [6, 3, 1, 0, 4]  # a full row, short rows and an all-padding row


def make_layers(dropout=0.0):
    torch.manual_seed(0)
    reference = SasRecTransformerLayer(EMBEDDING_DIM, NUM_HEADS, num_blocks=2, dropout=dropout, activation="relu")
    reference.reset_parameters()
    return reference, JaggedSasRecTransformerLayer.from_layer(reference)


def make_batch(requires_grad=False):
    torch.manual_seed(1)
    positions = torch.arange(SEQUENCE_LENGTH).unsqueeze(0)
    padding_mask = positions >= SEQUENCE_LENGTH - torch.tensor(LENGTHS).unsqueeze(1)
    embeddings = torch.randn(len(LENGTHS), SEQUENCE_LENGTH, EMBEDDING_DIM, requires_grad=requires_grad)
    features = {"item_id": torch.where(padding_mask, 1, 0)}
    attention_mask = DefaultAttentionMask("item_id", NUM_HEADS)(features, padding_mask)
    return features, embeddings, padding_mask, attention_mask


def computed_positions(padding_mask, training):
    """Real positions, plus in training the padding position right before each sequence."""
    if not training:
        return padding_mask
    shifted = torch.cat([padding_mask[:, 1:], padding_mask[:, -1:]], dim=1)
    return padding_mask | shifted | (~padding_mask.any(1, keepdim=True) & (torch.arange(SEQUENCE_LENGTH) == 5))


def test_same_parameters_and_state_dict():
    reference, jagged = make_layers()
    reference_state, jagged_state = reference.state_dict(), jagged.state_dict()
    assert reference_state.keys() == jagged_state.keys()
    assert all(torch.equal(reference_state[name], jagged_state[name]) for name in reference_state)


@pytest.mark.parametrize("training", [True, False])
def test_hidden_states_match_sasrec_layer(training):
    reference, jagged = make_layers()
    reference.train(training)
    jagged.train(training)
    features, embeddings, padding_mask, attention_mask = make_batch()

    expected = reference(features, embeddings, padding_mask, attention_mask)
    actual = jagged(features, embeddings, padding_mask, None)

    computed = computed_positions(padding_mask, training)
    torch.testing.assert_close(actual[computed], expected[computed], rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(actual[~computed]) == 0


def test_gradients_match_sasrec_layer():
    reference, jagged = make_layers()
    features, embeddings, padding_mask, attention_mask = make_batch(requires_grad=True)
    jagged_embeddings = embeddings.detach().clone().requires_grad_(True)
    computed = computed_positions(padding_mask, training=True)

    reference(features, embeddings, padding_mask, attention_mask)[computed].square().sum().backward()
    jagged(features, jagged_embeddings, padding_mask, None)[computed].square().sum().backward()

    torch.testing.assert_close(jagged_embeddings.grad, embeddings.grad, rtol=1e-4, atol=1e-5)
    reference_grads = dict(reference.named_parameters())
    for name, param in jagged.named_parameters():
        torch.testing.assert_close(param.grad, reference_grads[name].grad, rtol=1e-4, atol=1e-5, msg=name)


def test_sequence_shift_zero_computes_real_positions_only():
    reference, _ = make_layers()
    jagged = JaggedSasRecTransformerLayer.from_layer(reference, sequence_shift=0)
    features, embeddings, padding_mask, attention_mask = make_batch()
    actual = jagged(features, embeddings, padding_mask, None)
    expected = reference(features, embeddings, padding_mask, attention_mask)
    torch.testing.assert_close(actual[padding_mask], expected[padding_mask], rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(actual[~padding_mask]) == 0


def test_invalid_sequence_shift():
    with pytest.raises(ValueError, match="sequence_shift"):
        JaggedSasRecTransformerLayer(EMBEDDING_DIM, NUM_HEADS, 1, 0.0, sequence_shift=2)


def test_pack_has_no_empty_segments():
    _, jagged = make_layers()
    padding_mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
    jagged.train()
    flat, cu_seqlens, is_padding = jagged._pack(padding_mask)
    assert cu_seqlens.diff().tolist() == [4, 1, 2, 1]
    assert flat.numel() == 8
    assert is_padding.sum().item() == 2
    jagged.eval()
    flat, cu_seqlens, is_padding = jagged._pack(padding_mask)
    assert cu_seqlens.diff().tolist() == [4, 2]
    assert not is_padding.any()


def test_padded_attention_is_causal_within_segments():
    torch.manual_seed(3)
    cu_seqlens = torch.tensor([0, 3, 4, 9])
    query, key, value = (torch.randn(9, 2, 8) for _ in range(3))
    output = jagged_causal_attention(query, key, value, cu_seqlens, max_seqlen=5, backend="padded")
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        length = end - start
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        expected = torch.nn.functional.scaled_dot_product_attention(
            query[start:end].transpose(0, 1),
            key[start:end].transpose(0, 1),
            value[start:end].transpose(0, 1),
            attn_mask=causal,
        ).transpose(0, 1)
        torch.testing.assert_close(output[start:end], expected)


def test_auto_backend_uses_padded_on_cpu():
    query = torch.randn(4, 1, 8)
    output = jagged_causal_attention(query, query, query, torch.tensor([0, 1, 4]), max_seqlen=3, backend="auto")
    expected = jagged_causal_attention(query, query, query, torch.tensor([0, 1, 4]), max_seqlen=3, backend="padded")
    torch.testing.assert_close(output, expected)


def test_no_attention_mask_returns_none():
    _, _, padding_mask, _ = make_batch()
    assert NoAttentionMask()({}, padding_mask) is None


@pytest.mark.parametrize("training", [True, False])
def test_sasrec_with_jagged_encoder_matches_default(sasrec_model_only_items, sequential_sample, training):
    reference = sasrec_model_only_items
    reference.body.encoder.reset_parameters()
    jagged = copy.deepcopy(reference)
    jagged.body.encoder = JaggedSasRecTransformerLayer.from_layer(reference.body.encoder)
    jagged.body.attn_mask_builder = NoAttentionMask()
    for model in (reference, jagged):
        model.train(training)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        for layer in model.body.encoder.attention_layers:
            layer.dropout = 0.0

    features, padding_mask = sequential_sample["feature_tensors"], sequential_sample["padding_mask"]
    expected = reference.body(features, padding_mask)
    actual = jagged.body(features, padding_mask)
    torch.testing.assert_close(actual[padding_mask], expected[padding_mask], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["flash", "varlen", "nested"])
def test_fused_backends_match_padded_on_gpu(backend):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("fused backends need Ampere or newer")
    torch.manual_seed(5)
    cu_seqlens = torch.tensor([0, 3, 4, 9, 10], device="cuda")
    query, key, value = (torch.randn(10, 2, 12, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    try:
        output = jagged_causal_attention(query, key, value, cu_seqlens, max_seqlen=5, backend=backend)
    except (ImportError, TypeError, RuntimeError) as error:
        pytest.skip(f"{backend} is not available in this PyTorch build: {error}")
    expected = jagged_causal_attention(query, key, value, cu_seqlens, max_seqlen=5, backend="padded")
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_flash_backend_gradients_and_dropout_on_gpu():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("the flash backend needs Ampere or newer")
    torch.manual_seed(6)
    cu_seqlens = torch.tensor([0, 3, 4, 9, 10], device="cuda")
    inputs = [torch.randn(10, 2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    grads = []
    for backend in ("flash", "padded"):
        output = jagged_causal_attention(*inputs, cu_seqlens, max_seqlen=5, backend=backend)
        grads.append(torch.autograd.grad(output.float().square().sum(), inputs))
    for actual, expected in zip(*grads):
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)
    output = jagged_causal_attention(*inputs, cu_seqlens, max_seqlen=5, dropout_p=0.5, backend="flash")
    output.float().sum().backward()
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(tensor.grad).all() for tensor in inputs)
