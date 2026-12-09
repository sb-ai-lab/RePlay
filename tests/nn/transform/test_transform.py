import copy

import pytest
import torch

from replay.nn.transform import (
    AdaptiveTrimTransform,
    CopyTransform,
    EqualityMaskTransform,
    GroupTransform,
    MultiClassNegativeSamplingTransform,
    NextTokenTransform,
    RenameTransform,
    SelectTransform,
    SequenceRollTransform,
    TargetAwareAdaptiveTrimTransform,
    TensorOpTransform,
    TokenMaskTransform,
    TrimTransform,
    UniformNegativeSamplingTransform,
    UnsqueezeTransform,
)


@pytest.mark.parametrize(
    "random_batch",
    [
        ({"batch_size": 5, "max_len": 10, "cardinality": 30}),
        ({"batch_size": 64, "max_len": 200, "cardinality": 3}),
        ({"batch_size": 1024, "max_len": 500, "cardinality": 300}),
    ],
    indirect=True,
)
@pytest.mark.parametrize("shift", [1, 5])
def test_next_token_label_transform(random_batch, shift):
    label_name = "item_id"
    ignore_features = ["user_id", "user_id_mask", "negative_selector"]
    transform = NextTokenTransform(label_name=label_name, ignore=ignore_features, shift=shift)
    transformed_batch = transform(random_batch)

    for feature in random_batch.keys():
        if any(feature.startswith(q) for q in ignore_features):
            torch.testing.assert_close(transformed_batch[feature], random_batch[feature])
        else:
            torch.testing.assert_close(transformed_batch[feature], random_batch[feature][:, :-shift])

    torch.testing.assert_close(transformed_batch["positive_labels"], random_batch[label_name][:, shift:])
    torch.testing.assert_close(transformed_batch["positive_labels_mask"], random_batch[f"{label_name}_mask"][:, shift:])


@pytest.mark.parametrize(
    "shift, batch",
    [
        (100, {"item_id": torch.tensor([[0]]), "user_id": torch.tensor([0])}),
        (1, {"item_id": torch.tensor([0, 1]), "user_id": torch.tensor([0])}),
    ],
    ids=["Incorrect shift value", "Incorrect tensor shape"],
)
def test_next_token_label_raises_error(batch, shift):
    with pytest.raises(ValueError):
        transform = NextTokenTransform(label_name="item_id", shift=shift)
        transform(batch)


def test_rename_transform(random_batch):
    transform = RenameTransform({"user_id": "query_id", "item_id_mask": "padding_mask"})

    source_batch = copy.deepcopy(random_batch)
    transformed_batch = transform(random_batch)

    assert transformed_batch["query_id"].equal(source_batch["user_id"])
    assert transformed_batch["padding_mask"].equal(source_batch["item_id_mask"])

    assert {"query_id", "padding_mask"}.isdisjoint(set(source_batch.keys()))
    assert {"user_id", "item_id_mask"}.isdisjoint(set(transformed_batch.keys()))


def test_rename_transform_raises(random_batch):
    with pytest.raises(KeyError):
        transform = RenameTransform({"query_id": "user_id"})
        transform(random_batch)


@pytest.mark.parametrize(
    "random_batch, cardinality, num_negative_samples",
    [
        ({"batch_size": 5, "max_len": 10, "cardinality": 30}, 30, 29),
        ({"batch_size": 64, "max_len": 200, "cardinality": 3}, 3, 1),
    ],
    indirect=["random_batch"],
)
@pytest.mark.parametrize("generate_sample_distribution", [True, False])
def test_negative_sampling_transform(random_batch, cardinality, num_negative_samples, generate_sample_distribution):
    sample_distribution = None
    if generate_sample_distribution:
        sample_distribution = torch.rand(cardinality)

    transform = UniformNegativeSamplingTransform(
        cardinality=cardinality, num_negative_samples=num_negative_samples, sample_distribution=sample_distribution
    )

    transformed_batch = transform(random_batch)

    assert "negative_labels" in transformed_batch.keys()
    assert transformed_batch["negative_labels"].size() == (num_negative_samples,)


@pytest.mark.parametrize(
    "random_batch, cardinality, num_classes, num_negative_samples",
    [
        ({"batch_size": 5, "max_len": 10, "cardinality": 30, "num_classes": 3}, 30, 3, 5),
        ({"batch_size": 64, "max_len": 200, "cardinality": 3, "num_classes": 2}, 3, 2, 1),
    ],
    indirect=["random_batch"],
)
def test_multiclass_negative_sampling_transform(random_batch, cardinality, num_classes, num_negative_samples):
    batch_size = random_batch["negative_selector"].size(0)

    generator = torch.Generator().manual_seed(0)
    sample_mask = torch.nn.functional.one_hot(torch.randint(0, num_classes, (cardinality,), generator=generator)).T

    transform = MultiClassNegativeSamplingTransform(
        num_negative_samples=num_negative_samples, sample_mask=sample_mask, generator=generator
    )

    transformed_batch = transform(random_batch)

    assert "negative_labels" in transformed_batch.keys()
    assert transformed_batch["negative_labels"].size() == (batch_size, num_negative_samples)
    for i in range(batch_size):
        class_i = transformed_batch["negative_selector"][i]
        all_class_ids = torch.where(sample_mask[class_i] > 0)[0]
        generated_negatives = transformed_batch["negative_labels"][i]
        assert torch.isin(generated_negatives, all_class_ids).all()


@pytest.mark.parametrize(
    "cardinality, num_negative_samples, sample_distribution",
    [(10, 1, torch.rand(100)), (10, 100, None)],
    ids=["Incorrect sample distribution last shape", "Incorrect num_negative_samples"],
)
def test_negative_sampling_raises(cardinality, num_negative_samples, sample_distribution):
    with pytest.raises(ValueError):
        UniformNegativeSamplingTransform(
            cardinality=cardinality, num_negative_samples=num_negative_samples, sample_distribution=sample_distribution
        )


@pytest.mark.parametrize(
    "num_negative_samples, sample_mask",
    [
        (100, torch.rand(5)),
        (100, torch.rand((2, 100))),
    ],
    ids=["Incorrect sample mask dim", "Incorrect num_negative_samples"],
)
def test_multiclass_negative_sampling_raises(num_negative_samples, sample_mask):
    with pytest.raises(ValueError):
        MultiClassNegativeSamplingTransform(num_negative_samples=num_negative_samples, sample_mask=sample_mask)


def test_unsqueeze_transform(random_batch):
    feature_to_unsqueeze = "cat_feature"

    source_shape = random_batch[feature_to_unsqueeze].shape
    transform = UnsqueezeTransform(feature_to_unsqueeze, -1)
    transformed_batch = transform(random_batch)

    assert transformed_batch[feature_to_unsqueeze].shape == (*source_shape, 1)


def test_unsqueeze_transform_raises_error(random_batch):
    transform = UnsqueezeTransform("cat_feature", 3)
    with pytest.raises(ValueError):
        transform(random_batch)


@pytest.mark.parametrize(
    "roll",
    [1, 5, -1, -5],
)
@pytest.mark.parametrize(
    "feature_to_roll, padding_value",
    [("item_id_mask", 1), ("item_id", 51)],
)
def test_rolling_transform(random_batch, roll, feature_to_roll, padding_value):
    source_tensor = random_batch[feature_to_roll].clone()

    transform = SequenceRollTransform(feature_to_roll, roll=roll, padding_value=padding_value)
    output_tensor = transform(random_batch)[feature_to_roll]

    if roll > 0:
        assert torch.equal(source_tensor[:, :-roll], output_tensor[:, roll:])
        assert torch.eq(output_tensor[:, :roll], padding_value).all().item()
    else:
        assert torch.equal(source_tensor[:, -roll:], output_tensor[:, :roll])
        assert torch.eq(output_tensor[:, roll:], padding_value).all().item()


def test_group_transform(random_batch):
    transform = GroupTransform({"features": ["item_id", "cat_feature"]})
    transformed_batch = transform(random_batch)

    assert "features" in transformed_batch.keys()
    assert {"item_id", "cat_feature"} == set(transformed_batch["features"].keys())
    assert {"item_id", "cat_feature"} not in set(transformed_batch.keys())


@pytest.mark.parametrize(
    "random_batch",
    [{"batch_size": 64, "max_len": 200, "cardinality": 3}],
    indirect=True,
)
def test_token_mask_transform(random_batch):
    transform = TokenMaskTransform(token_name="item_id_mask")
    transformed_batch = transform(random_batch)

    token_mask = transformed_batch["token_mask"]
    padding_mask = transformed_batch["item_id_mask"]
    not_padded_token_mask = token_mask[padding_mask]

    assert torch.any(not_padded_token_mask == 0)


@pytest.mark.parametrize(
    "mask_prob, expected_mask",
    [
        pytest.param(1e-6, [[0, 0, 1, 1], [0, 1, 1, 0]], id="no-tokens-masked"),
        pytest.param(1 - 1e-6, [[0, 0, 0, 0], [0, 0, 1, 0]], id="all-tokens-masked"),
    ],
)
def test_token_mask_transform_corner_cases(mask_prob, expected_mask):
    padding_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.bool)
    transform = TokenMaskTransform(
        mask_prob=mask_prob,
        token_name="padding_mask",
        generator=torch.Generator().manual_seed(0),
    )
    transformed_batch = transform({"padding_mask": padding_mask})

    token_mask = transformed_batch["token_mask"]
    torch.testing.assert_close(token_mask, torch.tensor(expected_mask, dtype=torch.bool))
    assert not (token_mask & ~padding_mask).any()


@pytest.mark.parametrize("mask_prob", [0.0, 1.0])
def test_token_mask_transform_rejects_boundary_probabilities(mask_prob):
    with pytest.raises(ValueError, match="0 < `mask_prob` < 1"):
        TokenMaskTransform(mask_prob=mask_prob, token_name="padding_mask")


@pytest.mark.parametrize("max_len", [1, 10])
def test_trim_transform(random_batch, max_len):
    features_to_trim = ["item_id", "cat_feature"]
    transform = TrimTransform(max_len, features_to_trim)
    transformed_batch = transform(random_batch)

    for feature in features_to_trim:
        assert transformed_batch[feature].shape[1] == max_len


def test_trim_transform_wrong_length(random_batch):
    features_to_trim = ["item_id", "cat_feature"]
    transform = TrimTransform(100, features_to_trim)
    with pytest.raises(AssertionError):
        transform(random_batch)


def test_adaptive_trim_transform(random_batch_with_fixed_padding_len):
    features_to_trim = ["item_id", "cat_feature"]
    transform = AdaptiveTrimTransform(features_to_trim, padding_mask_name="item_id_mask")
    transformed_batch = transform(random_batch_with_fixed_padding_len)

    assert features_to_trim == ["item_id", "cat_feature"]
    for feature in features_to_trim:
        assert transformed_batch[feature].shape[1] <= random_batch_with_fixed_padding_len[feature].shape[1]


def test_adaptive_trim_transform_wo_trim(random_batch_with_full_seqs):
    features_to_trim = ["item_id", "cat_feature"]
    transform = AdaptiveTrimTransform(features_to_trim, padding_mask_name="item_id_mask")
    transformed_batch = transform(random_batch_with_full_seqs)

    for feature in features_to_trim:
        assert transformed_batch[feature].shape[1] == random_batch_with_full_seqs[feature].shape[1]
    assert id(transformed_batch) == id(random_batch_with_full_seqs)


def test_adaptive_trim_transform_wrong_name(random_batch):
    transform = AdaptiveTrimTransform("item_id", padding_mask_name="wrong_name")
    with pytest.raises(KeyError):
        transform(random_batch)


def test_target_aware_trim_keeps_shifted_target_position():
    batch = {
        "item_id": torch.tensor([[0, 0, 3, 4, 5]]),
        "padding_mask": torch.tensor([[False, False, True, True, True]]),
        "target_padding_mask": torch.tensor([[False, True, True, True, True]]),
    }
    transform = TargetAwareAdaptiveTrimTransform("item_id")

    output = transform(batch)

    assert output["item_id"].tolist() == [[0, 3, 4, 5]]
    assert output["target_padding_mask"].tolist() == [[True, True, True, True]]
    assert batch["item_id"].shape == (1, 5)


def test_target_aware_trim_rejects_mismatched_masks():
    batch = {
        "item_id": torch.tensor([[0, 3, 4]]),
        "padding_mask": torch.tensor([[False, True, True]]),
        "target_padding_mask": torch.tensor([[True, True]]),
    }
    transform = TargetAwareAdaptiveTrimTransform("item_id")

    with pytest.raises(ValueError, match="equal shapes"):
        transform(batch)


def test_target_aware_trim_rejects_non_boolean_masks():
    batch = {
        "item_id": torch.tensor([[0, 3, 4]]),
        "padding_mask": torch.tensor([[0, 1, 1]]),
        "target_padding_mask": torch.tensor([[False, True, True]]),
    }
    transform = TargetAwareAdaptiveTrimTransform("item_id")

    with pytest.raises(TypeError, match="boolean dtype"):
        transform(batch)


@pytest.mark.parametrize(
    "batch, error, message",
    [
        (
            {
                "item_id": torch.tensor([0, 3, 4]),
                "padding_mask": torch.tensor([False, True, True]),
                "target_padding_mask": torch.tensor([False, True, True]),
            },
            ValueError,
            "shape",
        ),
        (
            {
                "item_id": torch.tensor([[0, 3, 4]]),
                "padding_mask": torch.tensor([[False, True, True]]),
                "target_padding_mask": torch.ones((1, 3), dtype=torch.bool, device="meta"),
            },
            ValueError,
            "same device",
        ),
        (
            {
                "item_id": torch.tensor([[0, 3]]),
                "padding_mask": torch.tensor([[False, True, True]]),
                "target_padding_mask": torch.tensor([[False, True, True]]),
            },
            ValueError,
            "must start",
        ),
    ],
)
def test_target_aware_trim_validates_input_shapes(batch, error, message):
    with pytest.raises(error, match=message):
        TargetAwareAdaptiveTrimTransform("item_id")(batch)


@pytest.mark.parametrize(
    "padding_mask, target_padding_mask",
    [
        (torch.tensor([[False, False, False]]), torch.tensor([[False, False, False]])),
        (torch.tensor([[True, True, True]]), torch.tensor([[True, True, True]])),
    ],
)
def test_target_aware_trim_keeps_batches_without_left_padding(padding_mask, target_padding_mask):
    batch = {
        "item_id": torch.tensor([[0, 3, 4]]),
        "padding_mask": padding_mask,
        "target_padding_mask": target_padding_mask,
    }

    assert TargetAwareAdaptiveTrimTransform("item_id")(batch) is batch


def test_select_transform(random_batch):
    features = ["item_id", ("cat_feature",)]
    transform = SelectTransform(features)
    transformed_batch = transform(random_batch)
    assert {"item_id", "cat_feature"} == set(transformed_batch.keys())
    assert torch.equal(random_batch["item_id"], transformed_batch["item_id"])
    assert torch.equal(random_batch["cat_feature"], transformed_batch["cat_feature"])


def test_select_transform_nested_keys(random_batch_with_nested_keys):
    features = ["item_id", ("group", "feature_2"), ("group", "feature_1")]

    transform = SelectTransform(features)
    transformed_batch = transform(random_batch_with_nested_keys)

    assert {"item_id", "group"} == set(transformed_batch.keys())
    assert {"feature_1", "feature_2"} == set(transformed_batch["group"].keys())

    assert torch.equal(random_batch_with_nested_keys["item_id"], transformed_batch["item_id"])
    assert torch.equal(random_batch_with_nested_keys["group"]["feature_1"], transformed_batch["group"]["feature_1"])
    assert torch.equal(random_batch_with_nested_keys["group"]["feature_2"], transformed_batch["group"]["feature_2"])


@pytest.mark.parametrize(
    "features",
    [(["item_id", ("group",)]), (["item_id", ("group",), ("group", "feature_1")])],
)
def test_select_transform_all_nested_keys(random_batch_with_nested_keys, features):
    transform = SelectTransform(features)
    transformed_batch = transform(random_batch_with_nested_keys)

    assert {"item_id", "group"} == set(transformed_batch.keys())
    assert set(random_batch_with_nested_keys["group"].keys()) == set(transformed_batch["group"].keys())
    assert set(random_batch_with_nested_keys["group"].items()) == set(transformed_batch["group"].items())


@pytest.mark.parametrize(
    "features",
    [
        ["missing_key"],
        [("missing_key",)],
        [("group", "missing")],
        [("missing", "missing")],
        [("missing", "missing", "missing")],
    ],
)
def test_select_transform_missing_raises(random_batch_with_nested_keys, features):
    with pytest.raises((KeyError, NotImplementedError)):
        SelectTransform(features)(random_batch_with_nested_keys)


@pytest.mark.parametrize("mode", ["and", "or", "xor"])
def test_eq_mask_transform(random_batch, mode):
    transform = EqualityMaskTransform(
        feature_name="cat_feature", equality_value=20, mask_name="item_id_mask", mode=mode
    )
    output_batch = transform(random_batch)

    assert output_batch["item_id_mask"].size() == random_batch["item_id_mask"].size()


def test_eq_mask_transform_raises():
    with pytest.raises(ValueError):
        EqualityMaskTransform(
            feature_name="cat_feature", equality_value=20, mask_name="item_id_mask", mode="wrong_mode"
        )


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(SelectTransform(["item_id", ("user_id",), ("group", "feature_2")]), id="SelectTransform"),
    ],
)
def test_immutability_input_batch_with_nested_keys_support(random_batch_with_nested_keys, transform):
    input_batch_id = id(random_batch_with_nested_keys)
    input_batch_keys = set(random_batch_with_nested_keys.keys())
    input_batch_items = random_batch_with_nested_keys.items()

    output_batch = transform(random_batch_with_nested_keys)

    assert id(output_batch) != input_batch_id

    assert id(random_batch_with_nested_keys) == input_batch_id
    assert set(random_batch_with_nested_keys.keys()) == input_batch_keys
    assert random_batch_with_nested_keys.items() == input_batch_items


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(CopyTransform(mapping={"item_id_mask": "padding_id"}), id="CopyTransform"),
        pytest.param(GroupTransform(mapping={"feature_tensors": ["item_id"]}), id="GroupTransform"),
        pytest.param(
            NextTokenTransform(label_name="item_id", ignore=["user_id", "user_id_mask"]),
            id="NextTokenTransform",
        ),
        pytest.param(RenameTransform(mapping={"item_id_mask": "padding_id"}), id="RenameTransform"),
        pytest.param(
            EqualityMaskTransform(feature_name="cat_feature", equality_value=20, mask_name="item_id_mask", mode="and"),
            id="EqualityMaskTransform",
        ),
        pytest.param(SequenceRollTransform(feature_name="item_id"), id="SequenceRollTransform"),
        pytest.param(TokenMaskTransform(token_name="item_id_mask"), id="TokenMaskTransform"),
        pytest.param(TrimTransform(seq_len=2, feature_names=["item_id"]), id="TrimTransform"),
        pytest.param(
            UniformNegativeSamplingTransform(cardinality=4, num_negative_samples=2),
            id="UniformNegativeSamplingTransform",
        ),
        pytest.param(
            MultiClassNegativeSamplingTransform(num_negative_samples=2, sample_mask=torch.rand((3, 4))),
            id="MultiClassNegativeSamplingTransform",
        ),
        pytest.param(UnsqueezeTransform(feature_name="item_id", dim=-1), id="UnsqueezeTransform"),
    ],
)
def test_immutability_input_batch(transform, random_batch):
    input_batch_id = id(random_batch)
    input_batch_keys = set(random_batch.keys())
    input_batch_items = random_batch.items()

    output_batch = transform(random_batch)

    assert id(output_batch) != input_batch_id

    assert id(random_batch) == input_batch_id
    assert set(random_batch.keys()) == input_batch_keys
    assert random_batch.items() == input_batch_items


def test_adaptive_trim_transform_immutability(random_batch_with_fixed_padding_len):
    input_batch_id = id(random_batch_with_fixed_padding_len)
    input_batch_keys = set(random_batch_with_fixed_padding_len.keys())
    input_batch_items = random_batch_with_fixed_padding_len.items()

    transform = AdaptiveTrimTransform(["item_id", "cat_feature"], padding_mask_name="item_id_mask")
    output_batch = transform(random_batch_with_fixed_padding_len)

    assert id(output_batch) != input_batch_id

    assert id(random_batch_with_fixed_padding_len) == input_batch_id
    assert set(random_batch_with_fixed_padding_len.keys()) == input_batch_keys
    assert random_batch_with_fixed_padding_len.items() == input_batch_items


def test_tensor_op_transform_unary(random_batch):
    source_mask = random_batch["item_id_mask"].clone()

    transformed_batch = TensorOpTransform(torch.logical_not, "item_id_mask")(random_batch)

    torch.testing.assert_close(transformed_batch["item_id_mask"], torch.logical_not(source_mask))
    torch.testing.assert_close(random_batch["item_id_mask"], source_mask)


def test_tensor_op_transform_binary(random_batch):
    expected_mask = torch.logical_and(random_batch["item_id_mask"], random_batch["cat_feature_mask"])

    transformed_batch = TensorOpTransform(
        torch.logical_and,
        "item_id_mask",
        "cat_feature_mask",
        out="combined_mask",
    )(random_batch)

    torch.testing.assert_close(transformed_batch["combined_mask"], expected_mask)
    assert "combined_mask" not in random_batch


def test_tensor_op_transform_rejects_non_callable():
    with pytest.raises(TypeError, match=r"The function parameter must be callable\."):
        TensorOpTransform(None, "mask")


def test_tensor_op_transform_requires_input():
    with pytest.raises(ValueError, match=r"At least one input tensor must be specified\."):
        TensorOpTransform(torch.logical_not)
