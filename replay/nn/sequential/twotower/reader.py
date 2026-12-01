from typing import Any, Protocol, TypedDict

import numpy as np
import pandas as pd
import torch

from replay.data import FeatureSource
from replay.data.nn import TensorSchema


class _FeatureMetadata(TypedDict, total=False):
    shape: int
    padding: float


class FeaturesReaderProtocol(Protocol):
    def __getitem__(self, key: str) -> torch.Tensor: ...

    @property
    def feature_names(self) -> list[str]: ...


class FeaturesReader(FeaturesReaderProtocol):
    """
    Prepares a dict of item features values that will be used for training and inference of the Item Tower.
    """

    def __init__(
        self,
        schema: TensorSchema,
        metadata: dict[str, _FeatureMetadata],
        path: str,
        **kwargs: Any,
    ) -> None:
        """
        :param schema: the same tensor schema used in the TwoTower model.
        :param metadata: A dictionary of feature names that
            associated with its shape and padding_value.\n
            For details, see the section :ref:`parquet-processing`.
        :param path: a path to parquet with dataframe of item features.\n
            **Note:**\n
            1. Dataframe columns must be already encoded.\n
            2. Every feature for the item "tower" in the `schema` must contain ``feature_sources`` with the names
               of the source features to create correct inverse mapping.
               Also, for each such feature one of the requirements must be met: the ``schema`` for the feature must
               contain ``feature_sources`` with a source of type ``FeatureSource.ITEM_FEATURES``
               or ``feature_hint`` of type ``FeatureHint.ITEM_ID``.
            3. ``metadata`` keys may be a subset of ``schema`` features satisfying the conditions in point 2.
        :param \\**kwargs: Additional keyword arguments passed directly to `pandas.read_parquet`
            when reading parquet file provided in ``path``. These allow for flexible reading configuration.
            For example, it's possible to provide ``filesystem`` param for reading from s3.
            Note that parameters ``path`` and ``columns`` are already set internally and should not be overridden.
        """
        if schema.item_id_feature_name is None:
            msg = (
                "Items identifier doesn't specified."
                "Please pass a `TensorFeatureInfo` to `TensorSchema` with parameter feature_hint "
                "setted to FeatureHint.ITEM_ID."
            )
            raise ValueError(msg)

        item_feature_names = [
            info.feature_source.column
            for name, info in schema.items()
            if info.feature_source.source == FeatureSource.ITEM_FEATURES or name == schema.item_id_feature_name
        ]
        metadata_names = list(metadata.keys())

        if (unique_metadata_names := set(metadata_names)) > (unique_schema_names := set(item_feature_names)):
            extra_metadata_names = unique_metadata_names - unique_schema_names
            if extra_metadata_names:
                msg = (
                    "The metadata contains information about the following columns,"
                    f"which are not described in schema: {extra_metadata_names}."
                )
                raise ValueError(msg)

        features = pd.read_parquet(path=path, columns=list({*metadata_names, schema.item_id_feature_name}), **kwargs)

        def add_padding(row: np.ndarray, max_len: int, padding_value: float) -> np.ndarray:
            return np.concatenate(([padding_value] * (max_len - len(row)), row))

        for k, v in metadata.items():
            if not v:
                continue
            features[k] = features[k].apply(add_padding, args=(v["shape"], v["padding"]))

        inverse_feature_names_mapping = {
            schema[feature].feature_source.column: feature
            for feature in item_feature_names
            if feature in metadata_names
        }
        features.rename(columns=inverse_feature_names_mapping, inplace=True)
        features.sort_values(by=schema.item_id_feature_name, inplace=True)
        features.reset_index(drop=True, inplace=True)

        self._features = {}
        feature: np.ndarray

        for k in metadata_names:
            if schema[k].is_list:
                values = features[k].tolist()
                feature = (
                    np.array(values, dtype=np.float32)
                    if schema[k].is_num
                    else np.array(values, dtype=np.int64)
                )
            else:
                dtype = np.float32 if schema[k].is_num else np.int64
                feature = features[k].to_numpy(dtype=dtype)

            feature_tensor = torch.asarray(
                feature,
                dtype=torch.float32 if schema[k].is_num else torch.int64,
            )
            self._features[k] = feature_tensor

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._features[key]

    @property
    def feature_names(self) -> list[str]:
        return list(self._features.keys())
