SasRec
======

SasRec
______
.. autoclass:: replay.nn.sequential.SasRec
   :members: __init__, forward, from_params

SasRec Building Blocks
______________________

SasRecBody
``````````````````````````````

.. autoclass:: replay.nn.sequential.SasRecBody
   :members: __init__, forward

SasRecTransformerLayer
``````````````````````````````
.. autoclass:: replay.nn.sequential.SasRecTransformerLayer
   :members: __init__, forward

PositionAwareAggregator
``````````````````````````````
.. autoclass:: replay.nn.sequential.PositionAwareAggregator
   :members: __init__, forward

MultiHead Differential Attention
````````````````````````````````

MultiHeadDifferentialAttention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autoclass:: replay.nn.attention.MultiHeadDifferentialAttention
   :members: __init__, forward

DiffTransformerBlock
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autoclass:: replay.nn.sequential.DiffTransformerBlock
   :members: __init__, forward

DiffTransformerLayer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autoclass:: replay.nn.sequential.DiffTransformerLayer
   :members: __init__, forward


SasRec Transforms
_________________
.. autofunction:: replay.nn.transform.template.make_default_sasrec_transforms

TwoTower
=========

.. _TwoTower:

TwoTower
_________
.. autoclass:: replay.nn.sequential.TwoTower
   :members: __init__, forward, from_params

TwoTower Building Blocks
_________________________

TwoTowerBody
``````````````````````````````

.. autoclass:: replay.nn.sequential.TwoTowerBody

QueryTower
``````````````````````````````

.. autoclass:: replay.nn.sequential.QueryTower
   :members: __init__, forward

LengthBucketedQueryEncoder
``````````````````````````````

.. autoclass:: replay.nn.sequential.LengthBucketedQueryEncoder
   :members: __init__, forward

ItemTower
``````````````````````````````

.. autoclass:: replay.nn.sequential.ItemTower
   :members: __init__, forward, from_item_features, from_checkpoint

.. FeaturesReader_:

FeaturesReader
``````````````````````````````

.. autoclass:: replay.nn.sequential.twotower.FeaturesReader
   :members: __init__

TwoTower Transforms
___________________
.. autofunction:: replay.nn.transform.template.make_default_twotower_transforms


.. _Losses:

Losses
======

:ref:`BCE <loss-bce>`, :ref:`BCESampled <loss-bce-sampled>`, :ref:`CESampled <loss-ce-sampled>`, :ref:`LogInCE <loss-login-ce>`, :ref:`LogInCESampled <loss-login-ce-sampled>`, :ref:`LogOutCE <loss-logout-ce>` support the calculation of logits for the case of multi-positive labels (there are several labels for each position in the sequence).
A source of multi-positive labels: https://arxiv.org/abs/2205.04507

.. _loss-bce:

BCE
___
.. autoclass:: replay.nn.loss.BCE
   :members: forward

.. _loss-bce-sampled:

BCESampled
__________
.. autoclass:: replay.nn.loss.BCESampled
   :members: __init__, forward

CE
___
.. autoclass:: replay.nn.loss.CE
   :members: __init__, forward

.. _loss-ce-sampled:

CESampled
__________
.. autoclass:: replay.nn.loss.CESampled
   :members: __init__, forward

GroupedCESampled
________________
.. autoclass:: replay.nn.loss.GroupedCESampled
   :members: __init__, forward

PREntmax
________
.. autoclass:: replay.nn.loss.PREntmax
   :members: __init__, forward

PREntmaxSampled
_______________
.. autoclass:: replay.nn.loss.PREntmaxSampled
   :members: __init__, forward

.. _loss-login-ce:

LogInCE
_______
.. autoclass:: replay.nn.loss.LogInCE
   :members: __init__, forward

.. _loss-login-ce-sampled:

LogInCESampled
______________
.. autoclass:: replay.nn.loss.LogInCESampled
   :members: __init__, forward

GroupedLogInCESampled
_____________________
.. autoclass:: replay.nn.loss.GroupedLogInCESampled
   :members: __init__, forward

.. _loss-logout-ce:

LogOutCE
________
.. autoclass:: replay.nn.loss.LogOutCE
   :members: __init__, forward

Scalable Cross Entropy
______________________

SCEParams
`````````
.. autoclass:: replay.models.nn.loss.SCEParams

ScalableCrossEntropyLoss
````````````````````````
.. autoclass:: replay.models.nn.loss.ScalableCrossEntropyLoss
   :members: __init__, __call__

Model Building Blocks
======================
Building blocks for neural network models.

Embeddings
__________

SequenceEmbedding
`````````````````
.. autoclass:: replay.nn.embedding.SequenceEmbedding
   :members: __init__, forward, embeddings_dim, get_item_weights

CategoricalEmbedding
````````````````````
.. autoclass:: replay.nn.embedding.CategoricalEmbedding
   :members: __init__, forward, embedding_dim, weight

NumericalEmbedding
``````````````````
.. autoclass:: replay.nn.embedding.NumericalEmbedding
   :members: __init__, forward, embedding_dim, weight

IdentityEmbedding
``````````````````
.. autoclass:: replay.nn.embedding.IdentityEmbedding
   :members: __init__, forward, embedding_dim, weight


Aggregators
___________
The main purpose of these modules is to aggregate embeddings.
But in general, you can use them to aggregate any type of tensors.

SumAggregator
`````````````
.. autoclass:: replay.nn.agg.SumAggregator
   :members: __init__, forward, embedding_dim

ConcatAggregator
````````````````
.. autoclass:: replay.nn.agg.ConcatAggregator
   :members: __init__, forward, embedding_dim


Feed Forward Networks
_____________________

PointWiseFeedForward
````````````````````
.. autoclass:: replay.nn.ffn.PointWiseFeedForward
   :members: __init__, forward

SwiGLU
`````````````
.. autoclass:: replay.nn.ffn.SwiGLU
   :members: __init__, forward

SwiGLUEncoder
`````````````
.. autoclass:: replay.nn.ffn.SwiGLUEncoder
   :members: __init__, forward


Attention Masks
_______________

DefaultAttentionMask
````````````````````
.. autoclass:: replay.nn.mask.DefaultAttentionMask
   :members: __init__, __call__


Transformer Heads
_________________

EmbeddingTyingHead
``````````````````
.. autoclass:: replay.nn.head.EmbeddingTyingHead
   :members: forward

Universal Lighting module
=========================

LightningModule
_______________
.. autoclass:: replay.nn.lightning.LightningModule
   :members: __init__, forward, candidates_to_score

TrainOutput
___________
.. autoclass:: replay.nn.output.TrainOutput
   :members:

InferenceOutput
_______________
.. autoclass:: replay.nn.output.InferenceOutput
   :members:


.. _Transforms:

Transforms for ParquetModule
====================================================

This submodule contains a set of standard PyTorch tensor transformations necessary for neural network models. 
Every Transform (transformation) is a child class of ``torch.nn.Module`` which forward pass takes as an input a batch (python dictionary) 
and returns a copy of the input batch with some applyed transformation. 

These Transforms are intended for use with the :ref:`Parquet-Module`. The `ParquetModule` object gets transformations via the `transforms` parameter.

To pass the `transforms` parameter correctly, specify a sequence (a list) of transformations for every used data split, for example:

.. code-block:: python

   {
      "train": [NextTokenTransform(label_field="item_id", shift=1), ...],
      "validate": [...]
   }


``ParquetModule`` converts every specified list of transformations into ``torch.nn.Sequential``, which will be applied per batch on a device, 
then the resulting batch after all transformations will be used as a model input. 

RePlay provides functions that create a standard set of transformations for models that can also be used as the basis 
for custom, more complicated sets of transformations. See :ref:`Standard set of transforms for models <transforms-for-models>`.


CopyTransform
__________________
.. autoclass:: replay.nn.transform.CopyTransform
    :members: __init__

EqualityMaskTransform
__________________________
.. autoclass:: replay.nn.transform.EqualityMaskTransform
    :members: __init__

GroupTransform
__________________
.. autoclass:: replay.nn.transform.GroupTransform
    :members: __init__

RenameTransform
__________________
.. autoclass:: replay.nn.transform.RenameTransform
    :members: __init__

UnsqueezeTransform
__________________
.. autoclass:: replay.nn.transform.UnsqueezeTransform
    :members: __init__

NextTokenTransform
__________________
.. autoclass:: replay.nn.transform.NextTokenTransform
    :members: __init__

TokenMaskTransform
__________________
.. autoclass:: replay.nn.transform.TokenMaskTransform
    :members: __init__

TrimTransform
__________________
.. autoclass:: replay.nn.transform.TrimTransform
    :members: __init__

AdaptiveTrimTransform
_____________________
.. autoclass:: replay.nn.transform.AdaptiveTrimTransform
    :members: __init__

TargetAwareAdaptiveTrimTransform
________________________________
.. autoclass:: replay.nn.transform.TargetAwareAdaptiveTrimTransform
    :members: __init__

SelectTransform
______________________
.. autoclass:: replay.nn.transform.SelectTransform
    :members: __init__

SequenceRollTransform
______________________
.. autoclass:: replay.nn.transform.SequenceRollTransform
    :members: __init__

UniformNegativeSamplingTransform
_________________________________
.. autoclass:: replay.nn.transform.UniformNegativeSamplingTransform
    :members: __init__

GroupedUniformNegativeSamplingTransform
________________________________________
.. autoclass:: replay.nn.transform.GroupedUniformNegativeSamplingTransform
    :members: __init__

MultiClassNegativeSamplingTransform
____________________________________
.. autoclass:: replay.nn.transform.MultiClassNegativeSamplingTransform
    :members: __init__


.. _transforms-for-models:

A standard set of transforms for models
_______________________________________

SasRec Transforms
````````````````````
.. autofunction:: replay.nn.transform.template.make_default_sasrec_transforms
    :noindex:

TwoTower Transforms
````````````````````
.. autofunction:: replay.nn.transform.template.make_default_twotower_transforms
    :noindex:

Easy training, validation and inference with Lightning
========================================================
Replay provides Callbacks and Postprocessors to make the model training, validation and inference process as convenient as possible.

During training/validation:

   You can define the list of validation metrics and the model is determined to be the best and is saved if the metric updates its value during validation.

During inference:

   You can get the recommendations in the following formats: ``PySpark DataFrame``, ``Pandas DataFrame``, ``Polars DataFrame``, ``PyTorch tensors``.
   Each types corresponds to a callback. You can filter the results using postprocessors strategy.
   In addition to outputting logits (scores) from the model, you can output any hidden states using ``HiddenStateCallback``.

For a better understanding, you should look at examples of using neural network models.


Callbacks
_________

ComputeMetricsCallback
`````````````````````````
.. autoclass:: replay.nn.lightning.callback.ComputeMetricsCallback
   :members: __init__

PandasTopItemsCallback
````````````````````````
.. autoclass:: replay.nn.lightning.callback.PandasTopItemsCallback
   :members: __init__, get_result

PolarsTopItemsCallback
````````````````````````
.. autoclass:: replay.nn.lightning.callback.PolarsTopItemsCallback
   :members: __init__, get_result

SparkTopItemsCallback
```````````````````````
.. autoclass:: replay.nn.lightning.callback.SparkTopItemsCallback
   :members: __init__, get_result

TorchTopItemsCallback
```````````````````````
.. autoclass:: replay.nn.lightning.callback.TorchTopItemsCallback
   :members: __init__, get_result

HiddenStatesCallback
`````````````````````
.. autoclass:: replay.nn.lightning.callback.HiddenStatesCallback
   :members: __init__, get_result

Postprocessors
______________

PostprocessorBase
`````````````````
.. autoclass:: replay.nn.lightning.postprocessor.PostprocessorBase
   :members: __init__, on_validation, on_prediction

SeenItemsFilter
```````````````
.. autoclass:: replay.nn.lightning.postprocessor.SeenItemsFilter
   :members: __init__, on_validation, on_prediction

Compiled Inference
==================

:func:`replay.nn.compiled.compile` exports a model's inference to ONNX and
compiles it with OpenVINO; :func:`replay.nn.compiled.load` reads the saved
artifact on machines without torch. ``TwoTower`` has two layouts. By default
only the query tower becomes a graph, and the item catalog is exported
separately as an embedding matrix. With ``compile_item_tower=True`` both
towers and their dot product are compiled into one graph that outputs scores
for the whole catalog or, under the ``explicit`` candidates policy, for the
passed candidates only.

compile
_______
.. autofunction:: replay.nn.compiled.compile

CompiledModel
_____________
.. autoclass:: replay.nn.compiled.CompiledModel
   :members: __init__, predict, save, manifest, input_names

load
____
.. autofunction:: replay.nn.compiled.load

Checkpoint config capture
_________________________

capture_config
``````````````
.. autofunction:: replay.nn.compiled.capture_config

ModelConfig
````````````
.. autoclass:: replay.nn.compiled.ModelConfig
   :members: __init__

save_config
```````````
.. autofunction:: replay.nn.compiled.save_config

read_config
```````````
.. autofunction:: replay.nn.compiled.read_config

Pre-inference encoding
______________________

encode_inputs
`````````````
.. autofunction:: replay.nn.compiled.encode_inputs

TwoTower item embeddings
________________________

export_item_embeddings
``````````````````````
.. autofunction:: replay.nn.compiled.export_item_embeddings

ItemEmbeddings
``````````````
.. autoclass:: replay.nn.compiled.ItemEmbeddings
   :members: __init__, save, num_items, embedding_dim

load_item_embeddings
````````````````````
.. autofunction:: replay.nn.compiled.load_item_embeddings

Artifact format and torch-free serving
______________________________________

A saved artifact directory holds ``model.onnx`` and ``manifest.json``
(the graph contract: features, input order and shapes, candidates policy,
encoding contract, stack versions, ``format_version``), optionally with
``item_embeddings.npy``/``item_embeddings.json`` for TwoTower pairs,
referenced from the manifest's ``item_matrix`` block. Manifests without a
known ``format_version`` are refused; newer versions than the installed
replay are refused as well. :func:`replay.nn.compiled.load` needs only
numpy and openvino — torch is never imported on the serving path, so
containers can skip the training stack entirely.
