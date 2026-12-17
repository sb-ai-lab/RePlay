<img src="docs/images/replay_logo_color.svg" height="50"/>
<br>

[![GitHub License](https://img.shields.io/github/license/sb-ai-lab/RePlay)](https://github.com/sb-ai-lab/RePlay/blob/main/LICENSE)
[![PyPI - Version](https://img.shields.io/pypi/v/replay-rec)](https://pypi.org/project/replay-rec)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://sb-ai-lab.github.io/RePlay/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/replay-rec)](https://pypistats.org/packages/replay-rec)
<br>
[![GitHub Workflow Status (with event)](https://img.shields.io/github/actions/workflow/status/sb-ai-lab/replay/main.yml)](https://github.com/sb-ai-lab/RePlay/actions/workflows/main.yml?query=branch%3Amain)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Python Versions](https://img.shields.io/pypi/pyversions/replay-rec.svg?logo=python&logoColor=white)](https://pypi.org/project/replay-rec)
[![Join the community on GitHub Discussions](https://badgen.net/badge/join%20the%20discussion/on%20github/black?icon=github)](https://github.com/sb-ai-lab/RePlay/discussions)


RePlay is an advanced framework designed to facilitate the development and evaluation of recommendation systems. It provides a robust set of tools covering the entire lifecycle of a recommendation system pipeline:

## 🚀 Features:
* **Data Preprocessing and Splitting:** Streamlines the data preparation process for recommendation systems, ensuring optimal data structure and format for efficient processing.
* **Wide Range of Recommendation Models:** Enables building of recommendation models from State-of-the-Art to commonly-used baselines and evaluate their performance and quality.
* **Hyperparameter Optimization:** Offers tools for fine-tuning model parameters to achieve the best possible performance, reducing the complexity of the optimization process.
* **Comprehensive Evaluation Metrics:** Incorporates a wide range of evaluation metrics to assess the accuracy and effectiveness of recommendation models.
* **Model Ensemble and Hybridization:** Supports combining predictions from multiple models and creating two-level (ensemble) models to enhance the quality of recommendations.
* **Seamless Mode Transition:** Facilitates easy transition from offline experimentation to online production environments, ensuring scalability and flexibility.

## 💻 Hardware and Environment Compatibility:
1. **Diverse Hardware Support:** Compatible with various hardware configurations including CPU, GPU, Multi-GPU.
2. **Cluster Computing Integration:** Integrating with PySpark for distributed computing, enabling scalability for large-scale recommendation systems.

<a name="toc"></a>
# Table of Contents

* [Quickstart](#quickstart)
* [Installation](#installation)
* [Resources](#examples)
* [Contributing to RePlay](#contributing)


<a name="quickstart"></a>
## 📈 Quickstart

```bash
pip install replay-rec[all]
```

Pyspark-based model and [fast](https://github.com/sb-ai-lab/RePlay/blob/main/examples/11_sasrec_dataframes_comparison.ipynb) polars-based data preprocessing:
```python
from polars import from_pandas
from rs_datasets import MovieLens

from replay.data import Dataset, FeatureHint, FeatureInfo, FeatureSchema, FeatureType
from replay.data.dataset_utils import DatasetLabelEncoder
from replay.metrics import HitRate, NDCG, Experiment
from replay.models import ItemKNN
from replay.utils.spark_utils import convert2spark
from replay.utils.session_handler import State
from replay.splitters import RatioSplitter

spark = State().session

ml_1m = MovieLens("1m")
K = 10

# convert data to polars
interactions = from_pandas(ml_1m.ratings)

# data splitting
splitter = RatioSplitter(
    test_size=0.3,
    divide_column="user_id",
    query_column="user_id",
    item_column="item_id",
    timestamp_column="timestamp",
    drop_cold_items=True,
    drop_cold_users=True,
)
train, test = splitter.split(interactions)

# datasets creation
feature_schema = FeatureSchema(
    [
        FeatureInfo(
            column="user_id",
            feature_type=FeatureType.CATEGORICAL,
            feature_hint=FeatureHint.QUERY_ID,
        ),
        FeatureInfo(
            column="item_id",
            feature_type=FeatureType.CATEGORICAL,
            feature_hint=FeatureHint.ITEM_ID,
        ),
        FeatureInfo(
            column="rating",
            feature_type=FeatureType.NUMERICAL,
            feature_hint=FeatureHint.RATING,
        ),
        FeatureInfo(
            column="timestamp",
            feature_type=FeatureType.NUMERICAL,
            feature_hint=FeatureHint.TIMESTAMP,
        ),
    ]
)

train_dataset = Dataset(feature_schema=feature_schema, interactions=train)
test_dataset = Dataset(feature_schema=feature_schema, interactions=test)

# data encoding
encoder = DatasetLabelEncoder()
train_dataset = encoder.fit_transform(train_dataset)
test_dataset = encoder.transform(test_dataset)

# convert datasets to spark
train_dataset.to_spark()
test_dataset.to_spark()

# model training
model = ItemKNN()
model.fit(train_dataset)

# model inference
encoded_recs = model.predict(
    dataset=train_dataset,
    k=K,
    queries=test_dataset.query_ids,
    filter_seen_items=True,
)

recs = encoder.query_and_item_id_encoder.inverse_transform(encoded_recs)

# model evaluation
metrics = Experiment(
    [NDCG(K), HitRate(K)],
    test,
    query_column="user_id",
    item_column="item_id",
    rating_column="rating",
)
metrics.add_result("ItemKNN", recs)
print(metrics.results)
```

<a name="installation"></a>
## 🔧 Installation

Installation via `pip` package manager is recommended by default:

```bash
pip install replay-rec
```

In this case it will be installed the `core` package without `PySpark` and `PyTorch` dependencies.
Also `experimental` submodule will not be installed.

To install `experimental` submodule please specify the version with `rc0` suffix.
For example:

```bash
pip install replay-rec==XX.YY.ZZrc0
```

### Extras

In addition to the core package, several extras are also provided, including:
- `[spark]`: Install PySpark functionality
- `[torch]`: Install PyTorch and Lightning functionality

Example:
```bash
# Install core package with PySpark dependency
pip install replay-rec[spark]

# Install package with experimental submodule and PySpark dependency
pip install replay-rec[spark]==XX.YY.ZZrc0
```

Additionally, `replay-rec[torch]` may be installed with CPU-only version of `torch` by providing its respective index URL during installation:
```bash
# Install package with the CPU version of torch
pip install replay-rec[torch] --extra-index-url https://download.pytorch.org/whl/cpu
```


To build RePlay from sources please use the [instruction](CONTRIBUTING.md#installing-from-the-source).


### Optional features
RePlay includes a set of optional features which require users to install optional dependencies manually. These features include:

1) Hyperpearameter search via Optuna:
```bash
pip install optuna
```

2) Model compilation via OpenVINO:
```bash
pip install openvino onnx onnxscript
```

3) Vector database and hierarchical search support:
```bash
pip install hnswlib fixed-install-nmslib
```

4) (Experimental) LightFM model support:
```bash
pip install ligfhtfm
```
> **_NOTE_** : LightFM is not officially supported for Python 3.12 due to discontinued maintenance of the library. If you wish to install it locally, you'll have to use a patched fork of LightFM, such as the [one used internally](https://github.com/daviddavo/lightfm).


<a name="examples"></a>
## 📑  Resources

### Usage examples
| example name | description |
| -- | -- | 
| [RePlay Basics](https://github.com/sb-ai-lab/RePlay/blob/main/examples/01_replay_basics.ipynb) | get started with RePlay|
| [Models Comparison](https://github.com/sb-ai-lab/RePlay/blob/main/examples/02_models_comparison.ipynb) | reproducible models comparison on [MovieLens-1M dataset](https://grouplens.org/datasets/movielens/1m/)|
| [Features Preprocessing and LightFM](https://github.com/sb-ai-lab/RePlay/blob/main/examples/03_features_preprocessing_and_lightFM.ipynb) | LightFM example with pyspark for feature preprocessing |
 [Splitters](https://github.com/sb-ai-lab/RePlay/blob/main/examples/04_splitters.ipynb) | An example of using RePlay data splitters 
|[Feature Generators](https://github.com/sb-ai-lab/RePlay/blob/main/examples/05_feature_generators.ipynb) | Feature generation with RePlay |
 [Item2item Recommendations.ipynb](https://github.com/sb-ai-lab/RePlay/blob/main/examples/06_item2item_recommendations.ipynb) | Item to Item recommendations example |
| [Filters](https://github.com/sb-ai-lab/RePlay/blob/main/examples/07_filters.ipynb) | An example of using filters |
| [Recommending for categories](https://github.com/sb-ai-lab/RePlay/blob/main/examples/08_recommending_for_categories.ipynb) | An example of recommendation for product categories |
[Neural TS](https://github.com/sb-ai-lab/RePlay/blob/main/examples/09_neural_ts_exp.ipynb) | An example of using Neural Thompson Sampling bandit model (based on Wide&Deep architecture) |
[Personalized Bandit Comparison](https://github.com/sb-ai-lab/RePlay/blob/main/examples/10_personalized_bandit_comparison.ipynb) | A comparison of context-free and contextual bandit models |
[Hierarchical Recommender](https://github.com/sb-ai-lab/RePlay/blob/main/examples/11_hierarchical_recommender.ipynb) | An example of using HierarchicalRecommender with user-disjoint LinUCB |
[SASRec Example](https://github.com/sb-ai-lab/RePlay/blob/main/examples/sasrec/example.ipynb) | An example of using transformer-based SASRec model to generate recommendations via ParquetModule |
[SASRec dataframes comparison [deprecated]](https://github.com/sb-ai-lab/RePlay/blob/main/examples/sasrec/dataframes_comparison.ipynb) | Speed comparison of using different frameworks (pandas, polars, pyspark) for data processing during SASRec training|
[SASRec with PR-Entmax loss](https://github.com/sb-ai-lab/RePlay/blob/main/examples/sasrec/prentmax_example.ipynb) | An example of training SASRec with PR-Entmax, a loss function designed to reduce popularity bias, and comparing its recommendation metrics with CE loss. |
[BERT4rec Example](https://github.com/sb-ai-lab/RePlay/blob/main/examples/bert4rec/example.ipynb) | An example of using transformer-based BERT4Rec model to generate recommendations |
[TwoTower Simple Example](https://github.com/sb-ai-lab/RePlay/blob/main/examples/twotower/simple_example.ipynb) | A simple example of using transformer-based TwoTower model with batch-wise reading and preprocessing via ParquetModule |
[TwoTower Advanced Example](https://github.com/sb-ai-lab/RePlay/blob/main/examples/twotower/advanced_example.ipynb) | An advanced example that expands the previous one, demonstrating how to construct a model via blocks, accelerate the model, and use additional dataset features
|[TwoTower Compiled Inference](https://github.com/sb-ai-lab/RePlay/blob/main/examples/twotower/compiled_inference.ipynb) | An example of packaging a trained TwoTower model for online serving with `replay.nn.compiled`: an OpenVINO query-tower graph with an item-embedding matrix or a single full-model graph, score filtering over the whole catalog or a candidate set, and NumPy request encoding without PyTorch |

### Videos and papers
* **Video guides**:
	- [Replay for offline recommendations, AI Journey 2021](https://www.youtube.com/watch?v=ejQZKGAG0xs)

* **Research papers**:
    - [Mitigating Popularity Bias in Sequential Recommendations with Sparse Prior-Regularized Objective](https://arxiv.org/abs/2610.17823) Anton Pembek, Anton Klenitskiy, Alexander Savchenko, Alexey Vasilev. In The 35th ACM International Conference on Information and Knowledge Management (CIKM 2026)
    - [RePlay: a Recommendation Framework for Experimentation and Production Use](https://arxiv.org/abs/2409.07272) Alexey Vasilev, Anna Volodkevich, Denis Kulandin, Tatiana Bysheva, Anton Klenitskiy. In The 18th ACM Conference on Recommender Systems (RecSys '24)
	- [Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec?](https://doi.org/10.1145/3604915.3610644) Anton Klenitskiy, Alexey Vasilev. In The 17th ACM Conference on Recommender Systems (RecSys '23)
    - [The Long Tail of Context: Does it Exist and Matter?](https://arxiv.org/abs/2210.01023). Konstantin Bauman, Alexey Vasilev, Alexander Tuzhilin. In Workshop on Context-Aware Recommender Systems (CARS) (RecSys '22)
    - [Multiobjective Evaluation of Reinforcement Learning Based Recommender Systems](https://doi.org/10.1145/3523227.3551485). Alexey Grishanov, Anastasia Ianina, Konstantin Vorontsov. In The 16th ACM Conference on Recommender Systems (RecSys '22)
    - [Quality Metrics in Recommender Systems: Do We Calculate Metrics Consistently?](https://doi.org/10.1145/3460231.3478848) Yan-Martin Tamm, Rinchin Damdinov, Alexey Vasilev. In The 15th ACM Conference on Recommender Systems (RecSys '21)

<a name="contributing"></a>
## 💡 Contributing to RePlay

We welcome community contributions. For details please check our [contributing guidelines](CONTRIBUTING.md).

