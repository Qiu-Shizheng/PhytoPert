<div align="center">

# PhytoPert

**Predicting unmeasured perturbation responses across Arabidopsis cell types**

[User guide](docs/user-guide.md) · [Model card](docs/model-card.md) · [Architecture](docs/architecture.md) · [Arabidopsis checkpoint](checkpoints/arabidopsis) · [Download the model and examples](https://github.com/Qiu-Shizheng/PhytoPert/releases/download/v1.0.1/PhytoPert-v1.0.1.zip)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Framework](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)
![Species](https://img.shields.io/badge/Species-Arabidopsis%20thaliana-007F5F)
![License](https://img.shields.io/badge/License-MIT-blue)

</div>

PhytoPert predicts how gene expression changes in a cell type for which you have untreated cells. Supply the target cell type’s control profile and matched control and treated samples from other cell types exposed to the same intervention. The released model was trained for *Arabidopsis thaliana*.

For each gene, PhytoPert returns two changes relative to the target control: **mean log-normalised expression** and **the fraction of cells expressing the gene**. The outputs are population averages. Gene, functional-program and cell-context components show how the model adjusts the measured responses for the target population.

```mermaid
flowchart LR
    C["Target cell type<br/>control cells"] --> P["PhytoPert"]
    S["Other cell types<br/>matched treated and control cells"] --> P
    P --> E["Change in mean expression"]
    P --> D["Change in fraction expressing"]
```

The checkpoint contains 100,820 parameters and uses 3,597 Arabidopsis genes in a fixed order. The 2,050-gene primary scoring panel is a subset of this vocabulary. Both the command-line and Python examples run on CPU.

### Quick start

```bash
git clone https://github.com/Qiu-Shizheng/PhytoPert.git
cd PhytoPert
python -m pip install -e .
python examples/predict_real.py --output real_predictions
```

This command writes four per-gene CSV files, four prediction archives and a verification report in `real_predictions/`. Each CSV contains predicted changes for one target cell type. `verification.json` records the comparison against the bundled model outputs.

| Root experiment | Target cell types | Original counts and annotations |
|---|---|---|
| Epidermal BRI1 restoration | Atrichoblast, columella | [GSE212230](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212230) |
| Root hypoxia | Atrichoblast, columella | [GSE308672](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308672) |

The [worked examples](examples/data/README.md) identify the measured cell types for each prediction and show how to read out a gene. To use your own raw counts, see the [user guide](docs/user-guide.md) and the [preprocessing example](examples/predict.py).

### Python inference

```python
from phytopert import PhytoPert

model = PhytoPert.from_pretrained("checkpoints/arabidopsis")
response, components = model.predict(
    query_control=query_control,       # [batch, genes, 2]
    support_control=support_control,   # [batch, supports, genes, 2]
    support_effect=support_effect,     # treated minus control
    available=available,               # boolean [batch, supports, genes]
    support_cov=support_cov,           # [batch, supports, supports, genes, 2]
    return_components=True,
)
```

Use `summarize_counts` and `build_episode` to prepare these arrays from raw counts. The [user guide](docs/user-guide.md) explains normalization, gene matching, biological replicates and shared controls.

### Command-line prediction

```bash
phytopert-predict \
  --checkpoint checkpoints/arabidopsis \
  --input examples/data/hypoxia_1_inputs.npz \
  --output prediction_cli.npz
```

The output includes ordered gene identifiers, two-channel responses, an availability mask and additive components. Use `--device cuda:0` with a CUDA-enabled PyTorch installation for GPU inference.

### Architecture

Two response operators use complementary gene representations. One learns gene embeddings and the other encodes biological descriptors. Each combines the measured mean support response with gene, functional-program and cell-context corrections. Functional modules pool and redistribute information through 12 fixed Gene Ontology gene sets. Both operators constrain the predicted treated state to feasible ranges before equal averaging.

The model uses control states and measured support responses. Its supported task is conditional prediction of population-level perturbation responses. See the [model card](docs/model-card.md) for training data, evaluation scope and interpretation.

### Repository contents

| Location | Contents |
|---|---|
| `phytopert/` | Portable model, count summarization and command-line interface |
| `checkpoints/arabidopsis/` | Numeric weights, gene vocabulary, configuration and checksums |
| `examples/predict_real.py` | Four verified real-study predictions and per-gene CSV outputs |
| `examples/data/` | Aggregate study inputs, reference predictions and provenance |
| `examples/predict.py` | Synthetic counts illustrating preprocessing |
| `tests/` | Input, covariance, output and checkpoint-integrity tests |
| `docs/` | User guide, architecture, model card and export validation |

### Verify your installation

```bash
python -m unittest discover -s tests -v
```

Export validation compares the released model against saved study predictions. Details are recorded in [validation.json](docs/validation.json).

### Citation and licence

Please cite this software repository and identify the release used in your analysis. A software citation is provided in [CITATION.cff](CITATION.cff). Code and model weights are distributed under the [MIT licence](LICENSE). Original expression datasets remain available from their study repositories and retain their respective terms.

For questions about the interface or reproducible examples, open a [GitHub issue](https://github.com/Qiu-Shizheng/PhytoPert/issues).
