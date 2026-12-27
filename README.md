# PhytoPert

**Predicting transcriptional responses to perturbation across plant cell types and species**

[User guide](docs/user-guide.md) · [Model card](docs/model-card.md) · [Architecture](docs/architecture.md) · [Download](https://github.com/Qiu-Shizheng/PhytoPert/releases/latest)

PhytoPert predicts how an unmeasured plant cell type responds to a treatment. It uses untreated cells of the target type and paired control and treated cells from other types exposed to the same treatment. For each gene it predicts two quantities: the change in mean log-normalised expression and the change in the fraction of cells expressing the gene.

The checkpoint was trained on 404,473 *Arabidopsis thaliana* cell and nuclear profiles. To apply it to another species, map that species’ genes to the Arabidopsis vocabulary and supply response measurements from the receiving species. One-to-one orthologues give gene-level predictions. Summing raw counts across copies with a shared Arabidopsis counterpart gives a family-level prediction. The same checkpoint supports both analyses.

![Two response operators use measured responses and untreated cell states to predict expression and detection changes in a target population.](docs/assets/architecture.svg)

## Run a real experiment

Clone the repository and install the examples. The weights and example inputs are included. Both examples run on CPU.

```bash
git clone https://github.com/Qiu-Shizheng/PhytoPert.git
cd PhytoPert
python -m pip install -e '.[examples]'
```

| Example | What it answers | Command |
|---|---|---|
| [Arabidopsis receptor restoration and hypoxia](examples/data/README.md) | Which genes respond in a cell type for which only control cells are available? | `python examples/predict_real.py --output real_predictions` |
| [Salt and abscisic acid in hexaploid Camelina](examples/camelina/README.md) | With measurements from the same three cell types, how well does the model distinguish responses in the other four? | `python examples/camelina/reproduce.py --out camelina_results --verify` |

The Arabidopsis example writes per-gene predictions and checks them against four reference outputs. The Camelina example evaluates all 35 choices of three measured types, swaps the untreated target identities and repeats the analysis in both biological replicate directions. It reports signed recovery at ranks 10, 50 and 100 for 1,864 gene families.

## Predict from your own data

Start with raw counts for the target control and the measured populations. Use `summarize_counts` for Arabidopsis data or `summarize_mapped_counts` with a native-to-Arabidopsis gene map for another species. The [user guide](docs/user-guide.md) covers library normalisation, missing genes, gene duplication and shared controls. [A runnable example](examples/predict.py) illustrates how to assemble the inputs.

```python
from phytopert import PhytoPert

model = PhytoPert.from_pretrained("checkpoints/arabidopsis")
response, components = model.predict(
    query_control=query_control,
    support_control=support_control,
    support_effect=support_effect,
    available=available,
    support_cov=support_cov,
    return_components=True,
)
```

For a prepared input archive, run the command-line equivalent:

```bash
phytopert-predict --checkpoint checkpoints/arabidopsis \
  --input examples/data/hypoxia_1_inputs.npz --output prediction.npz
```

The [architecture guide](docs/architecture.md) describes the gene, functional-program and cell-context contributions. The [model card](docs/model-card.md) lists the training studies, the six species used for transfer evaluation and the interpretation of family predictions.

## Citation and licence

Use [the software citation](CITATION.cff) and report the model version. The [MIT licence](LICENSE) covers the code and checkpoint. The example guides identify the public studies that supplied the data and the source of the comparison embeddings. To check your installation, run `python -m unittest discover -s tests -v`.
