# Real plant perturbation examples

These files contain aggregate inputs from two public *Arabidopsis thaliana* root studies. Each input holds one query control state and three measured support responses to the same intervention. All arrays follow the 3,597-gene order in the released checkpoint.

| Input archive | Target cell type | Cell types with paired control and treated measurements |
|---|---|---|
| `rescue_1_inputs.npz` | Atrichoblast | Columella, trichoblast, xylem |
| `rescue_2_inputs.npz` | Columella | Lateral root cap, trichoblast, pericycle |
| `hypoxia_1_inputs.npz` | Atrichoblast | Pericycle, xylem, trichoblast |
| `hypoxia_2_inputs.npz` | Columella | Cortex, procambium, endodermis |

The restoration examples compare epidermal BRI1 receptor restoration with its receptor-deficient control. The hypoxia examples compare roots exposed to 4% oxygen for four hours with roots at 21% oxygen. Cite the original studies when reusing these data. [BRI1 restoration, GSE212230](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212230) · [Hypoxia, GSE308672](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308672)

`manifest.json` identifies the query and support cell types, sample labels, population sizes, array filenames and checksums.

## Contents

- `*_inputs.npz`: query control, support controls, support effects, gene-availability mask and sampling covariance.
- `*_reference.npz`: model predictions, ordered genes, evaluation-panel positions and additive components.
- `manifest.json`: biological metadata and file-integrity checks.

Run all four examples from the repository:

```bash
python examples/predict_real.py --output real_predictions
```

The script runs offline after installation, compares each prediction with its reference, and writes per-gene CSV files and NPZ predictions. Positive expression responses indicate increased mean log1p CP10k expression. Detection responses give the change in the fraction of cells expressing a gene.

## Read out one prediction

After running the examples, open `real_predictions/hypoxia_1_genes.csv`. This file describes the predicted change in atrichoblasts, the non-hair epidermal cells. The following snippet retrieves PHYTOGLOBIN 1 (PGB1).

```python
import csv

with open("real_predictions/hypoxia_1_genes.csv", newline="") as handle:
    pgb1 = next(row for row in csv.DictReader(handle) if row["gene"] == "AT2G16060")

print(pgb1["available"])
print(round(float(pgb1["expression_response"]), 3))
print(round(float(pgb1["detection_response"]), 3))
```

The checkpoint gives `True`, `0.332` and `0.168` for this example. These are model outputs for this particular set of three support cell types. The first change is measured in mean log1p(CP10k) units. The second corresponds to a predicted increase of 16.8 percentage points in the fraction of cells expressing PGB1. For a ranked gene list, keep available genes and rank the absolute expression responses. To restrict the list to the primary scoring panel, use the `primary_positions` array in the corresponding prediction archive.
