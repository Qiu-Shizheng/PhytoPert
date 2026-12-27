# Predicting cell-type-specific responses in Camelina

This example transfers the Arabidopsis PhytoPert checkpoint to the hexaploid oilseed *Camelina sativa*. It uses aggregate root cell profiles from the [salt and abscisic-acid experiment, GEO GSE268881](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268881). In each prediction, treated and control cells from three types supply the measured response. The other four types supply untreated profiles. The model predicts the treatment effect on gene-family expression for each of those four types.

## Run the example

From the repository root, install the example dependencies and run:

```sh
python -m pip install -e '.[examples]'
python examples/camelina/reproduce.py --out camelina_results --verify
```

The calculation runs on a CPU with the checkpoint and inputs in this repository. The verification compares all 208 direction-level summaries with [the reference table](expected_scores.tsv). Use `--threads 4` to change the number of inference threads or `--keep-predictions` to retain the per-family arrays. The default output consists of the following tables:

| File | Contents |
|---|---|
| `support_sets.tsv` | The three measured types and four held-out types in each of the 35 sets |
| `scores_by_direction.tsv` | Scores for each treatment, replicate direction, control reference, response definition and method |
| `scores_by_support_set.tsv.gz` | Scores averaged across the four held-out types in each set |
| `scores_by_target.tsv.gz` | Scores for each individual target within each set |

## What the scores mean

For each of two biological replicates, the opposite replicate supplies the three support populations. All four targets use identical support observations. The example compares correctly assigned untreated target profiles with all nine permutations in which every target receives another type's profile. Responses are evaluated both before and after subtracting the mean across the four targets. Signed top-*k* recovery is the fraction of the observed top *k* families also ranked in the predicted top *k* with the same direction of change.

In the table below, the observed target control excludes the 32 cells used as model input. Values give signed top-100 recovery of cell-type-dependent family responses, averaged over all 35 support sets for each target replicate.

| Treatment | Target replicate | Correct target | Exchanged targets |
|---|---|---:|---:|
| Sodium chloride, 100 mM | R1 | 30.9% | 7.5% |
| Sodium chloride, 100 mM | R2 | 19.2% | 7.1% |
| Abscisic acid, 5 µM | R1 | 14.9% | 8.0% |
| Abscisic acid, 5 µM | R2 | 6.8% | 7.9% |

## Inputs and comparisons

The family panel assigns related Camelina gene copies to their Arabidopsis counterparts. Of 3,597 checkpoint coordinates, 3,203 families have measured inputs and 1,864 enter scoring. Each sampled population contains 32 cells. `model/matched_population_inputs.npz` holds the expression and detection summaries, sampling variances, family positions, observed population responses and public GEO sample accessions. `model/target_controls.tsv` gives the numbers of cells available for the independent control reference.

Five encoder comparisons start from frozen, untreated population embeddings in `encoders/inputs.npz`: scPlantLLM, UCE, scAraFM, scPlantAnnotate and TranscriptFormer (Metazoa checkpoint). Each comparison fits an affine readout to the same three measured populations. Encoder dimensions and input hashes are listed in [embedding_provenance.json](encoders/embedding_provenance.json). The score tables also include RNA-similarity weighting, the support mean, PhytoPert without its context correction, and diagnostic variants that separate the target-specific output bounds from its inferred response. All comparisons rank the same 1,864 families.
