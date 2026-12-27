# PhytoPert model card

## Intended use

PhytoPert estimates how a target cell type responds to treatment using its untreated profile and paired control and treated measurements from other cell types exposed to the same perturbation. For each gene, the model predicts the change in mean log-normalised expression and in the fraction of cells expressing the gene. These predictions can be used to rank genes for follow-up in a target population.

The [checkpoint](../checkpoints/arabidopsis/) uses 3,597 Arabidopsis genes and contains 100,820 parameters across two response operators. Inference runs on CPU or GPU.

## Training collection

| Study | Biological setting | Included profiles |
|---|---|---:|
| [GSE198394](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE198394) | Root-tip complete MS medium dilution, 0.5× versus 1× | 53,929 |
| [GSE212230](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212230) | Root brassinosteroid signalling | 115,084 |
| [GSE241573](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE241573) | Root auxin response | 5,587 |
| [GSE268881](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268881) | Root ABA and salt responses | 46,943 |
| [GSE273033](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273033) | Leaf drought response | 49,680 |
| [GSE290214](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290214) | Rosette drought, training augmentation | 133,250 |

The six studies supplied 404,473 Arabidopsis cell and nucleus profiles and 317 eligible response units. The public checkpoint was trained on the combined collection. For study-level comparisons, each model fit excluded the study being scored. GSE212230 and GSE268881 were used to calibrate the final branch weights.

## Evaluated settings

The tasks cover responses within a cell type, differences between treatments within a cell type, and differences between cell types receiving the same treatment. The sampling analysis used all available support cells, 48 per support cell type per condition, or 48 per condition shared among support cell types. It weighted the four studies and the five support-set sizes (one to five cell types) equally.

The root applications used three support cell types. The BRI1 application evaluated an epidermal receptor-restoration contrast in GSE212230. The hypoxia application used root nuclei exposed to 4% oxygen for four hours. [Hypoxia study, GSE308672](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308672)

| Application | Response MSE ↓ | Response Pearson r ↑ | Top-100 response-gene recovery ↑ |
|---|---:|---:|---:|
| BRI1 restoration | 0.05600 | 0.313 | 28.9% |
| Hypoxia | 0.01685 | 0.542 | 37.5% |

Top-100 recovery is the fraction of the 100 genes with the largest observed absolute expression changes that appear among the model’s 100 highest-ranked genes. Candidate genes are ranked separately for each target cell type.

## Transfer to other species

The frozen checkpoint was evaluated in 199,947 root cells from six species absent from training. Each prediction used control cells of the target type and measured responses from the receiving species under the same treatment.

| Species | Comparison | Features evaluated |
|---|---|---|
| *Eutrema salsugineum*, *Sisymbrium irio*, *Schrenkiella parvula* | Abscisic acid and salt, [GSE268881](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268881) | One-to-one orthologues |
| *Camelina sativa* | Abscisic acid and salt, [GSE268881](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268881) | Families anchored to an Arabidopsis counterpart |
| *Oryza sativa* | Soil versus gel, [GSE251706](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE251706) | One-to-one orthologues and anchored families |
| *Zea mays* | Heat, [CRA015077](https://ngdc.cncb.ac.cn/gsa/browse/CRA015077) | One-to-one orthologues and anchored families |

The four species in the multispecies atlas belong to the same study as the Arabidopsis ABA and salt training data. Rice and maize came from separate studies. In the six external cohorts the model had the highest correlation with measured responses to individual treatments among the methods evaluated.

A family prediction describes the aggregate response of the mapped copies. Individual copies may change in opposite directions. In Camelina, 1,864 families could be evaluated, compared with 32 one-to-one orthologues. The [worked example](../examples/camelina/README.md) tests whether the untreated target profile helps distinguish family responses when the same three support types are used for each target.
