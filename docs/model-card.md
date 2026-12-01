# PhytoPert model card

## Intended use

PhytoPert estimates the response of an untreated target cell type from paired control and treated measurements in other cell types exposed to the same perturbation. For each gene, the model predicts the change in mean log-normalised expression and in the fraction of cells expressing the gene. These predictions can be used to rank genes for follow-up in a target population.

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

Comparisons included scGen, scVIDR, scPRAM, State, CellFlow, scPlantLLM, UCE, and statistical and machine-learning models. The scPlantLLM and UCE comparisons used frozen representations with fixed or kernel-based prediction rules. State was trained on the study collection. PhytoPert used 3,597 input genes. All methods were scored on the same 2,050 genes.
