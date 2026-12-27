"""Raw-count summaries and shared-endpoint sampling covariance."""
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class CellSummary:
    mean: np.ndarray
    variance_of_mean: np.ndarray
    measured: np.ndarray
    n_cells: int
    endpoint_id: str


def _read_counts(counts, names, endpoint_id):
    if not isinstance(endpoint_id, str) or not endpoint_id.strip():
        raise ValueError("A nonempty endpoint_id is required")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate gene identifiers: resolve them before summarization")
    x = sparse.csr_matrix(counts, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != len(names) or x.shape[0] < 2:
        raise ValueError("Expected at least two cells and one column per gene identifier")
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.equal(x.data, np.floor(x.data)).all():
        raise ValueError("Input must contain finite, nonnegative raw integer counts")
    x.sum_duplicates()
    x.eliminate_zeros()
    total = np.asarray(x.sum(1)).ravel()
    if (total <= 0).any():
        raise ValueError("Remove empty cells before summarization")
    return x, total


def _moments(x, library_size):
    logx = x.multiply((10000 / library_size)[:, None]).tocsr()
    logx.data = np.log1p(logx.data)
    mu = np.asarray(logx.mean(0)).ravel()
    second = np.asarray(logx.power(2).mean(0)).ravel()
    detect = np.asarray((x > 0).mean(0)).ravel()
    # Unbiased sample variance divided by the number of cells.
    variance = np.stack((np.maximum(0, second - mu**2), detect * (1-detect)), -1) / (x.shape[0]-1)
    return np.stack((mu, detect), -1), variance


def summarize_counts(counts, gene_names, model_genes, endpoint_id):
    """Summarize raw cell-by-gene counts for one biological endpoint.

    Normalize each cell over ALL provided genes before selecting model genes.
    Supply the full measured transcriptome and one cell population, condition
    and biological replicate per endpoint. Reuse the endpoint ID only for the
    exact same sampled cells. At least two cells are needed for sample variance.
    """
    names = list(gene_names)
    x, total = _read_counts(counts, names, endpoint_id)
    stats, variance = _moments(x, total)
    idx = {gene: i for i, gene in enumerate(names)}
    model_genes = list(model_genes)
    measured = np.array([gene in idx for gene in model_genes], dtype=bool)
    positions = [idx[gene] for gene in model_genes if gene in idx]
    mean = np.zeros((len(model_genes), 2), dtype=np.float32)
    var = np.zeros_like(mean)
    mean[measured] = stats[positions]
    var[measured] = variance[positions]
    return CellSummary(mean, var, measured, x.shape[0], endpoint_id)


def summarize_mapped_counts(counts, gene_names, model_genes, gene_map, endpoint_id):
    """Summarize raw native counts on the ordered Arabidopsis model vocabulary.

    gene_map maps a native gene identifier to one Arabidopsis gene identifier.
    Supply a dictionary or an iterable of (native, Arabidopsis) identifier pairs.
    Use one-to-one orthologues for individual-gene prediction. To predict a gene
    family, map its native copies to the same Arabidopsis identifier. Only copies
    present in gene_names contribute. An anchor with a measured copy has a true
    mask even if every cell has zero counts. Other anchors have a false mask.

    Counts from family members are summed within each cell before log1p. Library
    sizes include all native columns. Detection is the fraction of cells with
    any counted family member. Returns the same CellSummary as summarize_counts.
    """
    names, anchors = list(gene_names), list(model_genes)
    if not anchors or any(not isinstance(g, str) or not g.strip() for g in names + anchors):
        raise ValueError("Provide nonempty gene identifiers and a nonempty model vocabulary")
    if len(anchors) != len(set(anchors)):
        raise ValueError("Duplicate model gene identifiers")
    x, total = _read_counts(counts, names, endpoint_id)
    assignments = {}
    pairs = gene_map.items() if isinstance(gene_map, Mapping) else gene_map
    for pair in pairs:
        if isinstance(pair, (str, bytes)):
            raise ValueError("Each gene mapping must be a (native, Arabidopsis) pair")
        try:
            native, anchor = pair
        except (TypeError, ValueError) as exc:
            raise ValueError("Each gene mapping must be a (native, Arabidopsis) pair") from exc
        if not all(isinstance(g, str) and g.strip() for g in (native, anchor)):
            raise ValueError("Gene mappings require nonempty native and Arabidopsis identifiers")
        if native in assignments and assignments[native] != anchor:
            raise ValueError(f"Ambiguous mapping for native gene {native!r}")
        assignments[native] = anchor
    anchor_indices = {gene: i for i, gene in enumerate(anchors)}
    rows, cols = [], []
    for i, gene in enumerate(names):
        anchor = assignments.get(gene)
        if anchor in anchor_indices:
            rows.append(i)
            cols.append(anchor_indices[anchor])
    membership = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names), len(anchors)))
    mean, var = _moments(x @ membership, total)
    measured = np.zeros(len(anchors), dtype=bool)
    measured[cols] = True
    return CellSummary(mean.astype(np.float32), var.astype(np.float32), measured, x.shape[0], endpoint_id)


def build_episode(query_control, support_controls, support_treated):
    """Build a batch of one, accounting for exactly reused support endpoints.

    Different endpoint IDs denote disjoint sampled cells. Partially overlapping
    samples require a user-supplied covariance tensor via the low-level API.
    All support pairs must represent the same intervention and matched contexts.
    """
    controls, treated = list(support_controls), list(support_treated)
    if not controls or len(controls) != len(treated):
        raise ValueError("Provide one control and one treated endpoint per support")
    seen = {}
    for endpoint in controls + treated:
        if endpoint.mean.shape != query_control.mean.shape:
            raise ValueError("Summaries must share the complete ordered model vocabulary")
        previous = seen.get(endpoint.endpoint_id)
        if previous is not None:
            if previous.n_cells != endpoint.n_cells or any(not np.array_equal(getattr(previous, k), getattr(endpoint, k)) for k in ("mean", "variance_of_mean", "measured")):
                raise ValueError("The same endpoint_id refers to different sampled cells")
        seen[endpoint.endpoint_id] = endpoint
    if query_control.endpoint_id in seen:
        raise ValueError("Query controls must be separate from support endpoints")
    terms = []
    for c, t in zip(controls, treated):
        if c.endpoint_id == t.endpoint_id:
            raise ValueError("Control and treated endpoints must be distinct")
        terms.append({c.endpoint_id: -1, t.endpoint_id: 1})
    k, g = len(controls), len(query_control.mean)
    covariance = np.zeros((1, k, k, g, 2), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            for endpoint in terms[i].keys() & terms[j].keys():
                covariance[0, i, j] += terms[i][endpoint] * terms[j][endpoint] * seen[endpoint].variance_of_mean
    return dict(query_control=query_control.mean[None],
                support_control=np.stack([c.mean for c in controls])[None],
                support_effect=np.stack([t.mean-c.mean for c,t in zip(controls,treated)])[None],
                available=np.stack([query_control.measured & c.measured & t.measured for c,t in zip(controls,treated)])[None],
                support_cov=covariance)
