"""GMT pathway over-representation analysis against full measured background + STRING URL helper."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import quote
import pandas as pd
from scipy.stats import fisher_exact

from omniprotea.differential import benjamini_hochberg


def load_gmt(gmt_path: str | Path) -> Dict[str, Set[str]]:
    """Load standard MSigDB/Reactome .gmt pathway file."""
    path = Path(gmt_path)
    if not path.exists():
        raise FileNotFoundError(f"Pathway GMT file not found: {path}")
    gene_sets: Dict[str, Set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        name = parts[0].strip()
        genes = {g.strip() for g in parts[2:] if g.strip()}
        if genes:
            gene_sets[name] = genes
    return gene_sets


_ORA_COLUMNS = [
    "pathway", "overlap_count", "pathway_in_bg", "query_size", "background_size", "pvalue", "genes", "fdr", "significant",
]


def run_ora(
    query_genes: Set[str],
    background_genes: Set[str],
    gene_sets: Dict[str, Set[str]],
    min_gene_set_size: int = 3,
    fdr_threshold: float = 0.10,
) -> pd.DataFrame:
    """Run one-sided Fisher's exact test over-representation analysis with BH-FDR."""
    bg = set(background_genes)
    q = set(query_genes) & bg
    n_bg = len(bg)
    if n_bg == 0 or len(q) == 0:
        return pd.DataFrame(columns=_ORA_COLUMNS)

    rows = []
    for pw_name, pw_genes in gene_sets.items():
        pw_in_bg = pw_genes & bg
        if len(pw_in_bg) < min_gene_set_size:
            continue
        overlap = q & pw_in_bg
        a = len(overlap)
        b = len(q) - a
        c = len(pw_in_bg) - a
        d = n_bg - a - b - c
        _, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({
            "pathway": pw_name,
            "overlap_count": a,
            "pathway_in_bg": len(pw_in_bg),
            "query_size": len(q),
            "background_size": n_bg,
            "pvalue": float(pval),
            "genes": ",".join(sorted(overlap)),
        })

    if not rows:
        return pd.DataFrame(columns=_ORA_COLUMNS)

    res = pd.DataFrame(rows)
    res["fdr"] = benjamini_hochberg(res["pvalue"].to_numpy())
    res["significant"] = res["fdr"] <= fdr_threshold
    return res.sort_values(["fdr", "pvalue", "pathway"], kind="mergesort").reset_index(drop=True)[_ORA_COLUMNS]


def build_string_url(genes: List[str], species: int = 9606, max_genes: int = 50) -> str:
    """Build a STRING-db network page URL for the first `max_genes` human gene symbols.

    STRING separates identifiers with a carriage return (``%0d``). Each symbol is percent-encoded on its
    own and the separators are added afterwards - encoding the joined string would turn ``%0d`` into ``%250d``.
    """
    identifiers = "%0d".join(quote(str(g), safe="") for g in genes[:max_genes])
    return f"https://string-db.org/cgi/network?identifiers={identifiers}&species={species}"
