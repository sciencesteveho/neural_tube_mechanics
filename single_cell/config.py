"""Configuration objects for single-cell analysis pipelines."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional


@dataclass
class EmbeddingConfig:
    """Configuration for the embedding pipeline.

    Captures every parameter that defines a preprocessing + embedding run.
    Serializable (to dict/JSON) so the exact recipe can be stored alongside the
    resulting AnnData in `adata.uns`.

    Attributes:
      name: Human-readable identifier used as the output subdirectory
      pipeline: Normalization strategy
      harmony_key: obs column for Harmony batch correction (None to skip)
      force_directed: Force-directed layout algorithm ("fa" or "fr"), or None to
        skip
      n_top_genes: Number of HVGs to select
      n_pcs: Number of PCA components
      n_neighbors: k for the kNN graph
      umap_min_dist: Minimum distance for UMAP
      target_sum: Normalization target sum per cell (standard pipeline)
      scale: Whether to z-score scale prior to PCA (standard pipeline)
      exclude_highly_expressed: Exclude highly expressed genes during
        normalization (standard pipeline)
      max_fraction: Max fraction for highly expressed gene exclusion (standard
        pipeline)
      regress_out: obs column name(s) to regress from the expression matrix
        prior to PCA (e.g. ["pct_counts_mt"]). None to skip
      hvg_kwargs: Extra kwargs for sc.pp.highly_variable_genes (standard
        pipeline)
      pearson_residuals_kwargs: Extra kwargs for
        sc.experimental.pp.recipe_pearson_residuals
    """

    # Identity
    name: str

    # Strategy
    pipeline: Literal["standard", "pearson_residuals"] = "standard"
    harmony_key: Optional[str] = None
    force_directed: Optional[Literal["fa", "fr"]] = None

    # Params
    n_top_genes: Optional[int] = None
    n_pcs: int = 30
    n_neighbors: int = 15
    umap_min_dist: float = 0.5
    target_sum: float = 1e4
    scale: bool = False
    exclude_highly_expressed: bool = True
    max_fraction: float = 0.03
    regress_out: Optional[list[str]] = None

    # Passthrough kwargs
    hvg_kwargs: Optional[Dict[str, Any]] = field(default=None, repr=False)
    pearson_residuals_kwargs: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict suitable for JSON or adata.uns storage"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EmbeddingConfig:
        """Reconstruct from a dict (e.g. from adata.uns)

        Args:
            data: Dictionary of config parameters
        """
        return cls(**data)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string

        Args:
            indent: JSON indentation level
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> EmbeddingConfig:
        """Reconstruct from a JSON string

        Args:
            raw: JSON string of config parameters
        """
        return cls.from_dict(json.loads(raw))
