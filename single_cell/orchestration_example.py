"""Run single cell analysis and produce publication-quality figures."""

import decoupler as dc  # type: ignore
import pandas as pd  # type: ignore
import scanpy as sc  # type: ignore
from config import EmbeddingConfig
from scutils import SCUtils

# Define marker genes. These are used for both dotplot visualizations and for
# automated annotation via decoupler's ULM.
marker_genes = {
    "Notochord": [
        "NOTO",
        "FOXA2",
        "KRT8",
        "KRT18",
        "KRT19",
        "CD24",
        "COL2A1",
        "SHH",
        "CHRD",
        "WNT5A",
        "SPON1",
        "NFAT5",
    ],
    "NC": ["SNAI2", "MSX1", "MSX2", "TWIST1", "SOX9", "PAX3", "ETS1", "ZEB2", "ID3"],
    "Neural": ["SOX3", "NKX6-1", "IRX3", "MNX1", "FABP7", "NES", "SOX2"],
    "Preneural": ["ZIC2", "ZIC3", "NKX1-2", "RFX3", "FGF17", "ZIC5", "CA2", "SOX11"],
    "NMP": [
        "TBXT",
        "CDX2",
        "CDX1",
        "NEFM",
        "NEFL",
        "LEF1",
        "BAMBI",
        "SPRY2",
        "CXCR4",
        "ITGA6",
        "SP5",
        "AXIN2",
    ],
    "PXM": [
        "TBX6",
        "HES7",
        "DLL3",
        "LFNG",
        "TCF15",
        "MESP2",
        "MEOX1",
        "RIPPLY2",
        "MESP1",
        "RIPPLY1",
        "DLL1",
        "FOXC1",
        "FOXC2",
    ],
    "LPM": ["APLNR", "HAND1", "BMP4", "PDGFRA", "FOXC2", "GATA6", "ID1", "ID2"],
    "Endo": [
        "SOX17",
        "CLDN6",
        "MIXL1",
        "CER1",
        "GATA6",
    ],
}

# Updated single markers for UMAP panels
celltype_marker_for_umap = {
    "Notochord": "KRT19",
    "NC": "MSX1",
    "Neural": "SOX3",
    "Preneural": "ZIC2",
    "NMP": "CDX2",
    "PXM": "HES7",
    "LPM": "APLNR",
    "Endo": "SOX17",
}

genes_to_plot = [gene for genes in marker_genes.values() for gene in genes]

# Set up net for enrichment scores
net = pd.DataFrame(
    [
        (cell_type, gene, 1.0)
        for cell_type, genes in marker_genes.items()
        for gene in genes
    ],
    columns=["source", "target", "weight"],
)

# Set run name and embedding params / config handler
embedding_config = EmbeddingConfig(
    name="standard_harmony_fa",
    pipeline="standard",
    target_sum=1e4,
    harmony_key="condition",
    n_pcs=30,
    n_neighbors=15,
    force_directed="fa",
)

# # Example of a more involved config below
# embedding_config = EmbeddingConfig(
#     name="standard_harmony_fa",
#     pipeline="standard",
#     target_sum=1e4,
#     harmony_key="condition",
#     n_pcs=30,
#     n_neighbors=15,
#     umap_min_dist=0.5,
#     force_directed="fa",
#     regress_out=["pct_counts_mt", "total_counts"],
#     hvg_kwargs={"flavor": "seurat_v3", "batch_key": "condition"},
#     n_top_genes=3000,
#     scale=True,
# )

# Load data. Works with .h5ad and .h5ad.gz.
adata = SCUtils.load_h5ad("../data/GSE224404_posterior_neuruloid_data_file.h5ad")

# The adata already has a doublets column present, so this is
# just to ensure they're filtered.
adata = SCUtils.filter_obs_doublets(adata)

# We use a utility to remap a column to something more human friendly. In the
# neuruloid dataset, timepoints were labeled as 0, 1, and 2, so we define a
# dictionary to make things more explicit. We'll define colors while we are
# here.
CONDITION_MAP = {
    0: "0 h",
    1: "24 h",
    2: "48 h",
}

CONDITION_COLORS = {
    "0 h": "#0281c1",
    "24 h": "#f19b5a",
    "48 h": "#75b088",
}

adata = SCUtils.map_categorical_column(
    adata,
    source_col="sample",
    mapping=CONDITION_MAP,
    destination_col="condition",
)

# Instantiate the toolkit. Config.name drives the output subdirectory:
# results/standard_harmony_fa/
sc_utils = SCUtils(output_dir="results", config=embedding_config)

# Run the embedding pipeline. All algorithm parameters come from the config.
sc_utils.processor.generate_embeddings(
    adata,
    config=embedding_config,
    out_h5ad="neuruloids_processed.h5ad",
)

# Run decoupleR once on the normalized + log-transformed layer
dc.mt.ulm(
    adata,
    net=net,
    tmin=2,
    layer="log1p",
    raw=False,
)

# Per-condition UMAP. Notice I use basis="X_draw_graph_fa". The function
# defaults to "X_umap" if you don't pass basis.
sc_utils.viz.plot_embedding(
    adata=adata,
    color="condition",
    filename="umap_by_condition",
    color_map=CONDITION_COLORS,
    basis="X_draw_graph_fa",
)

# Multi-gene expression panel
sc_utils.viz.plot_multi_gene_umap_panel(
    adata=adata,
    genes=genes_to_plot,
    filename="umap_marker_panel",
    ncols=8,
    basis="X_draw_graph_fa",
)

# Run marker gene analysis and automated annotation across a variety of
# clustering resolutions
resolutions = [0.25, 0.5, 1.0, 1.5]
for resolution in resolutions:
    leiden_key = f"leiden_{resolution}"

    sc_utils.processor.cluster(adata, resolution=resolution)

    sc_utils.viz.plot_embedding(
        adata,
        color=leiden_key,
        filename=f"umap_{leiden_key}",
        basis="X_draw_graph_fa",
    )

    # Plot marker gene dotplot
    sc_utils.viz.plot_marker_dotplot(
        adata=adata,
        groupby=leiden_key,
        filename=f"dotplot_{leiden_key}_markers",
        expression_layer="log1p",
        marker_groups=marker_genes,
        group_cmap="tab20c",
    )

    # Plot rank gene dotplot
    sc.tl.rank_genes_groups(
        adata,
        groupby=leiden_key,
        method="wilcoxon",
        key_added=f"rank_genes_{leiden_key}",
        layer="log1p",
        use_raw=False,
    )
    sc_utils.viz.plot_rank_genes_dotplot(
        adata,
        groupby=leiden_key,
        rank_key=f"rank_genes_{leiden_key}",
        filename=f"dotplot_{leiden_key}_ranked",
        n_genes_per_group=5,
        expression_layer="log1p",
        group_cmap="tab20c",
        cmap="Reds",
    )

    # Automatically assign cluster labels based on mean enrichment score from
    # decoupler
    cluster_means, cluster_labels, score = sc_utils.processor.auto_annotate_from_scores(
        adata,
        leiden_key=leiden_key,
    )

    # 4-panel UMAPs: enrichment score + auto label + Leiden cluster + marker
    # gene
    sc_utils.viz.plot_ct_score_umap_panels(
        adata,
        cluster_means=cluster_means,
        leiden_key=leiden_key,
        celltype_marker_for_umap=celltype_marker_for_umap,
        basis="X_draw_graph_fa",
        filename=f"{leiden_key}_4_panel_umap",
    )

    # Plot enrichment score across clusters via violin plot
    sc_utils.viz.plot_annotation_violins(
        score,
        leiden_key=leiden_key,
        score_keys=list(cluster_means.columns),
        filename=f"{leiden_key}_auto_annotation_violin",
    )
