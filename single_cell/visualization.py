"""Visualization utilities for single-cell datasets."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # type: ignore
import scanpy as sc  # type: ignore
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.typing import ColorType
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # type: ignore
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram  # type: ignore


@dataclass
class _DotplotGenes:
    """Resolved gene list and optional marker group annotations."""

    valid_genes: List[str]
    group_labels: Optional[List[str]]
    group_positions: Optional[List[Tuple[int, int]]]


@dataclass
class _DotplotStats:
    """Per-group mean expression and fraction-expressing cells."""

    mean_exp: pd.DataFrame
    frac_exp: pd.DataFrame
    categories: List[str]


class SCVisualizer:
    """Visualization utilities for single-cell data.

    Example usage (standalone):
      >>> viz = SCVisualizer(output_dir="results/")
      >>> viz.plot_embedding(
      ...     adata,
      ...     color="condition",
      ...     filename="umap_condition",
      ... )
      >>> viz.plot_multi_gene_umap_panel(
      ...     adata,
      ...     genes=["FOXA2", "SOX10", "TBXT", "SOX2"],
      ...     filename="umap_marker_panel",
      ... )
      >>> viz.plot_marker_dotplot(
      ...     adata,
      ...     groupby="leiden_0.5",
      ...     marker_groups={
      ...         "FP": ["FOXA2", "SHH"],
      ...         "NC": ["SOX10", "TFAP2A"],
      ...     },
      ...     filename="dotplot_leiden_0.5",
      ... )
      >>> viz.plot_rank_genes_dotplot(
      ...     adata,
      ...     groupby="leiden_0.5",
      ...     rank_key="rank_genes_leiden_0.5",
      ...     n_genes_per_group=5,
      ...     filename="rank_dotplot_leiden_0.5",
      ... )

    Attributes:
      output_dir: Directory where all figures are written.
    """

    dpi: int = 450
    legend_w: float = 0.52
    size_legend_h: float = 0.40
    cbar_w: float = 0.38
    cbar_h: float = 0.065
    legend_inner_gap: float = 0.08
    bar_h: float = 0.035
    bar_gap: float = 0.020
    left_margin: float = 0.18
    bottom_margin: float = 0.18
    annotation_height: float = 0.34
    annotation_gap: float = 0.02

    def __init__(self, output_dir: Union[str, Path]) -> None:
        """Initialize the visualizer."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.expression_cmap = self.umap_expression_cmap()
        self.dotplot_cmap = self.pastelize_cmap("Blues", blend=0.35)

        logging.getLogger("matplotlib.category").setLevel(logging.WARNING + 1)

    def plot_embedding(
        self,
        adata,
        *,
        color: Union[str, List[str]],
        basis: str = "X_umap",
        filename: Optional[str] = None,
        figsize: Tuple[float, float] = (2, 2),
        color_map: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> None:
        """Save an embedding plot colored by any obs key.

        Args:
          adata: AnnData object with embedding computed.
          color: obs column(s) or gene symbol(s) to color by.
          basis: obsm key for the embedding (default "X_umap"; use
            "X_draw_graph_fa" for ForceAtlas2 force-directed layout)
          filename: Output filename under output_dir.
          figsize: Figure size in inches.
          color_map: Optional mapping from category name -> hex color for
            categorical obs columns.
          **kwargs: Forwarded to sc.pl.umap.
        """
        self._set_matplotlib_publication_parameters()

        if filename is None:
            label = color if isinstance(color, str) else "_".join(color)
            filename = f"umap_{label}.png"
        out = self.output_dir / filename

        colors = [color] if isinstance(color, str) else color
        use_custom_legend = len(colors) == 1 and self._is_categorical_obs(
            adata, colors[0]
        )

        if use_custom_legend:
            fig, (ax, ax_legend) = plt.subplots(
                1,
                2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [9, 1], "wspace": 0},
            )
            axes = [ax]
        else:
            fig, axes = plt.subplots(1, len(colors), figsize=figsize)
            axes = [axes] if len(colors) == 1 else list(axes)
            ax_legend = None

        for ax, col in zip(axes, colors):
            if color_map is not None and self._is_categorical_obs(adata, col):
                self._apply_color_map(adata, color_key=col, color_map=color_map)

            sc.pl.embedding(
                adata,
                basis=basis,
                color=col,
                ax=ax,
                title=None,
                size=2.0,
                show=False,
                frameon=True,
                legend_loc=(
                    None if self._is_categorical_obs(adata, col) else "right margin"
                ),
                **kwargs,
            )
            self._style_embedding_axes(ax)

        if use_custom_legend and ax_legend is not None:
            self._add_square_legend(
                adata=adata,
                ax_legend=ax_legend,
                color_key=colors[0],
                color_map=color_map,
            )

        fig.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[plot] UMAP ({color}) -> {out}")

    def plot_multi_gene_umap_panel(
        self,
        adata,
        genes: List[str],
        *,
        filename: str,
        basis: str = "X_umap",
        ncols: int = 4,
        panel_w: float = 1.75,
        panel_h: float = 1.75,
        cmap=None,
        expression_layer: str | None = "log1p",
        row_hspace: float = 0.22,
        cbar_height: str = "27.5%",
        cbar_width: str = "4%",
        cbar_pad: float = 0.02,
    ) -> None:
        """Save a multi-panel UMAP figure.

        Args:
          adata: AnnData object with UMAP embedding computed.
          genes: Gene names to plot.
          filename: Output filename under output_dir.
          ncols: Number of columns in the panel grid.
          panel_w: Width of each panel in inches.
          panel_h: Height of each panel in inches.
          cmap: Colormap for expression values.
          row_hspace: Vertical spacing between rows.
          cbar_height: Inset colorbar height as a percentage.
          cbar_width: Inset colorbar width as a percentage.
          cbar_pad: Padding between panel and colorbar.
        """
        self._set_matplotlib_publication_parameters()
        out = self.output_dir / filename

        cmap = cmap if cmap is not None else self.expression_cmap

        valid_genes = [g for g in genes if g in adata.var_names]
        if not valid_genes:
            logger.warning(f"[plot] No valid genes found for {filename}. Skipping.")
            return

        # Order panels by descending mean expression
        expr_df = sc.get.obs_df(adata, keys=valid_genes, layer=expression_layer)
        gene_means = expr_df.mean(axis=0)
        valid_genes = gene_means.sort_values(ascending=False).index.tolist()

        nrows = math.ceil(len(valid_genes) / ncols)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(panel_w * ncols, panel_h * nrows),
            squeeze=False,
        )

        for ax, gene in zip(axes.flat, valid_genes):
            sc.pl.embedding(
                adata,
                basis=basis,
                color=gene,
                ax=ax,
                show=False,
                frameon=False,
                size=8,
                color_map=cmap,
                vmin=0,
                colorbar_loc=None,
                layer=expression_layer,
            )

            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_title(gene)

            for spine in ax.spines.values():
                spine.set_visible(False)

            cax = inset_axes(
                ax,
                width=cbar_width,
                height=cbar_height,
                loc="center left",
                bbox_to_anchor=(1.02 + cbar_pad, 0.0, 1, 1),
                bbox_transform=ax.transAxes,
                borderpad=0,
            )

            cb = fig.colorbar(ax.collections[0], cax=cax)
            cb.ax.tick_params(length=1.5, pad=0.5)

        for ax in axes.flat[len(valid_genes) :]:
            ax.axis("off")

        fig.subplots_adjust(hspace=row_hspace, wspace=0.35)
        fig.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[plot] multi-gene UMAP panel -> {out}")

    def plot_marker_dotplot(
        self,
        adata,
        groupby: str,
        *,
        filename: str,
        genes: Optional[List[str]] = None,
        marker_groups: Optional[Dict[str, List[str]]] = None,
        standard_scale: str = "var",
        expression_layer: Optional[str] = "log1p",
        cell_w: float = 0.0675,
        cell_h: float = 0.0825,
        largest_dot: float = 4.5,
        size_exponent: float = 1.0,
        dot_edge_color: str = "0.5",
        dot_edge_lw: float = 0.1,
        cmap: Optional[Colormap | str] = None,
        group_cmap: str = "tab20c",
    ) -> None:
        """Save a dot plot of marker gene expression grouped by a categorical
        obs key.

        Provide either a `genes` list or a `marker_groups` dict. When
        `marker_groups` is provided it takes precedence and genes are drawn in
        group order. Group annotations are rendered as full-width rectangular
        bars above and below the plot instead of bracket headers.
        """
        self._set_matplotlib_publication_parameters()

        cmap = cmap if cmap is not None else self.dotplot_cmap
        out = self.output_dir / filename

        resolved = self._resolve_dotplot_genes(
            adata=adata, genes=genes, marker_groups=marker_groups
        )
        if not resolved.valid_genes:
            logger.warning(f"[plot] No valid genes for dotplot {filename}. Skipping.")
            return

        dendro_key = f"dendrogram_{groupby}"
        if dendro_key not in adata.uns:
            sc.tl.dendrogram(adata, groupby=groupby)

        categories_order = list(adata.uns[dendro_key]["categories_ordered"])
        categories_order = [str(c) for c in categories_order]

        stats = self._compute_dotplot_stats(
            adata=adata,
            groupby=groupby,
            valid_genes=resolved.valid_genes,
            standard_scale=standard_scale,
            expression_layer=expression_layer,
            categories_order=categories_order,
        )

        group_colors = self._get_group_colors(
            group_labels=resolved.group_labels, group_cmap=group_cmap
        )

        plot_width = len(resolved.valid_genes) * cell_w
        plot_height = len(stats.categories) * cell_h
        top_margin = 0.02
        gap_plot_to_legend = 0.10
        right_margin = gap_plot_to_legend + self.legend_w + 0.12
        top_annotation_block = 0.0
        bottom_annotation_block = 0.0

        if (
            resolved.group_labels is not None
            and resolved.group_positions is not None
            and group_colors is not None
        ):
            top_annotation_block = (
                self.bar_h + self.bar_gap + self.annotation_gap + self.annotation_height
            )
            bottom_annotation_block = self.bar_h + self.bar_gap

        fig_width = plot_width + self.left_margin + right_margin
        fig_height = (
            plot_height
            + top_margin
            + self.bottom_margin
            + top_annotation_block
            + bottom_annotation_block
        )
        fig = plt.figure(figsize=(fig_width, fig_height))

        scatter_y = self.bottom_margin + bottom_annotation_block
        scatter_ax = self._add_axes(
            fig=fig,
            fig_w=fig_width,
            fig_h=fig_height,
            x=self.left_margin,
            y=scatter_y,
            w=plot_width,
            h=plot_height,
        )
        scatter = self._draw_dotplot_scatter(
            ax=scatter_ax,
            stats=stats,
            valid_genes=resolved.valid_genes,
            cmap=cmap,
            largest_dot=largest_dot,
            size_exponent=size_exponent,
            dot_edge_color=dot_edge_color,
            dot_edge_lw=dot_edge_lw,
        )

        if (
            resolved.group_labels is not None
            and resolved.group_positions is not None
            and group_colors is not None
        ):
            bottom_bar_ax = self._add_axes(
                fig=fig,
                fig_w=fig_width,
                fig_h=fig_height,
                x=self.left_margin,
                y=self.bottom_margin,
                w=plot_width,
                h=self.bar_h,
            )
            self._draw_dotplot_group_bars(
                ax=bottom_bar_ax,
                group_positions=resolved.group_positions,
                group_colors=group_colors,
                xlim=(-0.5, len(resolved.valid_genes) - 0.5),
                bar_height=0.5,
            )

            top_bar_ax = self._add_axes(
                fig=fig,
                fig_w=fig_width,
                fig_h=fig_height,
                x=self.left_margin,
                y=scatter_y + plot_height + self.bar_gap,
                w=plot_width,
                h=self.bar_h,
            )
            self._draw_dotplot_group_bars(
                ax=top_bar_ax,
                group_positions=resolved.group_positions,
                group_colors=group_colors,
                xlim=(-0.5, len(resolved.valid_genes) - 0.5),
                bar_height=0.5,
            )

            header_ax = self._add_axes(
                fig=fig,
                fig_w=fig_width,
                fig_h=fig_height,
                x=self.left_margin,
                y=scatter_y
                + plot_height
                + self.bar_gap
                + self.bar_h
                + self.annotation_gap,
                w=plot_width,
                h=self.annotation_height,
            )
            self._draw_dotplot_group_headers(
                hax=header_ax,
                group_labels=resolved.group_labels,
                group_positions=resolved.group_positions,
                n_genes=len(resolved.valid_genes),
            )

        self._draw_dotplot_legends(
            fig=fig,
            scat=scatter,
            fig_w=fig_width,
            fig_h=fig_height,
            scatter_y=scatter_y,
            plot_h=plot_height,
            legend_left=self.left_margin + plot_width + gap_plot_to_legend,
            legend_w=self.legend_w,
            size_legend_h=self.size_legend_h,
            cbar_w=self.cbar_w,
            cbar_h=self.cbar_h,
            legend_inner_gap=self.legend_inner_gap,
            largest_dot=largest_dot,
            size_exponent=size_exponent,
            dot_edge_color=dot_edge_color,
            dot_edge_lw=dot_edge_lw,
        )

        plt.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        logger.info(f"[plot] dotplot -> {out}")

    def plot_rank_genes_dotplot(
        self,
        adata,
        *,
        groupby: str,
        rank_key: str,
        filename: str,
        n_genes_per_group: int = 5,
        expression_layer: str = "log1p",
        group_cmap: str = "tab20c",
        cmap="Reds",
        cell_w: float = 0.0675,
        cell_h: float = 0.0825,
        largest_dot: float = 4.5,
        size_exponent: float = 1.0,
        dot_edge_color: str = "black",
        dot_edge_lw: float = 0.1,
        dendro_frac: float = 0.125,
        header_rotation: int = 0,
    ) -> None:
        """Save a scaled mean expression ranked-genes dot plot with a right-side
        dendrogram.

        Args:
          adata: AnnData with rank_genes_groups and dendrogram results stored.
          groupby: Obs key used for clustering (e.g. "leiden_0.5").
          rank_key: Key in adata.uns for rank_genes_groups results.
          filename: Output filename under output_dir.
          n_genes_per_group: Number of top-ranked genes to show per cluster.
          expression_layer: Layer to use for expression values.
          group_cmap: Colormap name for cluster color bars.
          cmap: Colormap for dot fill (mean expression).
          cell_w: Width per gene slot in inches.
          cell_h: Height per cluster row in inches.
          largest_dot: Marker size for a cell with 100% fraction expressing.
          size_exponent: Exponent applied to fraction before scaling dot size.
          dot_edge_color: color of dot outlines.
          dot_edge_lw: Linewidth of dot outlines.
          dendro_frac: Relative size of dendrogram relative to dotplot
          header_rotation: `0` for upright, `90` vertical
        """
        self._set_matplotlib_publication_parameters()
        out = self.output_dir / filename

        dendro_key = f"dendrogram_{groupby}"
        if dendro_key not in adata.uns:
            sc.tl.dendrogram(adata, groupby=groupby)

        categories_order = list(adata.uns[dendro_key]["categories_ordered"])
        categories_order = [str(c) for c in categories_order]

        gene_slots, group_labels, group_positions = self._extract_rank_genes_grouped(
            adata=adata,
            rank_key=rank_key,
            groupby=groupby,
            n_genes_per_group=n_genes_per_group,
            categories_order=categories_order,
        )
        mean_mat, frac_mat = self._compute_rank_dotplot_stats(
            adata=adata,
            groupby=groupby,
            categories_order=categories_order,
            gene_slots=gene_slots,
            expression_layer=expression_layer,
        )

        n_groups = len(categories_order)
        n_slots = len(gene_slots)
        tab = plt.get_cmap(group_cmap)
        group_colors = [tab(i % 20) for i in range(len(group_labels))]

        plot_w = n_slots * cell_w
        plot_h = n_groups * cell_h
        top_margin = 0.02
        dendro_gap = 0.0
        dendro_w = plot_w * dendro_frac
        legend_gap = 0.15
        right_margin = legend_gap + self.legend_w + 0.12

        fig_w = self.left_margin + plot_w + dendro_gap + dendro_w + right_margin
        fig_h = (
            self.bottom_margin
            + self.bar_h
            + self.bar_gap
            + plot_h
            + self.bar_gap
            + self.bar_h
            + self.annotation_gap
            + self.annotation_height
            + top_margin
        )

        fig = plt.figure(figsize=(fig_w, fig_h))
        scatter_y = self.bottom_margin + self.bar_h + self.bar_gap
        xlim: Tuple[float, float] = (-0.5, n_slots - 0.5)

        scatter_ax = self._add_axes(
            fig, fig_w, fig_h, self.left_margin, scatter_y, plot_w, plot_h
        )

        stats = _DotplotStats(
            mean_exp=pd.DataFrame(mean_mat, columns=gene_slots, index=categories_order),
            frac_exp=pd.DataFrame(frac_mat, columns=gene_slots, index=categories_order),
            categories=categories_order,
        )

        scat = self._draw_dotplot_scatter(
            ax=scatter_ax,
            stats=stats,
            valid_genes=gene_slots,
            cmap=cmap,
            largest_dot=largest_dot,
            size_exponent=size_exponent,
            dot_edge_color=dot_edge_color,
            dot_edge_lw=dot_edge_lw,
        )

        bottom_bar_ax = self._add_axes(
            fig=fig,
            fig_w=fig_w,
            fig_h=fig_h,
            x=self.left_margin,
            y=self.bottom_margin,
            w=plot_w,
            h=self.bar_h,
        )

        self._draw_dotplot_group_bars(
            ax=bottom_bar_ax,
            group_positions=group_positions,
            group_colors=group_colors,
            xlim=xlim,
        )

        top_bar_ax = self._add_axes(
            fig=fig,
            fig_w=fig_w,
            fig_h=fig_h,
            x=self.left_margin,
            y=scatter_y + plot_h + self.bar_gap,
            w=plot_w,
            h=self.bar_h,
        )

        self._draw_dotplot_group_bars(
            ax=top_bar_ax,
            group_positions=group_positions,
            group_colors=group_colors,
            xlim=xlim,
        )

        header_ax = self._add_axes(
            fig=fig,
            fig_w=fig_w,
            fig_h=fig_h,
            x=self.left_margin,
            y=scatter_y + plot_h + self.bar_gap + self.bar_h + self.annotation_gap,
            w=plot_w,
            h=self.annotation_height,
        )

        self._draw_dotplot_group_headers(
            hax=header_ax,
            group_labels=group_labels,
            group_positions=group_positions,
            n_genes=n_slots,
            rotation=header_rotation,
        )

        dendro_ax = self._add_axes(
            fig=fig,
            fig_w=fig_w,
            fig_h=fig_h,
            x=self.left_margin + plot_w + dendro_gap,
            y=scatter_y,
            w=dendro_w,
            h=plot_h,
        )

        self._draw_rank_dendrogram(
            adata=adata, groupby=groupby, ax=dendro_ax, n_groups=n_groups
        )

        self._draw_dotplot_legends(
            fig=fig,
            scat=scat,
            fig_w=fig_w,
            fig_h=fig_h,
            scatter_y=scatter_y,
            plot_h=plot_h,
            legend_left=self.left_margin + plot_w + dendro_gap + dendro_w + legend_gap,
            legend_w=self.legend_w,
            size_legend_h=self.size_legend_h,
            cbar_w=self.cbar_w,
            cbar_h=self.cbar_h,
            legend_inner_gap=self.legend_inner_gap,
            largest_dot=largest_dot,
            size_exponent=size_exponent,
            dot_edge_color=dot_edge_color,
            dot_edge_lw=dot_edge_lw,
        )

        fig.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        logger.info(f"[plot] rank-genes dotplot -> {out}")

    def plot_ct_score_umap_panels(
        self,
        adata,
        *,
        cluster_means: pd.DataFrame,
        leiden_key: str,
        celltype_marker_for_umap: Dict[str, str],
        basis: str = "X_umap",
        ctscore_prefix: str = "ctscore",
        filename: str,
    ) -> None:
        """Save a 4-panel UMAP figure per cell type.

        Panels:
          1. enrichment score
          2. auto-annotated cell types
          3. Leiden cluster
          4. representative marker gene expression.

        Args:
          adata: Main AnnData with UMAP embedding, obs, and uns.
          score: Per-cell score AnnData returned by decoupleR.
          cluster_means: Cluster-mean score DataFrame (index=clusters,
           columns=cell types).
          leiden_key: Obs key for Leiden clustering, e.g. "leiden_0.5".
          celltype_marker_for_umap: Mapping from cell-type name to a
            representative gene symbol.
          ctscore_prefix: Prefix used when storing scores in adata.obs.
        """
        self._set_matplotlib_publication_parameters()
        cmap = self.expression_cmap
        auto_key = f"{leiden_key}_auto"

        for ct in cluster_means.columns:
            marker_gene = celltype_marker_for_umap.get(ct)
            if marker_gene is None or marker_gene not in adata.var_names:
                continue
            score_obs_key = f"{ctscore_prefix}_{ct}"
            if score_obs_key not in adata.obs.columns:
                continue

            sc.pl.embedding(
                adata,
                basis=basis,
                color=[score_obs_key, auto_key, leiden_key, marker_gene],
                ncols=4,
                color_map=cmap,
                show=False,
                frameon=False,
                legend_loc=None,
                colorbar_loc=None,
                size=1.5,
            )

            fig = plt.gcf()
            fig.set_size_inches(8.0, 2.0)
            for ax in fig.axes:
                ax.set_frame_on(False)

            main_axes = [ax for ax in fig.axes if len(ax.collections) > 0]
            main_axes[0].set_title(f"{ct} enrichment score")
            main_axes[1].set_title("Auto-annotated cell types")
            main_axes[2].set_title(leiden_key)
            main_axes[3].set_title(marker_gene)

            categories = adata.obs[auto_key].cat.categories
            colors = adata.uns[f"{auto_key}_colors"]
            handles = [Patch(color=c, label=lbl) for lbl, c in zip(categories, colors)]
            main_axes[1].legend(
                handles=handles,
                markerscale=0.5,
                frameon=False,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                borderaxespad=0,
            )

            for ax in [main_axes[0], main_axes[3]]:
                ax.collections[0].set_cmap(cmap)
                cax = inset_axes(
                    ax,
                    width="4%",
                    height="27.5%",
                    loc="center left",
                    bbox_to_anchor=(1.04, 0.0, 1, 1),
                    bbox_transform=ax.transAxes,
                    borderpad=0,
                )
                cb = fig.colorbar(ax.collections[0], cax=cax)
                cb.ax.tick_params(length=1.5, pad=0.5)

            ct_filename = f"{ct}_{filename}"
            out = self.output_dir / ct_filename

            fig.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"[plot] CT score UMAP panel ({ct}) -> {out}")

    def plot_annotation_violins(
        self,
        score,
        *,
        leiden_key: str,
        score_keys: List[str],
        filename: str,
        n_rows: int = 2,
        n_cols: int = 3,
        ref_n_groups: int = 15,
        ref_ax_w: float = 2.0,
        ref_ax_h: float = 0.8,
    ) -> None:
        """Save violin plots of per-cluster enrichment scores.

        Args:
          score: Per-cell score AnnData with Leiden cluster labels in obs.
          leiden_key: Obs key for Leiden clustering.
          score_keys: Cell-type score column names to plot.
          filename: Output filename under output_dir.
          n_rows: Number of subplot rows.
          n_cols: Number of subplot columns.
          ref_n_groups: Reference cluster count for axis-width scaling.
          ref_ax_w: Reference axis width in inches at ref_n_groups clusters.
          ref_ax_h: Height per subplot row in inches.
        """
        self._set_matplotlib_publication_parameters()
        out = self.output_dir / filename

        n_groups = score.obs[leiden_key].nunique()
        ax_w = ref_ax_w * (n_groups / ref_n_groups)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(ax_w * n_cols, ref_ax_h * n_rows),
            sharey=False,
        )

        for ax, key in zip(axes.flat, score_keys):
            sc.pl.violin(
                adata=score,
                keys=key,
                groupby=leiden_key,
                rotation=90,
                show=False,
                size=0.2,  # type: ignore
                linewidth=0.25,
                ax=ax,
            )

        for ax in axes.flat[len(score_keys) :]:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(f"{out}.png", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[plot] annotation violins -> {out}")

    @staticmethod
    def _resolve_dotplot_genes(
        adata,
        genes: Optional[List[str]],
        marker_groups: Optional[Dict[str, List[str]]],
    ) -> _DotplotGenes:
        """Resolve the gene list and optional group annotations from inputs."""
        if marker_groups is None:
            return _DotplotGenes(
                valid_genes=[g for g in (genes or []) if g in adata.var_names],
                group_labels=None,
                group_positions=None,
            )

        group_labels: List[str] = []
        group_positions: List[Tuple[int, int]] = []
        valid_genes: List[str] = []
        idx = 0

        for label, group_genes in marker_groups.items():
            valid = [g for g in group_genes if g in adata.var_names]
            if not valid:
                continue
            group_labels.append(label)
            group_positions.append((idx, idx + len(valid) - 1))
            valid_genes.extend(valid)
            idx += len(valid)

        return _DotplotGenes(valid_genes, group_labels, group_positions)

    @staticmethod
    def _compute_dotplot_stats(
        adata,
        groupby: str,
        valid_genes: List[str],
        standard_scale: str,
        expression_layer: Optional[str] = "log1p",
        categories_order: Optional[List[str]] = None,
    ) -> _DotplotStats:
        """Compute per-group mean expression and fraction of expressing
        cells.
        """
        unique_genes = list(dict.fromkeys(valid_genes))

        if categories_order is not None:
            categories = [str(c) for c in categories_order]
        else:
            categories = list(
                adata.obs[groupby].cat.categories
                if hasattr(adata.obs[groupby], "cat")
                else sorted(adata.obs[groupby].unique())
            )
            categories = [str(c) for c in categories]

        exp_df = sc.get.obs_df(
            adata,
            keys=unique_genes + [groupby],
            layer=expression_layer,
        )

        mean_exp = (
            exp_df.groupby(groupby, observed=True)[unique_genes]
            .mean()
            .loc[categories]
            .reindex(columns=valid_genes)
        )

        if standard_scale == "var":
            mean_exp = (mean_exp - mean_exp.min()) / (
                mean_exp.max() - mean_exp.min() + 1e-9
            )

        frac_exp = (
            (exp_df[unique_genes] > 0)
            .groupby(exp_df[groupby], observed=True)
            .mean()
            .loc[categories]
            .reindex(columns=valid_genes)
        )

        return _DotplotStats(
            mean_exp=mean_exp, frac_exp=frac_exp, categories=categories
        )

    @staticmethod
    def _get_group_colors(
        group_labels: Optional[List[str]],
        group_cmap: str,
    ) -> Optional[List[ColorType]]:
        """Return a list of colors for each marker group, or None."""
        if group_labels is None:
            return None
        cmaper = plt.get_cmap(group_cmap)
        return [cmaper(i % 10) for i in range(len(group_labels))]

    @staticmethod
    def _draw_dotplot_scatter(
        ax: Axes,
        stats: _DotplotStats,
        valid_genes: List[str],
        cmap,
        largest_dot: float,
        size_exponent: float,
        dot_edge_color: str,
        dot_edge_lw: float,
    ) -> "PathCollection":
        """Draw the dot scatter and style axes without an enclosing box."""
        n_groups, n_genes = len(stats.categories), len(valid_genes)
        x_coords, y_coords = np.meshgrid(np.arange(n_genes), np.arange(n_groups))
        s = (stats.frac_exp.values.flatten() ** size_exponent) * (largest_dot**2)

        scatter = ax.scatter(
            x_coords.flatten(),
            y_coords.flatten(),
            s=s,
            c=stats.mean_exp.values.flatten(),
            cmap=cmap,
            edgecolors=dot_edge_color,
            linewidths=dot_edge_lw,
            clip_on=False,
            vmin=0,
            vmax=1,
        )

        ax.set_xticks(range(n_genes))
        ax.set_xticklabels(
            valid_genes, rotation=90, ha="center", va="top", color="black"
        )
        ax.set_yticks(range(n_groups))
        ax.set_yticklabels(stats.categories, color="black")
        ax.set_xlim(-0.5, n_genes - 0.5)
        ax.set_ylim(n_groups - 0.5, -0.5)
        ax.tick_params(
            axis="x",
            which="both",
            length=0,
            labelbottom=True,
            pad=7,
        )
        ax.tick_params(
            axis="y",
            which="both",
            length=0,
            labelleft=True,
        )

        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_visible(True)
            lbl.set_clip_on(False)

        for spine in ax.spines.values():
            spine.set_visible(False)

        return scatter

    @staticmethod
    def _draw_dotplot_group_headers(
        hax: Axes,
        group_labels: List[str],
        group_positions: List[Tuple[int, int]],
        n_genes: int,
        rotation: int = 90,
    ) -> None:
        """Draw plain black group labels above the dot scatter."""
        hax.set_xlim(-0.5, n_genes - 0.5)
        hax.set_ylim(0, 1)
        hax.axis("off")

        for (start, end), label in zip(group_positions, group_labels):
            x_center = (start + end) / 2.0
            hax.text(
                x_center,
                0.0,
                label,
                rotation=rotation,
                ha="center",
                va="bottom",
                clip_on=False,
                color="black",
            )

    @staticmethod
    def _draw_dotplot_group_bars(
        ax: Axes,
        group_positions: List[Tuple[int, int]],
        group_colors: List,
        xlim: Tuple[float, float],
        bar_height: float = 1.0,
    ) -> None:
        """Draw full-width rectangular group bars edge-to-edge."""
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 1)
        ax.axis("off")
        for color, (start, end) in zip(group_colors, group_positions):
            ax.add_patch(
                Rectangle(
                    (start - 0.5, 0.0),
                    end - start + 1.0,
                    bar_height,
                    facecolor=color,
                    edgecolor="none",
                    linewidth=0,
                )
            )

    @staticmethod
    def _draw_dotplot_size_legend(
        sax: Axes,
        largest_dot: float,
        size_exponent: float,
        dot_edge_color: str,
        dot_edge_lw: float,
    ) -> None:
        """Draw the fraction / dot-size legend."""
        sax.set_axis_off()
        sax.text(
            0.5,
            1.1,
            "Fraction of cells\nin group (%)",
            ha="center",
            va="bottom",
            transform=sax.transAxes,
        )

        ref_fracs = [0.2, 0.5, 0.8, 1.0]
        xs = np.linspace(0.15, 0.85, len(ref_fracs))

        for x, f in zip(xs, ref_fracs):
            sax.scatter(
                [x],
                [1.0],
                s=(f**size_exponent) * (largest_dot**2),
                c="gray",
                edgecolors=dot_edge_color,
                linewidths=dot_edge_lw,
                clip_on=False,
                zorder=3,
            )
            sax.plot(
                [x, x],
                [0.75, 0.90],
                color="black",
                linewidth=0.5,
                solid_capstyle="butt",
                zorder=2,
            )
            sax.text(x, 0.45, f"{int(f * 100)}", ha="center", va="bottom")

        sax.set_xlim(0, 1)
        sax.set_ylim(-0.06, 1.05)

    @staticmethod
    def _draw_dotplot_colorbar(fig: Figure, scat, cax: Axes) -> None:
        """Draw the mean expression colorbar."""
        cbar = plt.colorbar(scat, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
        cbar.ax.set_title("Mean expression\nin group", pad=2)
        cbar.ax.tick_params(length=3, pad=1)

    @staticmethod
    def _draw_dotplot_legends(
        fig: Figure,
        scat: "PathCollection",
        *,
        fig_w: float,
        fig_h: float,
        scatter_y: float,
        plot_h: float,
        legend_left: float,
        legend_w: float,
        size_legend_h: float,
        cbar_w: float,
        cbar_h: float,
        legend_inner_gap: float,
        largest_dot: float,
        size_exponent: float,
        dot_edge_color: str,
        dot_edge_lw: float,
    ) -> None:
        """Draw the size legend and colorbar for dotplots."""
        legend_block_h = size_legend_h + legend_inner_gap + cbar_h
        legend_bottom = scatter_y + max(0.0, (plot_h - legend_block_h) / 2.0)
        cbar_left = legend_left + (legend_w - cbar_w) / 2.0
        cbar_bottom = legend_bottom - 0.05
        size_bottom = cbar_bottom + cbar_h + legend_inner_gap

        size_ax = SCVisualizer._add_axes(
            fig, fig_w, fig_h, legend_left, size_bottom, legend_w, size_legend_h
        )
        SCVisualizer._draw_dotplot_size_legend(
            sax=size_ax,
            largest_dot=largest_dot,
            size_exponent=size_exponent,
            dot_edge_color=dot_edge_color,
            dot_edge_lw=dot_edge_lw,
        )

        cbar_ax = SCVisualizer._add_axes(
            fig, fig_w, fig_h, cbar_left, cbar_bottom, cbar_w, cbar_h
        )
        SCVisualizer._draw_dotplot_colorbar(fig=fig, scat=scat, cax=cbar_ax)

    @staticmethod
    def _extract_rank_genes_grouped(
        adata,
        rank_key: str,
        groupby: str,
        n_genes_per_group: int,
        categories_order: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[str], List[Tuple[int, int]]]:
        """Extract ranked gene slots and cluster block positions.

        Returns:
          gene_slots: Flat list of gene names in cluster block order (may
            contain duplicates across groups).
          group_labels: Cluster labels in the same order.
          group_positions: Inclusive (start, end) x-index for each cluster
            block.
        """
        rg = adata.uns[rank_key]
        ranked_names = rg["names"]

        if categories_order is None:
            categories_order = list(adata.obs[groupby].cat.categories)

        gene_slots: List[str] = []
        group_labels: List[str] = []
        group_positions: List[Tuple[int, int]] = []
        idx = 0

        for group in categories_order:
            genes = list(ranked_names[group][:n_genes_per_group])
            if not genes:
                continue
            start = idx
            gene_slots.extend(genes)
            idx += len(genes)
            group_labels.append(str(group))
            group_positions.append((start, idx - 1))

        return gene_slots, group_labels, group_positions

    @staticmethod
    def _compute_rank_dotplot_stats(
        adata,
        groupby: str,
        categories_order: List[str],
        gene_slots: List[str],
        expression_layer: str = "log1p",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-cluster mean expression and fraction-expressing arrays.

        Each gene slot is computed independently (duplicates across groups are
        preserved). Columns are standard-scaled to [0, 1] (var scaling).

        Returns:
          mean_mat: Array of shape (n_groups, n_slots), scaled to [0, 1].
          frac_mat: Array of shape (n_groups, n_slots), values in [0, 1].
        """
        n_groups = len(categories_order)
        n_slots = len(gene_slots)
        mean_mat = np.zeros((n_groups, n_slots), dtype=float)
        frac_mat = np.zeros((n_groups, n_slots), dtype=float)

        for j, gene in enumerate(gene_slots):
            if gene not in adata.var_names:
                continue
            tmp = sc.get.obs_df(adata, keys=[gene, groupby], layer=expression_layer)
            grp = tmp.groupby(groupby, observed=True)[gene]
            mean_s = grp.mean()
            frac_s = grp.apply(lambda x: (x > 0).mean())
            mean_mat[:, j] = [mean_s.get(cat, 0.0) for cat in categories_order]
            frac_mat[:, j] = [frac_s.get(cat, 0.0) for cat in categories_order]

        col_min = mean_mat.min(axis=0, keepdims=True)
        col_max = mean_mat.max(axis=0, keepdims=True)
        mean_mat = (mean_mat - col_min) / (col_max - col_min + 1e-9)
        return mean_mat, frac_mat

    @staticmethod
    def _draw_rank_dendrogram(adata, groupby: str, ax: Axes, n_groups: int) -> None:
        """Draw a dendrogram to the right of the rank-genes dot scatter."""
        dendro_key = f"dendrogram_{groupby}"
        linkage = np.asarray(adata.uns[dendro_key]["linkage"])

        result = scipy_dendrogram(
            linkage,
            orientation="right",
            no_plot=True,
        )

        segments = []
        for icoord, dcoord in zip(result["icoord"], result["dcoord"]):
            y = (np.asarray(icoord, dtype=float) - 5.0) / 10.0
            x = np.asarray(dcoord, dtype=float)
            for k in range(3):
                segments.append([(x[k], y[k]), (x[k + 1], y[k + 1])])

        lc = LineCollection(
            segments,
            colors="0.45",
            linewidths=0.25,
            capstyle="butt",
            joinstyle="miter",
        )
        ax.add_collection(lc)
        ax.autoscale_view()

        ax.set_ylim(n_groups - 0.5, -0.5)
        ax.tick_params(
            axis="both", which="both", length=0, labelleft=False, labelbottom=False
        )
        for spine in ax.spines.values():
            spine.set_visible(False)

    @staticmethod
    def _add_axes(
        fig: Figure,
        fig_w: float,
        fig_h: float,
        x: float,
        y: float,
        w: float,
        h: float,
    ) -> Axes:
        """Add an axes to fig using inch coordinates."""
        rectangle = (x / fig_w, y / fig_h, w / fig_w, h / fig_h)
        return fig.add_axes(rectangle)

    @staticmethod
    def _set_matplotlib_publication_parameters() -> None:
        """Set matplotlib parameters for publication-quality figures."""
        plt.rcParams.update(
            {
                "font.size": 5,
                "axes.titlesize": 5,
                "axes.labelsize": 5,
                "xtick.labelsize": 5,
                "ytick.labelsize": 5,
                "legend.fontsize": 5,
                "figure.titlesize": 5,
                "figure.dpi": 450,
                "font.sans-serif": ["Arial", "Nimbus Sans"],
                "axes.linewidth": 0.25,
                "xtick.major.width": 0.25,
                "ytick.major.width": 0.25,
                "xtick.minor.width": 0.25,
                "ytick.minor.width": 0.25,
            }
        )

    @staticmethod
    def _is_categorical_obs(adata, key: str) -> bool:
        """Return True if key is a categorical obs column."""
        if key not in adata.obs.columns:
            return False
        return hasattr(adata.obs[key], "cat")

    @staticmethod
    def pastelize_cmap(
        cmap_name: str = "Blues",
        blend: float = 0.35,
    ) -> LinearSegmentedColormap:
        """Returns a more pastel version of a matplotlib cmap.

        Args:
          cmap_name: Base colormap name.
          blend: 0.0 = original cmap, 1.0 = fully white.
        """
        base = plt.cm.get_cmap(cmap_name, 256)
        colors = base(np.linspace(0, 1, 256))
        colors[:, :3] = colors[:, :3] * (1 - blend) + blend
        return LinearSegmentedColormap.from_list(f"{cmap_name}_pastel", colors)

    @staticmethod
    def umap_expression_cmap(
        cmap_name: str = "RdYlBu_r",
    ) -> ListedColormap:
        """Returns a matplotlib cmap with light gray at zero values."""
        base = plt.cm.get_cmap(cmap_name, 256)
        colors = base(np.linspace(0, 1, 256))
        colors[0] = mcolors.to_rgba("#eeeeee")
        return mcolors.ListedColormap(colors)

    @staticmethod
    def _apply_color_map(adata, color_key: str, color_map: Dict[str, str]) -> None:
        """Apply a fixed categorical color map to adata.uns."""
        if color_key not in adata.obs.columns:
            return
        if not hasattr(adata.obs[color_key], "cat"):
            return
        categories = list(adata.obs[color_key].cat.categories)
        colors = [color_map.get(cat, "#999999") for cat in categories]
        adata.uns[f"{color_key}_colors"] = colors

    @staticmethod
    def _add_square_legend(
        *,
        adata,
        ax_legend: Axes,
        color_key: str,
        color_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """Add a square-patch legend in a dedicated legend axis."""
        ax_legend.axis("off")

        if color_key not in adata.obs.columns:
            return
        if not hasattr(adata.obs[color_key], "cat"):
            return

        categories = list(adata.obs[color_key].cat.categories)
        uns_key = f"{color_key}_colors"

        if uns_key in adata.uns:
            colors = list(adata.uns[uns_key])
        elif color_map is not None:
            colors = [color_map.get(cat, "#999999") for cat in categories]
        else:
            return

        handles = [Patch(facecolor=c, edgecolor=c) for c in colors]
        ax_legend.legend(
            handles,
            categories,
            loc="center left",
            frameon=False,
            handlelength=1.15,
            handleheight=1.15,
            labelspacing=0.65,
        )

    @staticmethod
    def _style_embedding_axes(
        ax: Axes,
        x_padding: float = 0.025,
        y_padding: float = 0.025,
    ) -> None:
        """Apply publication-style axes formatting to UMAP plot. We choose to
        forgo any axes or axis labels because they are arbitrary.
        """
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")

        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        ax.set_xlim(
            x_min + x_padding * (x_max - x_min),
            x_max - x_padding * (x_max - x_min),
        )
        ax.set_ylim(
            y_min + y_padding * (y_max - y_min),
            y_max - y_padding * (y_max - y_min),
        )
        ax.autoscale(False)
