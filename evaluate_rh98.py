"""Write RH98 evaluation reports for test patches or saved regional mosaics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator

from prediction_map import patch_position


REPORT_STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.linewidth": .55, "grid.color": "#DDDDDD", "grid.linewidth": .45,
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.fontsize": 7, "xtick.major.width": .55, "ytick.major.width": .55,
}


def load_region(root, zone, layout, folder, max_height):
    reference = np.load(root / folder.parent / "GEDI_RH98_mosaic.npy", mmap_mode="r")
    prediction = np.load(root / "result/RH98" / f"{zone}.npy", mmap_mode="r")
    if reference.shape != prediction.shape or reference.shape != (layout["height"], layout["width"]):
        raise ValueError(f"Mosaic shape mismatch for {zone}")
    scale_x, shear_x, left, shear_y, scale_y, top = layout["transform"]
    if layout["crs"] != "EPSG:32648" or (scale_x, shear_x, shear_y, scale_y) != (10, 0, 0, -10):
        raise ValueError(f"Unexpected grid for {zone}")
    if left % 10 or top % 10:
        raise ValueError(f"Grid is not aligned to 10 m for {zone}")
    stride = layout["stride"]
    pairs = []
    for start in range(0, reference.shape[0], 128):
        block = reference[start:start + 128]
        row, col = np.nonzero(np.isfinite(block))
        pred = prediction[start + row, col]
        valid = np.isfinite(pred)
        row, col = row[valid], col[valid]
        raster_row = start + row
        pairs.append(np.column_stack((
            left + 10 * col, top - 10 * raster_row,
            (raster_row // stride) * layout["columns"] + col // stride,
            pred[valid], block[row, col],
            np.clip(pred[valid].astype(np.float64), 0, 1) * max_height,
        )))
    return np.concatenate(pairs), len(list((root / folder / zone).glob("*.npy")))


def statistics(region, pairs, patches, source_patches):
    reference, prediction = pairs[:, -2:].T
    error = prediction - reference
    variance_sum = np.square(reference - reference.mean()).sum() if len(error) else 0
    return {
        "region": region, "patches": patches, "source_patches": source_patches,
        "valid_pixels": len(error),
        "gedi_mean_m": float(reference.mean()) if len(error) else None,
        "gedi_sd_m": float(reference.std()) if len(error) else None,
        "prediction_mean_m": float(prediction.mean()) if len(error) else None,
        "prediction_sd_m": float(prediction.std()) if len(error) else None,
        "bias_m": float(error.mean()) if len(error) else None,
        "mae_m": float(np.abs(error).mean()) if len(error) else None,
        "rmse_m": float(np.sqrt(np.square(error).mean())) if len(error) else None,
        "r2": float(1 - np.square(error).sum() / variance_sum) if variance_sum else None,
        "outside_height_intervals": int(((reference < 0) | (reference > 30)).sum()),
        "outside_heatmap_axes": int(((reference < 0) | (reference > 30)
                                     | (prediction < 0) | (prediction > 30)).sum()),
        "gedi_below_0_m": int((reference < 0).sum()),
        "gedi_above_30_m": int((reference > 30).sum()),
        "normalized_prediction_below_0": int((pairs[:, 3] < 0).sum()),
        "normalized_prediction_above_1": int((pairs[:, 3] > 1).sum()),
    }


def interval_statistics(reference, prediction):
    rows = []
    for lower in range(0, 30, 5):
        upper = lower + 5
        last = upper == 30
        valid = (reference >= lower) & ((reference <= upper) if last else (reference < upper))
        error = prediction[valid] - reference[valid]
        rows.append({
            "interval_m": f"[{lower}, {upper}{']' if last else ')'}",
            "valid_pixels": len(error),
            "mae_m": float(np.abs(error).mean()) if len(error) else None,
            "rmse_m": float(np.sqrt(np.square(error).mean())) if len(error) else None,
        })
    return rows


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: f"{value:.2f}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)


def save_figures(output, pairs, metrics, intervals):
    reference, prediction = pairs[:, -2:].T
    error = prediction - reference
    reference_blue, prediction_green = "#4477AA", "#398564"
    mae_green, rmse_green, residual_gray = "#A8CDB5", "#276749", "#777777"
    resolutions = (.25, .5, 1., 2.)
    histograms = {}
    outside = metrics["outside_heatmap_axes"]
    for resolution in resolutions:
        edges = np.linspace(0, 30, round(30 / resolution) + 1)
        counts, _, _ = np.histogram2d(reference, prediction, bins=(edges, edges))
        assert counts.sum() + outside == len(reference)
        histograms[resolution] = (edges, np.ma.masked_equal(counts.T, 0), max(2, counts.max()))

    def heatmap(ax, resolution, method):
        edges, counts, maximum = histograms[resolution]
        norm = Normalize(vmin=0, vmax=maximum) if method == "linear" else LogNorm(vmin=1, vmax=maximum)
        cmap = matplotlib.colormaps["YlGn"].with_extremes(bad="white")
        mesh = ax.pcolormesh(edges, edges, counts, cmap=cmap, norm=norm,
                             rasterized=True)
        colorbar = ax.figure.colorbar(mesh, ax=ax, pad=.035, shrink=.86)
        colorbar.set_label("Sample count per bin")
        colorbar.ax.set_title(method, fontsize=7)
        if method == "linear":
            colorbar.locator = MaxNLocator(nbins=5, integer=True)
        colorbar.formatter = FuncFormatter(lambda count, _: f"{count:,.0f}")
        colorbar.update_ticks()
        ax.plot([0, 30], [0, 30], "--", color="#8D4836", lw=.85)
        ax.set(xlim=(0, 30), ylim=(0, 30), xlabel="Reference GEDI RH98 (m)",
               ylabel="Predicted RH98 (m)")
        ax.set_aspect("equal", adjustable="box")

    def by_height(ax):
        x = np.arange(len(intervals))
        for key, label, offset, color in (
            ("mae_m", "MAE", -.18, mae_green), ("rmse_m", "RMSE", .18, rmse_green)
        ):
            errors = [np.nan if row[key] is None else row[key] for row in intervals]
            ax.bar(x + offset, errors, width=.34, color=color, label=label,
                   edgecolor="#303030", linewidth=.45)
        for i, row in enumerate(intervals):
            if not row["valid_pixels"]:
                ax.text(i, .03, "N/A", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
        ax.set_xticks(x, [f"{i*5}–{i*5+5}\nn={r['valid_pixels']:,}"
                          for i, r in enumerate(intervals)])
        ax.tick_params(axis="x", labelsize=7)
        ax.set(xlabel="Reference GEDI RH98 interval (m)", ylabel="Error (m)")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
        ax.legend(loc="upper right", ncol=2, frameon=False)
        ax.grid(axis="y")

    def distributions(ax):
        artists = ax.boxplot([reference, prediction], showmeans=True, patch_artist=True,
                             medianprops={"color": "black", "linewidth": .7},
                             whiskerprops={"color": "black", "linewidth": .65},
                             capprops={"color": "black", "linewidth": .65},
                             meanprops={"marker": "D", "markerfacecolor": "white",
                                        "markeredgecolor": "black", "markersize": 4},
                             flierprops={"marker": "o", "markersize": 2, "alpha": .3,
                                         "markeredgecolor": "black", "markeredgewidth": .35,
                                         "markerfacecolor": "none"})
        for box, color in zip(artists["boxes"], (reference_blue, prediction_green)):
            box.set_facecolor(matplotlib.colors.to_rgba(color, .6))
            box.set_linewidth(.65)
        ax.set_xticks([1, 2], ["Reference GEDI", "Prediction"])
        ax.set_ylabel("RH98 (m)")
        ax.legend([artists["means"][0], artists["medians"][0]], ["Mean", "Median"],
                  frameon=False)
        ax.grid(axis="y")

    def residuals(ax):
        ax.hist(error, bins=45, weights=np.full(error.size, 100 / max(1, error.size)),
                color=residual_gray, edgecolor="white", linewidth=.45)
        ax.axvline(0, color="0.2", linestyle="--", lw=1)
        ax.set(xlabel="Prediction − reference GEDI RH98 (m)", ylabel="Frequency (%)")
        ax.grid(axis="y")

    panels = [
        (by_height, "height_interval_errors", "Error by reference height"),
        (distributions, "height_boxplot", "RH98 distributions"),
        (residuals, "residual_histogram", "Residual distribution"),
    ]

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(output / f"{name}.{extension}", dpi=300)
        plt.close(fig)

    for draw, name, title in panels:
        single, panel = plt.subplots(figsize=(5.4, 4.5), layout="constrained")
        draw(panel)
        panel.set_title(title, loc="left")
        save(single, name)
    for method in ("linear", "log"):
        fig, axes = plt.subplots(2, 2, figsize=(7, 6.2))
        fig.subplots_adjust(left=.10, right=.98, bottom=.09, top=.95, wspace=.37, hspace=.42)
        heatmap(axes[0, 0], .5, method)
        axes[0, 0].set_title("(a) Paired RH98 density (0.5 m bins)", loc="left")
        for label, axis, (draw, _, title) in zip("bcd", axes.flat[1:], panels):
            draw(axis)
            axis.set_title(f"({label}) {title}", loc="left")
        save(fig, f"evaluation_panels_{method}")

        comparison, axes = plt.subplots(2, 2, figsize=(7, 6.2), layout="constrained")
        for label, axis, resolution in zip("abcd", axes.flat, resolutions):
            heatmap(axis, resolution, method)
            title = f"{resolution} × {resolution} m bins"
            axis.set_title(f"({label}) {title}", loc="left")
            single, panel = plt.subplots(figsize=(5.4, 4.5), layout="constrained")
            heatmap(panel, resolution, method)
            panel.set_title(title, loc="left")
            resolution_name = str(resolution).replace(".", "p")
            save(single, f"heatmap_{resolution_name}m_{method}")
        save(comparison, f"heatmap_resolution_comparison_{method}")


def save_table_pdf(output, rows, title="GEDI RH98 prediction accuracy"):
    def number(value):
        return "N/A" if value is None else f"{value:.2f}"

    cells = []
    for row in rows:
        cells.append([
            row["region"].replace("zone_", "Zone "),
            f"{row['valid_pixels']:,}",
            f"{number(row['gedi_mean_m'])} ± {number(row['gedi_sd_m'])}",
            f"{number(row['prediction_mean_m'])} ± {number(row['prediction_sd_m'])}",
            *(number(row[key]) for key in ("bias_m", "mae_m", "rmse_m", "r2")),
        ])
    fig, ax = plt.subplots(figsize=(7, max(1.85, .4 + .29 * (len(rows) + 1))))
    ax.set_axis_off()
    ax.set_title(title, loc="left", pad=4)
    table = ax.table(
        cellText=cells,
        colLabels=["Region", "Valid pixels", "GEDI mean ± SD\n(m)",
                   "Prediction mean ± SD\n(m)", "Bias (m)", "MAE (m)", "RMSE (m)", "R²"],
        colWidths=[.10, .12, .17, .21, .11, .10, .11, .08],
        cellLoc="center", bbox=(0, .2, 1, .77),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, _), cell in table.get_celld().items():
        cell.visible_edges = "TB" if row in (0, len(rows)) else ""
        cell.set_edgecolor("#555555")
        cell.set_linewidth(.45)
        if row in (0, len(rows)):
            cell.set_text_props(weight="bold")
    patches = ", ".join(f"{cell[0]} {row['patches']:,}" for cell, row in zip(cells, rows))
    ax.text(0, .08, f"Contributing patches  {patches}", transform=ax.transAxes, fontsize=8)
    fig.subplots_adjust(left=.035, right=.965, top=.82, bottom=.04)
    fig.savefig(output / "evaluation_table.pdf", dpi=300)
    plt.close(fig)


def unique_pixels(pairs, groups):
    """Return the first pair per cell in each compatible grid."""
    keys = np.column_stack((groups, pairs[:, :2]))
    _, keep, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    disagreements = np.count_nonzero(pairs[:, -2] != pairs[keep[inverse.ravel()], -2])
    return np.sort(keep), int(disagreements)


@plt.rc_context(REPORT_STYLE)
def write_report(output, regions, regional_pairs, source_counts, grid_ids, method,
                 title="GEDI RH98 prediction accuracy"):
    """Write matching tables and figures from regional paired pixels."""
    all_pairs = np.concatenate(regional_pairs)
    lengths = [len(pairs) for pairs in regional_pairs]
    zone_indices = np.repeat(np.arange(len(regions)), lengths)
    keep, disagreements = unique_pixels(all_pairs, np.repeat(grid_ids, lengths))
    pooled = all_pairs[keep]
    patch_count = len(np.unique(np.column_stack((zone_indices[keep], pooled[:, 2])), axis=0))
    rows = [
        statistics(zone, pairs, len(np.unique(pairs[:, 2])), count)
        for zone, pairs, count in zip(regions, regional_pairs, source_counts)
    ]
    rows.append(statistics("Overall", pooled, patch_count, sum(source_counts)))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "evaluation_metrics.csv", rows)
    (output / "evaluation_metrics.json").write_text(json.dumps({
        "method": {
            **method,
            "figure_range": "Heatmaps display pairs within [0, 30] m on both axes. Height intervals cover reference values in [0, 30] m. All pairs contribute to full statistics, box plots, and residuals.",
            "standard_deviation": "Population SD",
            "patches": "Tiles contributing at least one pixel; overall counts retained tiles",
            "region_priority": list(regions),
            "duplicate_pairs_removed": len(all_pairs) - len(pooled),
            "duplicate_reference_disagreements": disagreements,
        },
        "statistics": rows,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    interval_rows = []
    for name, pairs, metrics in zip([*regions, "overall"], [*regional_pairs, pooled], rows):
        region_output = output / name
        region_output.mkdir(exist_ok=True)
        intervals = interval_statistics(*pairs[:, -2:].T)
        save_csv(region_output / "height_interval_metrics.csv", intervals)
        interval_rows.extend({"region": metrics["region"], **interval} for interval in intervals)
        save_figures(region_output, pairs, metrics, intervals)
    save_csv(output / "height_interval_metrics.csv", interval_rows)
    save_table_pdf(output, rows, title)


def patch_origin(sample_id, layout, shape):
    row, col = patch_position(sample_id, layout)
    return row * int(layout.get("stride", shape[0])), col * int(layout.get("stride", shape[1]))


def write_patch_report(output, dataset, layouts, records, method, **report_options):
    """Convert sparse paired pixels from patches to the shared report format."""
    grid_groups = {}
    regional_pairs, source_counts, grid_ids = [], [], []
    patches = {zone: {} for zone in dataset.regions}
    for (zone, sample_id), record in records.items():
        patches[zone][sample_id] = record
    for zone in dataset.regions:
        layout = layouts[zone]
        transform = layout.get("transform")
        crs = layout.get("crs")
        if crs and transform is not None:
            a, b, x0, d, e, y0 = transform
            grid = (crs, a, b, d, e)
        else:
            a, b, x0, d, e, y0 = 1, 0, 0, 0, 1, 0
            grid = (zone,)
        grid_ids.append(grid_groups.setdefault(grid, len(grid_groups)))
        source_counts.append(len(patches[zone]))
        chunks = []
        for sample_id in sorted(patches[zone], key=int):
            shape, flat_indices, values = patches[zone][sample_id]
            row, col = np.unravel_index(flat_indices, shape)
            top, left = patch_origin(sample_id, layout, shape)
            row += top
            col += left
            inside = (row < layout.get("height", np.inf)) & (col < layout.get("width", np.inf))
            row, col = row[inside], col[inside]
            prediction, reference = values[inside].astype(np.float64).T
            chunks.append(np.column_stack((
                x0 + a * col + b * row, y0 + d * col + e * row,
                np.full(len(row), int(sample_id)), prediction, reference,
                np.clip(prediction, 0, 1) * dataset.max_height,
            )))
        pairs = np.concatenate(chunks) if chunks else np.empty((0, 6))
        keep, _ = unique_pixels(pairs, np.zeros(len(pairs), dtype=int))
        regional_pairs.append(pairs[keep])
    write_report(output, dataset.regions, regional_pairs, source_counts, grid_ids, {
        "prediction": f"Clip normalized predictions to [0, 1], then multiply by {dataset.max_height} m",
        "reference": "Use GEDI RH98 in metres without target clamping",
        "zone_deduplication": "One pair per grid cell, first contributing patch by numeric ID",
        "pooled_deduplication": "One pair per coincident cell on compatible georeferenced grids, first region in config order",
        **method,
    }, **report_options)


def write_test_report(output, dataset, layouts, records):
    write_patch_report(output, dataset, layouts, records, {
        "split": "Samples processed by the training pipeline's test dataloader",
        "valid_pixels": "Finite reference and prediction inside the Sentinel mangrove mask",
        "range_audit": "Counts use predictions before clipping and reference heights before target clamping",
        "source_patches": "Test patches evaluated, with DDP sampler padding removed",
    })


def write_study_area_comparison(output, dataset, layouts, prediction_root):
    """Compare the merged predictions with every available GEDI pixel in the study areas."""
    mosaics = {zone: np.load(prediction_root / zone / "map.npy", mmap_mode="r")
               for zone in dataset.regions}
    records = {}
    for i in dataset.file_idx:
        zone, sample_id = dataset.sample_regions[i], dataset.sample_ids[i]
        reference = np.load(dataset.gedi_paths[i])
        shape = reference.shape[-2:]
        reference = reference.reshape(shape)
        top, left = patch_origin(sample_id, layouts[zone], shape)
        predicted = mosaics[zone][top:top + shape[0], left:left + shape[1]]
        height, width = predicted.shape
        reference = reference[:height, :width]
        row, col = np.nonzero(np.isfinite(reference) & np.isfinite(predicted))
        flat_indices = row * shape[1] + col
        values = np.column_stack((predicted[row, col], reference[row, col]))
        records[(zone, sample_id)] = (shape, flat_indices, values)

    write_patch_report(output, dataset, layouts, records, {
        "purpose": "Descriptive comparison of GEDI RH98 and predictions across entire study areas",
        "valid_pixels": "Every grid cell with a finite GEDI reference and a finite prediction in the merged canopy map",
        "prediction": f"Use saved normalized canopy predictions and multiply by {dataset.max_height} m",
        "range_audit": "Counts use saved, already clipped predictions and stored GEDI measurements",
        "source_patches": "All study-area tiles, including tiles without GEDI measurements",
    }, title="Study-area GEDI RH98 and prediction comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("result/RH98/evaluation_by_zone"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config_path = root / "configs/dataset/zones_1_2_4_2019_cloud20_halo32.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    max_height = config["max_height"]
    regions = config["regions"]
    regional_pairs, source_counts = [], []
    for zone in regions:
        pairs, source_count = load_region(
            root, zone, config["prediction_layouts"][zone], Path(config["gedi_folder"][zone]), max_height
        )
        regional_pairs.append(pairs)
        source_counts.append(source_count)
    if not any(len(pairs) for pairs in regional_pairs):
        raise ValueError("No finite pairs found")
    write_report(args.output, regions, regional_pairs, source_counts, [0] * len(regions), {
        "valid_pixels": "Finite reference and prediction at the same grid cell",
        "prediction": f"Clip normalized predictions to [0, 1], then multiply by {max_height} m",
        "reference": "Use stored GEDI RH98 in metres, including values above 30 m",
        "range_audit": "Counts use predictions before clipping and stored GEDI measurements",
        "source_patches": "All source GEDI tile files before paired masking",
        "pooled_deduplication": "One pair per EPSG:32648 10 m grid cell, first region in config order",
    })


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
