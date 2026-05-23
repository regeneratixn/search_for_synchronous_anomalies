import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_feature_errors(feature_errors):
    if isinstance(feature_errors, (str, Path)):
        return pd.read_csv(feature_errors)
    return feature_errors.copy()


def _to_float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_point(errors_df, point):
    point_text = str(point)

    if "source_index" in errors_df.columns:
        source_values = errors_df["source_index"].astype(str).tolist()
        if point_text in source_values:
            return source_values.index(point_text)

        numeric_point = _to_float_or_none(point)
        if numeric_point is not None:
            source_numeric = pd.to_numeric(errors_df["source_index"], errors="coerce")
            matches = np.where(np.isclose(source_numeric, numeric_point, equal_nan=False))[0]
            if len(matches) > 0:
                return int(matches[0])

    if "t" in errors_df.columns:
        t_values = errors_df["t"].astype(str).tolist()
        if point_text in t_values:
            return t_values.index(point_text)

        numeric_point = _to_float_or_none(point)
        if numeric_point is not None:
            t_numeric = pd.to_numeric(errors_df["t"], errors="coerce")
            matches = np.where(np.isclose(t_numeric, numeric_point, equal_nan=False))[0]
            if len(matches) > 0:
                return int(matches[0])

    point_idx = int(point)
    if point_idx < 0 or point_idx >= len(errors_df):
        raise ValueError(f"point {point} is outside feature_errors rows")
    return point_idx


def _feature_columns(errors_df):
    return [column for column in errors_df.columns if column not in ("t", "source_index")]


def _safe_ratio(value, denominator):
    return float(value) / (float(denominator) + 1e-12)


def _source_value(errors_df, row_idx):
    if "source_index" in errors_df.columns:
        return errors_df.iloc[row_idx]["source_index"]
    if "t" in errors_df.columns:
        return errors_df.iloc[row_idx]["t"]
    return row_idx


def _t_value(errors_df, row_idx):
    if "t" in errors_df.columns:
        return int(errors_df.iloc[row_idx]["t"])
    return row_idx


def _load_relation_correlations(dataset, reference_feature, features):
    if not dataset:
        return {feature: 0.0 for feature in features}

    train_path = Path("data") / dataset / "train.csv"
    if not train_path.exists():
        return {feature: 0.0 for feature in features}

    train_df = pd.read_csv(train_path, sep=",", index_col=0)
    if "attack" in train_df.columns:
        train_df = train_df.drop(columns=["attack"])

    if reference_feature not in train_df.columns:
        return {feature: 0.0 for feature in features}

    correlations = {}
    reference_values = pd.to_numeric(train_df[reference_feature], errors="coerce").to_numpy(
        dtype=np.float64
    )

    for feature in features:
        if feature == reference_feature or feature not in train_df.columns:
            correlations[feature] = 0.0
            continue

        feature_values = pd.to_numeric(train_df[feature], errors="coerce").to_numpy(
            dtype=np.float64
        )
        valid_mask = np.isfinite(reference_values) & np.isfinite(feature_values)
        if valid_mask.sum() < 2:
            correlations[feature] = 0.0
            continue

        ref = reference_values[valid_mask]
        candidate = feature_values[valid_mask]
        if np.std(ref) < 1e-12 or np.std(candidate) < 1e-12:
            correlations[feature] = 0.0
            continue

        correlations[feature] = float(np.corrcoef(ref, candidate)[0, 1])

    return correlations


def _relation_weight(correlation):
    return 1.0 + abs(float(correlation))


def synchronous_search_point(
    feature_errors,
    reference_feature,
    point,
    radius=0,
    threshold_quantile=0.99,
    top_k=None,
    dataset=None,
):
    errors_df = _load_feature_errors(feature_errors)

    features = _feature_columns(errors_df)
    if reference_feature not in features:
        raise ValueError(
            f"reference feature {reference_feature!r} not found. Available: {features}"
        )

    point_idx = _resolve_point(errors_df, point)
    start = max(0, point_idx - radius)
    end = min(len(errors_df) - 1, point_idx + radius)

    error_matrix = errors_df[features].astype(float)
    thresholds = error_matrix.quantile(threshold_quantile)
    correlations = _load_relation_correlations(dataset, reference_feature, features)

    reference_error = float(error_matrix.iloc[point_idx][reference_feature])
    reference_threshold = float(thresholds[reference_feature])

    rows = []
    for feature in features:
        if feature == reference_feature:
            continue

        local_errors = error_matrix.iloc[start : end + 1][feature]
        peak_row_offset = int(np.argmax(local_errors.to_numpy()))
        peak_idx = start + peak_row_offset
        peak_error = float(local_errors.iloc[peak_row_offset])
        point_error = float(error_matrix.iloc[point_idx][feature])
        threshold = float(thresholds[feature])

        anomaly_points = int((local_errors > threshold).sum())
        point_is_anomaly = int(point_error > threshold)
        peak_is_anomaly = int(peak_error > threshold)
        raw_score = _safe_ratio(peak_error, threshold)
        relation_corr = correlations.get(feature, 0.0)
        relation_weight = 1.0
        score = raw_score

        rows.append(
            {
                "feature": feature,
                "sync_score": score,
                "raw_sync_score": raw_score,
                "relation_corr": relation_corr,
                "relation_weight": relation_weight,
                "point_error": point_error,
                "peak_error": peak_error,
                "threshold": threshold,
                "point_is_anomaly": point_is_anomaly,
                "peak_is_anomaly": peak_is_anomaly,
                "anomaly_points_in_window": anomaly_points,
                "peak_t": int(errors_df.iloc[peak_idx]["t"]) if "t" in errors_df.columns else peak_idx,
                "peak_source_index": errors_df.iloc[peak_idx]["source_index"]
                if "source_index" in errors_df.columns
                else peak_idx,
            }
        )

    rows.sort(key=lambda row: row["sync_score"], reverse=True)

    if top_k is not None:
        rows = rows[:top_k]

    return {
        "mode": "point",
        "reference_feature": reference_feature,
        "point_t": int(errors_df.iloc[point_idx]["t"]) if "t" in errors_df.columns else point_idx,
        "point_source_index": errors_df.iloc[point_idx]["source_index"]
        if "source_index" in errors_df.columns
        else point_idx,
        "reference_error": reference_error,
        "reference_threshold": reference_threshold,
        "window_start_t": int(errors_df.iloc[start]["t"]) if "t" in errors_df.columns else start,
        "window_end_t": int(errors_df.iloc[end]["t"]) if "t" in errors_df.columns else end,
        "window_start_source_index": errors_df.iloc[start]["source_index"]
        if "source_index" in errors_df.columns
        else start,
        "window_end_source_index": errors_df.iloc[end]["source_index"]
        if "source_index" in errors_df.columns
        else end,
        "results": rows,
    }


def synchronous_search_interval(
    feature_errors,
    reference_feature,
    start,
    end,
    radius=0,
    threshold_quantile=0.99,
    top_k=None,
    dataset=None,
):
    errors_df = _load_feature_errors(feature_errors)

    features = _feature_columns(errors_df)
    if reference_feature not in features:
        raise ValueError(
            f"reference feature {reference_feature!r} not found. Available: {features}"
        )

    start_idx = _resolve_point(errors_df, start)
    end_idx = _resolve_point(errors_df, end)
    if end_idx < start_idx:
        raise ValueError("--end must be greater than or equal to --start")

    window_start = max(0, start_idx - radius)
    window_end = min(len(errors_df) - 1, end_idx + radius)

    error_matrix = errors_df[features].astype(float)
    thresholds = error_matrix.quantile(threshold_quantile)
    correlations = _load_relation_correlations(dataset, reference_feature, features)

    reference_errors = error_matrix.iloc[start_idx : end_idx + 1][reference_feature]
    reference_peak = float(reference_errors.max())
    reference_mean = float(reference_errors.mean())
    reference_threshold = float(thresholds[reference_feature])

    rows = []
    strict_len = end_idx - start_idx + 1
    window_len = window_end - window_start + 1

    for feature in features:
        if feature == reference_feature:
            continue

        strict_errors = error_matrix.iloc[start_idx : end_idx + 1][feature]
        window_errors = error_matrix.iloc[window_start : window_end + 1][feature]
        threshold = float(thresholds[feature])

        peak_offset = int(np.argmax(window_errors.to_numpy()))
        peak_idx = window_start + peak_offset
        peak_error = float(window_errors.iloc[peak_offset])
        mean_error = float(window_errors.mean())
        strict_mean_error = float(strict_errors.mean())
        strict_peak_error = float(strict_errors.max())

        window_anomaly_mask = window_errors > threshold
        strict_anomaly_mask = strict_errors > threshold
        anomaly_points = int(window_anomaly_mask.sum())
        strict_anomaly_points = int(strict_anomaly_mask.sum())
        strict_coverage = strict_anomaly_points / strict_len
        window_coverage = anomaly_points / window_len

        raw_score = (
            _safe_ratio(peak_error, threshold)
            + strict_coverage
            + 0.5 * window_coverage
            + 0.25 * _safe_ratio(strict_mean_error, threshold)
        )
        relation_corr = correlations.get(feature, 0.0)
        relation_weight = 1.0
        score = raw_score

        rows.append(
            {
                "feature": feature,
                "sync_score": score,
                "raw_sync_score": raw_score,
                "relation_corr": relation_corr,
                "relation_weight": relation_weight,
                "peak_error": peak_error,
                "mean_error": mean_error,
                "strict_peak_error": strict_peak_error,
                "strict_mean_error": strict_mean_error,
                "threshold": threshold,
                "anomaly_points_in_window": anomaly_points,
                "strict_anomaly_points": strict_anomaly_points,
                "window_coverage": window_coverage,
                "strict_coverage": strict_coverage,
                "peak_t": _t_value(errors_df, peak_idx),
                "peak_source_index": _source_value(errors_df, peak_idx),
            }
        )

    rows.sort(key=lambda row: row["sync_score"], reverse=True)

    if top_k is not None:
        rows = rows[:top_k]

    return {
        "mode": "interval",
        "reference_feature": reference_feature,
        "start_t": _t_value(errors_df, start_idx),
        "end_t": _t_value(errors_df, end_idx),
        "start_source_index": _source_value(errors_df, start_idx),
        "end_source_index": _source_value(errors_df, end_idx),
        "window_start_t": _t_value(errors_df, window_start),
        "window_end_t": _t_value(errors_df, window_end),
        "window_start_source_index": _source_value(errors_df, window_start),
        "window_end_source_index": _source_value(errors_df, window_end),
        "reference_peak_error": reference_peak,
        "reference_mean_error": reference_mean,
        "reference_threshold": reference_threshold,
        "results": rows,
        "plot_context": {
            "errors_df": errors_df,
            "features": features,
            "error_matrix": error_matrix,
            "thresholds": thresholds,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "window_start": window_start,
            "window_end": window_end,
        },
    }


def _results_fieldnames(search_result):
    if search_result["mode"] == "interval":
        return [
            "rank",
            "feature",
            "sync_score",
            "raw_sync_score",
            "relation_corr",
            "relation_weight",
            "peak_error",
            "mean_error",
            "strict_peak_error",
            "strict_mean_error",
            "threshold",
            "anomaly_points_in_window",
            "strict_anomaly_points",
            "window_coverage",
            "strict_coverage",
            "peak_t",
            "peak_source_index",
        ]

    return [
        "rank",
        "feature",
        "sync_score",
        "raw_sync_score",
        "relation_corr",
        "relation_weight",
        "point_error",
        "peak_error",
        "threshold",
        "point_is_anomaly",
        "peak_is_anomaly",
        "anomaly_points_in_window",
        "peak_t",
        "peak_source_index",
    ]


def save_results(path, search_result):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = _results_fieldnames(search_result)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(search_result["results"], start=1):
            writer.writerow(
                {field: (rank if field == "rank" else row.get(field, "")) for field in fieldnames}
            )


def save_metadata(path, search_result, result_csv, plot_paths):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    excluded = {"results", "plot_context"}
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        for key, value in search_result.items():
            if key in excluded:
                continue
            writer.writerow([key, value])
        writer.writerow(["result_csv", result_csv])
        for plot_path in plot_paths:
            writer.writerow(["plot", plot_path])


def _plot_x_values(errors_df, start, end):
    if "source_index" in errors_df.columns:
        return errors_df.iloc[start : end + 1]["source_index"].to_numpy()
    if "t" in errors_df.columns:
        return errors_df.iloc[start : end + 1]["t"].to_numpy()
    return np.arange(start, end + 1)


def save_plots(output_dir, search_result, top_n=5):
    if "plot_context" not in search_result:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    context = search_result["plot_context"]
    errors_df = context["errors_df"]
    error_matrix = context["error_matrix"]
    thresholds = context["thresholds"]
    start_idx = context["start_idx"]
    end_idx = context["end_idx"]
    window_start = context["window_start"]
    window_end = context["window_end"]
    reference_feature = search_result["reference_feature"]
    top_features = [row["feature"] for row in search_result["results"][:top_n]]

    x_values = _plot_x_values(errors_df, window_start, window_end)
    plot_paths = []

    fig, ax = plt.subplots(figsize=(14, 5))
    reference_errors = error_matrix.iloc[window_start : window_end + 1][reference_feature]
    ax.plot(x_values, reference_errors, label=f"{reference_feature} error", color="black")
    ax.axhline(
        thresholds[reference_feature],
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.6,
        label=f"{reference_feature} threshold",
    )
    for feature in top_features:
        ax.plot(
            x_values,
            error_matrix.iloc[window_start : window_end + 1][feature],
            linewidth=1,
            alpha=0.85,
            label=feature,
        )
    ax.axvspan(_source_value(errors_df, start_idx), _source_value(errors_df, end_idx), color="tab:red", alpha=0.12)
    ax.set_title("Synchronous interval search: reference and top feature errors")
    ax.set_xlabel("source_index")
    ax.set_ylabel("absolute prediction error")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    line_path = output_dir / "synchronous_interval_errors.png"
    fig.savefig(line_path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(line_path))

    if top_features:
        heatmap_data = error_matrix.iloc[window_start : window_end + 1][top_features].T
        fig, ax = plt.subplots(figsize=(14, max(4, 0.4 * len(top_features))))
        image = ax.imshow(heatmap_data, aspect="auto", interpolation="nearest", cmap="magma")
        ax.set_title("Top synchronous feature errors")
        ax.set_xlabel("source_index")
        ax.set_ylabel("feature")
        ax.set_yticks(np.arange(len(top_features)))
        ax.set_yticklabels(top_features)
        tick_positions = np.linspace(0, len(x_values) - 1, num=min(8, len(x_values)), dtype=int)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(x_values[pos]) for pos in tick_positions], rotation=30, ha="right")
        fig.colorbar(image, ax=ax, label="absolute prediction error")
        fig.tight_layout()
        heatmap_path = output_dir / "synchronous_interval_heatmap.png"
        fig.savefig(heatmap_path, dpi=160)
        plt.close(fig)
        plot_paths.append(str(heatmap_path))

        fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(top_features))))
        rows = search_result["results"][:top_n]
        features = [row["feature"] for row in rows]
        scores = [row["sync_score"] for row in rows]
        raw_scores = [row["raw_sync_score"] for row in rows]
        ax.barh(features, scores, label="sync score", color="tab:blue")
        ax.scatter(raw_scores, features, color="tab:orange", label="raw score", zorder=3)
        ax.invert_yaxis()
        ax.set_title("Synchronous scores")
        ax.set_xlabel("score")
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(loc="lower right")
        fig.tight_layout()
        bar_path = output_dir / "synchronous_interval_scores.png"
        fig.savefig(bar_path, dpi=160)
        plt.close(fig)
        plot_paths.append(str(bar_path))

    return plot_paths


def print_results(search_result):
    if search_result["mode"] == "interval":
        print(
            f"Reference: {search_result['reference_feature']} "
            f"source_index={search_result['start_source_index']}.."
            f"{search_result['end_source_index']}"
        )
        print(
            f"Reference peak error={search_result['reference_peak_error']:.6f}, "
            f"mean error={search_result['reference_mean_error']:.6f}, "
            f"threshold={search_result['reference_threshold']:.6f}"
        )
        print(
            "Search window: "
            f"{search_result['window_start_source_index']}.."
            f"{search_result['window_end_source_index']}"
        )
        print()
        print(
            "rank feature          sync_score  raw_score  corr   peak_err  threshold  strict_pts  peak_at"
        )
        print(
            "---- ---------------  ----------  ---------  -----  --------  ---------  ----------  -------"
        )
        for rank, row in enumerate(search_result["results"], start=1):
            print(
                f"{rank:>4} {row['feature']:<15} "
                f"{row['sync_score']:>8.3f}  "
                f"{row['raw_sync_score']:>9.3f}  "
                f"{row['relation_corr']:>5.2f}  "
                f"{row['peak_error']:>8.3f}  "
                f"{row['threshold']:>9.3f}  "
                f"{row['strict_anomaly_points']:>10}  "
                f"{row['peak_source_index']}"
            )
        return

    print(
        f"Reference: {search_result['reference_feature']} "
        f"at source_index={search_result['point_source_index']} "
        f"(t={search_result['point_t']})"
    )
    print(
        f"Reference error={search_result['reference_error']:.6f}, "
        f"threshold={search_result['reference_threshold']:.6f}"
    )
    print(
        "Search window: "
        f"{search_result['window_start_source_index']}.."
        f"{search_result['window_end_source_index']}"
    )
    print()
    print("rank feature          sync_score  raw_score  corr   point_err  peak_err  threshold  pts  peak_at")
    print("---- ---------------  ----------  ---------  -----  ---------  --------  ---------  ---  -------")
    for rank, row in enumerate(search_result["results"], start=1):
        print(
            f"{rank:>4} {row['feature']:<15} "
            f"{row['sync_score']:>8.3f}  "
            f"{row['raw_sync_score']:>9.3f}  "
            f"{row['relation_corr']:>5.2f}  "
            f"{row['point_error']:>9.3f}  "
            f"{row['peak_error']:>8.3f}  "
            f"{row['threshold']:>9.3f}  "
            f"{row['anomaly_points_in_window']:>3}  "
            f"{row['peak_source_index']}"
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Synchronous anomaly search using saved GDN feature_errors[t, i]."
    )
    parser.add_argument("--feature-errors", required=True, help="CSV produced by main.py")
    parser.add_argument("--reference", required=True, help="Reference feature name")
    parser.add_argument("--dataset", default=None, help="Dataset name under data/ used for relation diagnostics")
    parser.add_argument("--point", help="source_index or t of the reference anomaly")
    parser.add_argument("--start", help="source_index or t of reference anomaly interval start")
    parser.add_argument("--end", help="source_index or t of reference anomaly interval end")
    parser.add_argument("--radius", type=int, default=0, help="Search +/- radius around point")
    parser.add_argument(
        "--threshold-quantile",
        type=float,
        default=0.99,
        help="Per-feature error quantile used as anomaly threshold",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", default="outputs/synchronous")
    parser.add_argument("--output", default=None)
    parser.add_argument("--plots", action="store_true", help="Save interval-search plots")
    return parser


def main():
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None:
            raise ValueError("--start and --end must be passed together")
        result = synchronous_search_interval(
            args.feature_errors,
            reference_feature=args.reference,
            start=args.start,
            end=args.end,
            radius=args.radius,
            threshold_quantile=args.threshold_quantile,
            top_k=args.top_k,
            dataset=args.dataset,
        )
        result_path = Path(args.output) if args.output else output_dir / "synchronous_interval.csv"
    else:
        if args.point is None:
            raise ValueError("pass either --point or --start/--end")
        result = synchronous_search_point(
            args.feature_errors,
            reference_feature=args.reference,
            point=args.point,
            radius=args.radius,
            threshold_quantile=args.threshold_quantile,
            top_k=args.top_k,
            dataset=args.dataset,
        )
        result_path = Path(args.output) if args.output else output_dir / "synchronous_point.csv"

    print_results(result)
    save_results(result_path, result)

    plot_paths = []
    if args.plots or result["mode"] == "interval":
        plot_paths = save_plots(output_dir, result, top_n=min(args.top_k, 10))

    save_metadata(output_dir / "metadata.csv", result, str(result_path), plot_paths)
    print(f"\nSaved: {result_path}")
    if plot_paths:
        print("Plots:")
        for plot_path in plot_paths:
            print(f"  {plot_path}")


if __name__ == "__main__":
    main()
