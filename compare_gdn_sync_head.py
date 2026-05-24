import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


MAIN_FEATURE = "main"
FEATURE_COLUMNS = (
    "peak_error_over_threshold",
    "strict_coverage",
    "window_coverage",
    "strict_mean_error_over_threshold",
)
DEFAULT_TRAIN_SEEDS = (1, 2, 3)
DEFAULT_TEST_SEEDS = (4, 5)
DEFAULT_KS = (5, 8, 10)
SUMMARY_PLOT_COLUMNS = (
    ("precision_at_5", "Precision@5"),
    ("recall_at_5", "Recall@5"),
    ("precision_at_8", "Precision@8"),
    ("recall_at_8", "Recall@8"),
    ("ndcg_at_5", "NDCG@5"),
    ("ndcg_at_8", "NDCG@8"),
    ("ndcg_at_10", "NDCG@10"),
)


def parse_int_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def safe_ratio(value, denominator):
    return float(value) / (float(denominator) + 1e-12)


def feature_columns(errors_df, main_feature):
    excluded = {"t", "source_index", "attack", main_feature}
    return [column for column in errors_df.columns if column not in excluded]


def to_float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def resolve_point(errors_df, point):
    point_text = str(point)

    if "source_index" in errors_df.columns:
        source_values = errors_df["source_index"].astype(str).tolist()
        if point_text in source_values:
            return source_values.index(point_text)

        numeric_point = to_float_or_none(point)
        if numeric_point is not None:
            source_numeric = pd.to_numeric(errors_df["source_index"], errors="coerce")
            matches = np.where(np.isclose(source_numeric, numeric_point, equal_nan=False))[0]
            if len(matches) > 0:
                return int(matches[0])

    if "t" in errors_df.columns:
        t_values = errors_df["t"].astype(str).tolist()
        if point_text in t_values:
            return t_values.index(point_text)

        numeric_point = to_float_or_none(point)
        if numeric_point is not None:
            t_numeric = pd.to_numeric(errors_df["t"], errors="coerce")
            matches = np.where(np.isclose(t_numeric, numeric_point, equal_nan=False))[0]
            if len(matches) > 0:
                return int(matches[0])

    point_idx = int(point)
    if point_idx < 0 or point_idx >= len(errors_df):
        raise ValueError(f"point {point} is outside feature_errors rows")
    return point_idx


def source_value(errors_df, row_idx):
    if "source_index" in errors_df.columns:
        return int(errors_df.iloc[row_idx]["source_index"])
    if "t" in errors_df.columns:
        return int(errors_df.iloc[row_idx]["t"])
    return int(row_idx)


def interval_iou(left_start, left_end, right_start, right_end):
    intersection = max(0, min(left_end, right_end) - max(left_start, right_start) + 1)
    if intersection == 0:
        return 0.0
    left_len = left_end - left_start + 1
    right_len = right_end - right_start + 1
    union = left_len + right_len - intersection
    return float(intersection) / float(union)


def load_events(path):
    events_df = pd.read_csv(path)
    events = []
    for row in events_df.to_dict("records"):
        sync_features = [
            item
            for item in str(row.get("sync_features", "")).split("|")
            if item
        ]
        events.append(
            {
                "event_id": int(row["event_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "sync_features": tuple(sync_features),
            }
        )
    return events


def match_event(interval_start, interval_end, events, iou_threshold):
    best_event = None
    best_iou = 0.0
    for event in events:
        iou = interval_iou(interval_start, interval_end, event["start"], event["end"])
        if iou > best_iou:
            best_iou = iou
            best_event = event

    if best_event is None or best_iou < iou_threshold:
        return None, best_iou
    return best_event, best_iou


def run_dir_for_seed(experiment_root, scenario, seed):
    final_path = Path(experiment_root) / "runs" / f"seed_{int(seed)}"
    if final_path.exists() or not scenario:
        return final_path
    return Path(experiment_root) / "runs" / scenario / f"seed_{int(seed)}"


def build_seed_rows(
    run_dir,
    seed,
    split,
    main_feature,
    radius,
    threshold_quantile,
    iou_threshold,
):
    feature_errors_path = run_dir / "feature_errors.csv"
    intervals_path = run_dir / "detected_main_intervals.csv"
    events_path = run_dir / "ground_truth_events.csv"

    missing = [
        str(path)
        for path in (feature_errors_path, intervals_path, events_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required benchmark output files:\n" + "\n".join(missing)
        )

    errors_df = pd.read_csv(feature_errors_path)
    intervals_df = pd.read_csv(intervals_path)
    events = load_events(events_path)
    candidates = feature_columns(errors_df, main_feature)

    error_matrix = errors_df[candidates].astype(float)
    thresholds = error_matrix.quantile(threshold_quantile)

    rows = []
    for pred_interval_id, interval in intervals_df.iterrows():
        interval_start = int(interval["interval_start"])
        interval_end = int(interval["interval_end"])
        event, best_iou = match_event(
            interval_start,
            interval_end,
            events,
            iou_threshold,
        )
        is_matched_event = int(event is not None)
        matched_event_id = event["event_id"] if event else ""
        true_features = set(event["sync_features"]) if event else set()

        strict_start_idx = resolve_point(errors_df, interval_start)
        strict_end_idx = resolve_point(errors_df, interval_end)
        if strict_end_idx < strict_start_idx:
            raise ValueError(
                f"interval_end < interval_start after alignment in {intervals_path}: "
                f"{interval_start}..{interval_end}"
            )

        window_start_idx = max(0, strict_start_idx - int(radius))
        window_end_idx = min(len(errors_df) - 1, strict_end_idx + int(radius))
        strict_len = strict_end_idx - strict_start_idx + 1
        window_len = window_end_idx - window_start_idx + 1

        for feature in candidates:
            threshold = float(thresholds[feature])
            strict_errors = error_matrix.iloc[strict_start_idx : strict_end_idx + 1][feature]
            window_errors = error_matrix.iloc[window_start_idx : window_end_idx + 1][feature]

            peak_error = float(window_errors.max())
            strict_mean_error = float(strict_errors.mean())
            strict_anomaly_points = int((strict_errors > threshold).sum())
            window_anomaly_points = int((window_errors > threshold).sum())
            strict_coverage = safe_ratio(strict_anomaly_points, strict_len)
            window_coverage = safe_ratio(window_anomaly_points, window_len)

            rows.append(
                {
                    "seed": int(seed),
                    "split": split,
                    "run_dir": str(run_dir),
                    "pred_interval_id": int(pred_interval_id),
                    "interval_start": interval_start,
                    "interval_end": interval_end,
                    "strict_start_index": source_value(errors_df, strict_start_idx),
                    "strict_end_index": source_value(errors_df, strict_end_idx),
                    "window_start_index": source_value(errors_df, window_start_idx),
                    "window_end_index": source_value(errors_df, window_end_idx),
                    "matched_event_id": matched_event_id,
                    "best_iou": float(best_iou),
                    "is_matched_event": is_matched_event,
                    "feature": feature,
                    "is_true_sync_feature": int(feature in true_features),
                    "peak_error_over_threshold": safe_ratio(peak_error, threshold),
                    "strict_coverage": strict_coverage,
                    "window_coverage": window_coverage,
                    "strict_mean_error_over_threshold": safe_ratio(strict_mean_error, threshold),
                }
            )

    return rows


def build_dataset(
    experiment_root,
    scenario,
    train_seeds,
    test_seeds,
    main_feature,
    radius,
    threshold_quantile,
    iou_threshold,
):
    rows = []
    for seed in train_seeds:
        rows.extend(
            build_seed_rows(
                run_dir_for_seed(experiment_root, scenario, seed),
                seed,
                "train",
                main_feature,
                radius,
                threshold_quantile,
                iou_threshold,
            )
        )
    for seed in test_seeds:
        rows.extend(
            build_seed_rows(
                run_dir_for_seed(experiment_root, scenario, seed),
                seed,
                "test",
                main_feature,
                radius,
                threshold_quantile,
                iou_threshold,
            )
        )

    dataset = pd.DataFrame(rows)
    if dataset.empty:
        raise ValueError("No rows were built. Check experiment root, seeds, and detected intervals.")
    return dataset


def add_rank_columns(predictions, ks):
    predictions = predictions.copy()
    predictions["gdn_baseline_score"] = predictions["peak_error_over_threshold"].astype(float)

    for score_col, rank_col in (
        ("gdn_baseline_score", "gdn_baseline_rank"),
        ("logistic_sync_score", "logistic_sync_head_rank"),
        ("boosting_sync_score", "boosting_sync_head_rank"),
    ):
        predictions[rank_col] = 0
        for _, group in predictions.groupby(["seed", "pred_interval_id"], sort=False):
            ranked_index = group.sort_values(
                [score_col, "feature"],
                ascending=[False, True],
                kind="mergesort",
            ).index
            predictions.loc[ranked_index, rank_col] = np.arange(1, len(ranked_index) + 1)

    for k in ks:
        predictions[f"gdn_baseline_top_{k}"] = (
            predictions["gdn_baseline_rank"].astype(int) <= int(k)
        ).astype(int)
        predictions[f"logistic_sync_head_top_{k}"] = (
            predictions["logistic_sync_head_rank"].astype(int) <= int(k)
        ).astype(int)
        predictions[f"boosting_sync_head_top_{k}"] = (
            predictions["boosting_sync_head_rank"].astype(int) <= int(k)
        ).astype(int)

    return predictions


def ranking_metrics(ranked_features, true_features, k):
    true_set = set(true_features)
    top_k = ranked_features[:k]
    hits = [1 if feature in true_set else 0 for feature in top_k]

    precision_at_k = float(sum(hits)) / float(k) if k else 0.0
    recall_at_k = float(sum(hits)) / float(len(true_set)) if true_set else 0.0
    hit_at_k = 1.0 if any(hits) else 0.0

    mrr = 0.0
    for rank, feature in enumerate(ranked_features, start=1):
        if feature in true_set:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, hit in enumerate(hits, start=1):
        dcg += hit / np.log2(rank + 1)
    ideal_hits = min(k, len(true_set))
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    return {
        f"precision_at_{k}": precision_at_k,
        f"recall_at_{k}": recall_at_k,
        f"hit_at_{k}": hit_at_k,
        f"ndcg_at_{k}": ndcg_at_k,
        "mrr": mrr,
    }


def summarize_method(predictions, method_name, score_col, ks):
    per_interval_rows = []
    for (seed, pred_interval_id), group in predictions.groupby(["seed", "pred_interval_id"], sort=False):
        sorted_group = group.sort_values(
            [score_col, "feature"],
            ascending=[False, True],
            kind="mergesort",
        )
        ranked_features = sorted_group["feature"].tolist()
        true_features = sorted_group.loc[
            sorted_group["is_true_sync_feature"].astype(int) == 1,
            "feature",
        ].tolist()

        row = {
            "method": method_name,
            "seed": int(seed),
            "pred_interval_id": int(pred_interval_id),
            "num_candidates": int(len(sorted_group)),
            "num_true_sync_features": int(len(true_features)),
        }
        for k in ks:
            row.update(ranking_metrics(ranked_features, true_features, int(k)))
        per_interval_rows.append(row)

    per_interval = pd.DataFrame(per_interval_rows)
    summary = {
        "method": method_name,
        "num_test_intervals": int(len(per_interval)),
        "num_test_rows": int(len(predictions)),
    }
    for k in ks:
        for metric in (
            f"precision_at_{k}",
            f"recall_at_{k}",
            f"hit_at_{k}",
            f"ndcg_at_{k}",
        ):
            summary[metric] = float(per_interval[metric].mean()) if metric in per_interval else 0.0
    summary["mrr"] = float(per_interval["mrr"].mean()) if "mrr" in per_interval else 0.0
    return summary


def build_rankings(predictions, score_col, rank_col, score_output_col):
    test_predictions = predictions[predictions["split"] == "test"].copy()
    ranking = test_predictions.sort_values(
        ["seed", "pred_interval_id", rank_col],
        ascending=[True, True, True],
        kind="mergesort",
    )
    ranking = ranking.rename(columns={score_col: score_output_col})
    columns = [
        "seed",
        "pred_interval_id",
        "matched_event_id",
        "best_iou",
        "is_matched_event",
        "rank",
        "feature",
        "is_true_sync_feature",
        score_output_col,
    ]
    ranking["rank"] = ranking[rank_col].astype(int)
    return ranking[columns]


def write_logistic_coefficients(model, output_path):
    rows = [
        {
            "term": "intercept",
            "coefficient": float(model.intercept_[0]),
        }
    ]
    rows.extend(
        {
            "term": feature,
            "coefficient": float(coef),
        }
        for feature, coef in zip(FEATURE_COLUMNS, model.coef_[0])
    )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def write_boosting_feature_importances(model, x, y, output_path):
    result = permutation_importance(
        model,
        x,
        y,
        scoring="roc_auc",
        n_repeats=10,
        random_state=0,
    )
    rows = [
        {
            "feature": feature,
            "importance_mean": float(mean),
            "importance_std": float(std),
        }
        for feature, mean, std in zip(
            FEATURE_COLUMNS,
            result.importances_mean,
            result.importances_std,
        )
    ]
    pd.DataFrame(rows).sort_values("importance_mean", ascending=False).to_csv(
        output_path,
        index=False,
    )


def metric_k(column):
    try:
        return int(str(column).rsplit("_", 1)[1])
    except (TypeError, ValueError):
        return -1


def summary_plot_columns(summary):
    columns = [("method", "Method")]
    for column, label in SUMMARY_PLOT_COLUMNS:
        if column in summary.columns:
            columns.append((column, label))
    if "mrr" in summary.columns:
        columns.append(("mrr", "MRR"))
    return columns


def plot_methods_comparison_summary(summary, output_path):
    available_columns = summary_plot_columns(summary)
    display = summary[[column for column, _ in available_columns]].copy()
    display.columns = [label for _, label in available_columns]

    for column in display.columns:
        if column == "Method":
            continue
        display[column] = pd.to_numeric(display[column], errors="coerce").map(
            lambda value: "" if pd.isna(value) else f"{float(value):.3f}"
        )

    row_count = max(1, len(display))
    col_count = max(1, len(display.columns))
    fig_width = max(12.0, 1.25 * col_count)
    fig_height = max(3.0, 0.58 * row_count + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(
        "GDN Sync Methods Comparison",
        fontsize=18,
        fontweight="bold",
        pad=18,
    )

    first_col_width = 0.23
    other_width = (1.0 - first_col_width) / max(1, col_count - 1)
    col_widths = [first_col_width] + [other_width] * (col_count - 1)
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.45)

    header_color = "#1f2937"
    even_color = "#f8fafc"
    odd_color = "#eef2f7"
    best_color = "#bbf7d0"

    numeric_best = {}
    for source_column, label in available_columns:
        if source_column == "method":
            continue
        values = pd.to_numeric(summary[source_column], errors="coerce")
        numeric_best[label] = float(values.max()) if values.notna().any() else None

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.7)
        if row_idx == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold")
            continue

        base_color = even_color if row_idx % 2 == 0 else odd_color
        cell.set_facecolor(base_color)
        if col_idx == 0:
            cell.set_text_props(weight="bold")
            continue

        label = display.columns[col_idx]
        source_column = available_columns[col_idx][0]
        raw_value = pd.to_numeric(summary.iloc[row_idx - 1][source_column], errors="coerce")
        best_value = numeric_best.get(label)
        if best_value is not None and pd.notna(raw_value) and np.isclose(float(raw_value), best_value):
            cell.set_facecolor(best_color)
            cell.set_text_props(weight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args):
    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_seeds = parse_int_list(args.train_seeds) or list(DEFAULT_TRAIN_SEEDS)
    test_seeds = parse_int_list(args.test_seeds) or list(DEFAULT_TEST_SEEDS)
    ks = parse_int_list(args.ks) or list(DEFAULT_KS)

    dataset = build_dataset(
        experiment_root=experiment_root,
        scenario=args.scenario,
        train_seeds=train_seeds,
        test_seeds=test_seeds,
        main_feature=args.main_feature,
        radius=args.radius,
        threshold_quantile=args.threshold_quantile,
        iou_threshold=args.iou_threshold,
    )
    dataset_path = output_dir / "learned_sync_head_dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    train_df = dataset[dataset["split"] == "train"].copy()
    test_df = dataset[dataset["split"] == "test"].copy()
    if train_df.empty:
        raise SystemExit("Cannot train learned sync head: no train rows were built.")
    if test_df.empty:
        raise SystemExit("Cannot evaluate methods: no test rows were built.")

    y_train = train_df["is_true_sync_feature"].astype(int)
    classes = sorted(y_train.unique().tolist())
    if len(classes) < 2:
        raise SystemExit(
            "Cannot train learned sync head: train seeds contain only one target class.\n"
            "Need both positive and negative examples in is_true_sync_feature."
        )

    scaler = StandardScaler()
    logistic_model = LogisticRegression(class_weight="balanced", max_iter=1000)
    x_train = scaler.fit_transform(train_df[list(FEATURE_COLUMNS)].astype(float))
    logistic_model.fit(x_train, y_train)

    boosting_model = HistGradientBoostingClassifier(
        class_weight="balanced",
        random_state=0,
        max_iter=80,
        max_leaf_nodes=5,
        min_samples_leaf=20,
        learning_rate=0.05,
        l2_regularization=1.0,
    )
    x_train_raw = train_df[list(FEATURE_COLUMNS)].astype(float)
    boosting_model.fit(x_train_raw, y_train)

    predictions = dataset.copy()
    x_all = scaler.transform(predictions[list(FEATURE_COLUMNS)].astype(float))
    logistic_positive_class_index = list(logistic_model.classes_).index(1)
    predictions["logistic_sync_score"] = logistic_model.predict_proba(x_all)[
        :,
        logistic_positive_class_index,
    ]
    boosting_positive_class_index = list(boosting_model.classes_).index(1)
    predictions["boosting_sync_score"] = boosting_model.predict_proba(
        predictions[list(FEATURE_COLUMNS)].astype(float)
    )[:, boosting_positive_class_index]
    predictions = add_rank_columns(predictions, ks)

    predictions_path = output_dir / "learned_sync_head_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    write_logistic_coefficients(logistic_model, output_dir / "logistic_sync_head_coefficients.csv")
    write_boosting_feature_importances(
        boosting_model,
        x_train_raw,
        y_train,
        output_dir / "boosting_sync_head_feature_importances.csv",
    )

    gdn_rankings = build_rankings(
        predictions,
        score_col="gdn_baseline_score",
        rank_col="gdn_baseline_rank",
        score_output_col="gdn_baseline_score",
    )
    logistic_rankings = build_rankings(
        predictions,
        score_col="logistic_sync_score",
        rank_col="logistic_sync_head_rank",
        score_output_col="logistic_sync_score",
    )
    boosting_rankings = build_rankings(
        predictions,
        score_col="boosting_sync_score",
        rank_col="boosting_sync_head_rank",
        score_output_col="boosting_sync_score",
    )
    gdn_rankings.to_csv(output_dir / "gdn_baseline_rankings.csv", index=False)
    logistic_rankings.to_csv(output_dir / "logistic_sync_head_rankings.csv", index=False)
    boosting_rankings.to_csv(output_dir / "boosting_sync_head_rankings.csv", index=False)

    test_predictions = predictions[predictions["split"] == "test"].copy()
    summary_rows = [
        summarize_method(test_predictions, "GDN baseline", "gdn_baseline_score", ks),
        summarize_method(
            test_predictions,
            "GDN + logistic sync head",
            "logistic_sync_score",
            ks,
        ),
        summarize_method(
            test_predictions,
            "GDN + gradient boosting sync head",
            "boosting_sync_score",
            ks,
        ),
    ]
    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "methods_comparison_summary.csv"
    summary_png_path = output_dir / "methods_comparison_summary.png"
    summary.to_csv(summary_path, index=False)
    plot_methods_comparison_summary(summary, summary_png_path)

    print("GDN sync head comparison finished.")
    print(f"Dataset: {dataset_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Summary: {summary_path}")
    print(f"Summary PNG: {summary_png_path}")
    print("Summary table:")
    print(summary.to_string(index=False))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Compare normalized GDN baseline with a learned sync head."
    )
    parser.add_argument("--experiment-root", default=str(Path("outputs") / "gdn_sync_experiment"))
    parser.add_argument(
        "--scenario",
        default="",
        help="Optional legacy scenario folder, for old outputs shaped as runs/<scenario>/seed_<seed>.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-seeds", default="1,2,3")
    parser.add_argument("--test-seeds", default="4,5")
    parser.add_argument("--main-feature", default=MAIN_FEATURE)
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument("--ks", default="5,8,10")
    return parser


def main():
    try:
        run(build_parser().parse_args())
    except SystemExit:
        raise
    except Exception as exc:
        print(f"compare_gdn_sync_head.py failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
