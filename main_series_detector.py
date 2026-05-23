import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from synchronous_anomaly_search import synchronous_search_interval


def _load_prophet():
    try:
        from prophet import Prophet
    except ImportError as exc:
        raise ImportError(
            "Prophet is required for main-series anomaly detection. "
            "Install it with: pip install prophet"
        ) from exc

    return Prophet


def _prepare_timestamps(timestamps, length):
    if timestamps is None:
        original_time = pd.Series(np.arange(length), name="original_time")
    else:
        if len(timestamps) != length:
            raise ValueError(
                f"timestamps length {len(timestamps)} does not match series length {length}"
            )
        original_time = pd.Series(list(timestamps), name="original_time")

    numeric_time = pd.to_numeric(original_time, errors="coerce")
    if numeric_time.notna().all():
        ds = pd.to_datetime(numeric_time, unit="D", origin="unix")
    else:
        ds = pd.to_datetime(original_time, errors="coerce")
        if ds.isna().any():
            ds = pd.date_range("1970-01-01", periods=length, freq="D")

    return original_time, pd.Series(ds, name="ds")


def detect_main_anomalies_prophet(
    series,
    timestamps=None,
    interval_width=0.99,
    min_interval_length=1,
    random_seed=0,
):
    Prophet = _load_prophet()

    values = pd.Series(series, name="y").astype(float).reset_index(drop=True)
    original_time, ds = _prepare_timestamps(timestamps, len(values))

    prophet_df = pd.DataFrame(
        {
            "original_time": original_time,
            "ds": ds,
            "y": values,
        }
    )

    fit_df = prophet_df[["ds", "y"]].dropna()
    if len(fit_df) < 2:
        raise ValueError("Prophet needs at least two non-NaN observations")

    rng_state = np.random.get_state()
    try:
        if random_seed is not None:
            np.random.seed(int(random_seed))
        model = Prophet(interval_width=interval_width)
        model.fit(fit_df)
        forecast = model.predict(prophet_df[["ds"]])
    finally:
        np.random.set_state(rng_state)
    result = prophet_df.copy()
    result["yhat"] = forecast["yhat"].to_numpy()
    result["yhat_lower"] = forecast["yhat_lower"].to_numpy()
    result["yhat_upper"] = forecast["yhat_upper"].to_numpy()
    result["is_anomaly"] = (result["y"] > result["yhat_upper"]) | (
        result["y"] < result["yhat_lower"]
    )

    if min_interval_length > 1:
        intervals = anomaly_points_to_intervals(
            result,
            time_col="original_time",
            flag_col="is_anomaly",
            max_gap=1,
            min_interval_length=min_interval_length,
        )
        keep_times = set()
        for _, interval in intervals.iterrows():
            mask = (result["original_time"] >= interval["interval_start"]) & (
                result["original_time"] <= interval["interval_end"]
            )
            keep_times.update(result.loc[mask, "original_time"].tolist())
        result["is_anomaly"] = result["is_anomaly"] & result["original_time"].isin(
            keep_times
        )

    return result[
        [
            "original_time",
            "ds",
            "y",
            "yhat",
            "yhat_lower",
            "yhat_upper",
            "is_anomaly",
        ]
    ]


def _time_distance(left, right):
    left_num = pd.to_numeric(pd.Series([left]), errors="coerce").iloc[0]
    right_num = pd.to_numeric(pd.Series([right]), errors="coerce").iloc[0]
    if pd.notna(left_num) and pd.notna(right_num):
        return float(right_num) - float(left_num)

    left_dt = pd.to_datetime(pd.Series([left]), errors="coerce").iloc[0]
    right_dt = pd.to_datetime(pd.Series([right]), errors="coerce").iloc[0]
    if pd.notna(left_dt) and pd.notna(right_dt):
        return (right_dt - left_dt).total_seconds() / 86400.0

    return 1.0


def _interval_length(start, end, num_points):
    distance = _time_distance(start, end)
    if np.isfinite(distance):
        return distance + 1
    return num_points


def anomaly_points_to_intervals(
    anomaly_df,
    time_col="original_time",
    flag_col="is_anomaly",
    max_gap=1,
    min_interval_length=1,
):
    anomaly_points = anomaly_df.loc[anomaly_df[flag_col].astype(bool), time_col].tolist()
    if not anomaly_points:
        return pd.DataFrame(
            columns=["interval_start", "interval_end", "length", "num_points"]
        )

    intervals = []
    start = anomaly_points[0]
    prev = anomaly_points[0]
    num_points = 1

    for current in anomaly_points[1:]:
        gap = _time_distance(prev, current)
        if gap <= max_gap:
            prev = current
            num_points += 1
            continue

        length = _interval_length(start, prev, num_points)
        if length >= min_interval_length:
            intervals.append(
                {
                    "interval_start": start,
                    "interval_end": prev,
                    "length": length,
                    "num_points": num_points,
                }
            )

        start = current
        prev = current
        num_points = 1

    length = _interval_length(start, prev, num_points)
    if length >= min_interval_length:
        intervals.append(
            {
                "interval_start": start,
                "interval_end": prev,
                "length": length,
                "num_points": num_points,
            }
        )

    return pd.DataFrame(
        intervals, columns=["interval_start", "interval_end", "length", "num_points"]
    )


def _load_main_series(dataset, data_split, main_feature):
    data_path = Path("data") / dataset / f"{data_split}.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = pd.read_csv(data_path, sep=",", index_col=0)
    if main_feature not in data.columns:
        raise ValueError(
            f"Feature {main_feature!r} not found in {data_path}. "
            f"Available columns: {list(data.columns)}"
        )

    return data.index.tolist(), data[main_feature]


def _feature_error_bounds(feature_errors_path):
    feature_errors = pd.read_csv(feature_errors_path)
    if "source_index" not in feature_errors.columns:
        return None, None

    source_index = pd.to_numeric(feature_errors["source_index"], errors="coerce")
    source_index = source_index.dropna()
    if source_index.empty:
        return None, None

    return float(source_index.min()), float(source_index.max())


def _clip_interval_to_feature_errors(start, end, feature_errors_path):
    min_source, max_source = _feature_error_bounds(feature_errors_path)
    if min_source is None or max_source is None:
        return start, end

    start_num = pd.to_numeric(pd.Series([start]), errors="coerce").iloc[0]
    end_num = pd.to_numeric(pd.Series([end]), errors="coerce").iloc[0]
    if pd.isna(start_num) or pd.isna(end_num):
        return start, end

    clipped_start = max(float(start_num), min_source)
    clipped_end = min(float(end_num), max_source)
    if clipped_end < clipped_start:
        return None, None

    return clipped_start, clipped_end


def _save_sync_results(path, rows):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = [
            "interval_id",
            "interval_start",
            "interval_end",
            "feature",
            "sync_score",
        ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_prophet_then_synchrony(
    dataset,
    main_feature,
    feature_errors_path,
    output_dir="outputs",
    data_split="test",
    interval_width=0.99,
    max_gap=1,
    min_interval_length=1,
    radius=0,
    threshold_quantile=0.99,
    top_k=20,
):
    timestamps, main_series = _load_main_series(dataset, data_split, main_feature)
    anomaly_df = detect_main_anomalies_prophet(
        main_series,
        timestamps=timestamps,
        interval_width=interval_width,
        min_interval_length=min_interval_length,
    )
    intervals = anomaly_points_to_intervals(
        anomaly_df,
        time_col="original_time",
        flag_col="is_anomaly",
        max_gap=max_gap,
        min_interval_length=min_interval_length,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anomaly_points_path = output_dir / "main_anomaly_points.csv"
    intervals_path = output_dir / "main_anomaly_intervals.csv"
    sync_path = output_dir / "sync_results_by_interval.csv"

    anomaly_df.to_csv(anomaly_points_path, index=False)
    intervals.to_csv(intervals_path, index=False)

    sync_rows = []
    for interval_id, interval in intervals.iterrows():
        raw_start = interval["interval_start"]
        raw_end = interval["interval_end"]
        start, end = _clip_interval_to_feature_errors(raw_start, raw_end, feature_errors_path)
        if start is None or end is None:
            continue

        sync_result = synchronous_search_interval(
            feature_errors_path,
            reference_feature=main_feature,
            start=start,
            end=end,
            radius=radius,
            threshold_quantile=threshold_quantile,
            top_k=top_k,
            dataset=dataset,
        )

        for rank, row in enumerate(sync_result["results"], start=1):
            clean_row = {
                "interval_id": interval_id,
                "rank": rank,
                "interval_start": raw_start,
                "interval_end": raw_end,
                "clipped_start": start,
                "clipped_end": end,
            }
            clean_row.update(row)
            sync_rows.append(clean_row)

    _save_sync_results(sync_path, sync_rows)

    return {
        "anomaly_points": anomaly_df,
        "intervals": intervals,
        "sync_rows": sync_rows,
        "anomaly_points_path": anomaly_points_path,
        "intervals_path": intervals_path,
        "sync_path": sync_path,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Detect anomalies in a main series with Prophet, then run GDN-based "
            "synchronous interval search for every detected interval."
        )
    )
    parser.add_argument("--dataset", default="msl")
    parser.add_argument("--main-feature", required=True)
    parser.add_argument("--data-split", default="test", choices=["train", "test"])
    parser.add_argument("--feature-errors", default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--interval-width", type=float, default=0.99)
    parser.add_argument("--max-gap", type=float, default=1)
    parser.add_argument("--min-interval-length", type=float, default=1)
    parser.add_argument("--radius", type=int, default=0)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    parser.add_argument("--top-k", type=int, default=20)
    return parser


def main():
    args = build_parser().parse_args()
    feature_errors_path = args.feature_errors or (
        Path("outputs") / args.dataset / "feature_errors.csv"
    )
    if not Path(feature_errors_path).exists():
        raise FileNotFoundError(
            f"feature_errors file not found: {feature_errors_path}. "
            "Run GDN inference first, for example with run_relational_experiment.ps1 "
            "or main.py with -feature_errors_path."
        )

    result = run_prophet_then_synchrony(
        dataset=args.dataset,
        main_feature=args.main_feature,
        feature_errors_path=feature_errors_path,
        output_dir=args.output_dir,
        data_split=args.data_split,
        interval_width=args.interval_width,
        max_gap=args.max_gap,
        min_interval_length=args.min_interval_length,
        radius=args.radius,
        threshold_quantile=args.threshold_quantile,
        top_k=args.top_k,
    )

    print(f"Saved anomaly points: {result['anomaly_points_path']}")
    print(f"Saved intervals: {result['intervals_path']}")
    print(f"Saved synchrony results: {result['sync_path']}")
    print(f"Intervals detected: {len(result['intervals'])}")
    print(f"Synchrony rows: {len(result['sync_rows'])}")


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc
