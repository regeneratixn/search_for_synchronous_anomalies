import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from main_series_detector import anomaly_points_to_intervals, detect_main_anomalies_prophet
from synchronous_anomaly_search import synchronous_search_interval


MAIN_FEATURE = "main"
DEFAULT_DATASET = "synthetic_sync"
DEFAULT_OUTPUT_DIR = Path("outputs") / "synthetic_benchmark"
BASE_SYNC_FEATURES = ("sync_fast", "sync_slow", "sync_inverse", "sync_subtle")
DECOY_FEATURES = ("decoy_early", "decoy_late")
BASE_FEATURE_COUNT = 1 + len(BASE_SYNC_FEATURES) + len(DECOY_FEATURES)
SCENARIO_SYNC_AMPLITUDE_SCALE = {
    "easy": 1.30,
    "medium": 1.00,
    "hard": 0.65,
}
BENCHMARK_KINDS = ("additive", "relational", "relational_latent")
MAIN_METRICS_TABLE_ROWS = (
    ("Main detector", "interval_precision", "Matched detected main intervals / all detected intervals."),
    ("Main detector", "interval_recall", "Matched true main events / all true main events."),
    ("Main detector", "interval_f1", "Harmonic mean of interval precision and recall."),
    ("Main detector", "mean_best_iou", "Mean best IoU between detected and true main intervals."),
)


def _metric_rows_for_top_k(top_k):
    top_k = int(top_k)
    return MAIN_METRICS_TABLE_ROWS + (
        ("Synchrony ranking", f"mean_precision_at_{top_k}", f"Mean share of top-{top_k} candidates that are true sync features."),
        ("Synchrony ranking", f"mean_recall_at_{top_k}", f"Mean share of true sync features recovered in top-{top_k}."),
        ("Synchrony ranking", f"mean_hit_at_{top_k}", f"Mean indicator that top-{top_k} contains at least one true sync feature."),
        ("Synchrony ranking", "mean_mrr", "Mean reciprocal rank of the first true sync feature."),
        ("Synchrony ranking", f"mean_ndcg_at_{top_k}", f"Mean NDCG@{top_k} for sync-feature ranking quality."),
        ("End-to-end", f"event_recall_at_{top_k}", f"Mean per-event recall@{top_k} over true main anomaly events."),
        ("End-to-end", f"event_hit_rate_at_{top_k}", f"Share of events with at least one true sync feature in top-{top_k}."),
    )


@dataclass
class SyntheticEvent:
    event_id: int
    start: int
    end: int
    sync_features: tuple
    offsets: dict


def _json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _canonical_specs(specs):
    return json.dumps(_json_safe(specs), sort_keys=True)


def _assert_same_generation_specs(train_sync_specs, test_sync_specs, train_noise_specs, test_noise_specs):
    if _canonical_specs(train_sync_specs) != _canonical_specs(test_sync_specs):
        raise ValueError("train and test sync_specs differ")
    if _canonical_specs(train_noise_specs) != _canonical_specs(test_noise_specs):
        raise ValueError("train and test noise_specs differ")


def _scenario_scale(scenario, sync_amplitude_scale=None):
    scenario = str(scenario).lower()
    if scenario not in SCENARIO_SYNC_AMPLITUDE_SCALE:
        allowed = ", ".join(SCENARIO_SYNC_AMPLITUDE_SCALE)
        raise ValueError(f"Unknown scenario {scenario!r}. Allowed scenarios: {allowed}")
    if sync_amplitude_scale is not None:
        return float(sync_amplitude_scale)
    return SCENARIO_SYNC_AMPLITUDE_SCALE[scenario]


def _make_latent(length, rng):
    t = np.arange(length)
    slow = np.sin(2 * np.pi * t / 160.0)
    medium = 0.55 * np.sin(2 * np.pi * t / 47.0 + 0.8)
    drift = 0.0015 * t
    noise = rng.normal(0.0, 0.12, length)
    return slow + medium + drift + noise


def _make_noise_specs(noise_count, rng):
    return [
        {
            "weak_latent": rng.uniform(-0.22, 0.22),
            "weak_aux": rng.uniform(-0.18, 0.18),
            "period": rng.uniform(35.0, 120.0),
            "phase": rng.uniform(0.0, 2 * np.pi),
        }
        for _ in range(noise_count)
    ]


def _make_sync_specs(extra_sync_count, rng):
    specs = []
    for idx in range(extra_sync_count):
        specs.append(
            {
                "name": f"sync_extra_{idx + 1:03d}",
                "latent_weight": rng.uniform(-0.90, 0.90),
                "aux_weight": rng.uniform(-0.35, 0.35),
                "period": rng.uniform(45.0, 140.0),
                "phase": rng.uniform(0.0, 2 * np.pi),
                "noise": rng.uniform(0.10, 0.18),
                "amplitude": rng.uniform(2.4, 3.8),
                "sign": rng.choice([-1.0, 1.0]),
            }
        )
    return specs


def _specialize_relational_sync_specs(sync_specs, sync_features_per_event, rng):
    selected_extra_count = max(0, int(sync_features_per_event) - len(BASE_SYNC_FEATURES))
    for idx, spec in enumerate(sync_specs):
        if idx < selected_extra_count:
            sign = rng.choice([-1.0, 1.0])
            spec["latent_weight"] = sign * rng.uniform(0.90, 1.15)
            spec["aux_weight"] = rng.uniform(-0.08, 0.08)
            spec["noise"] = rng.uniform(0.04, 0.08)
        else:
            spec["latent_weight"] = rng.uniform(-0.06, 0.06)
            spec["aux_weight"] = rng.uniform(-0.08, 0.08)
            spec["noise"] = rng.uniform(0.18, 0.28)
    return sync_specs


def _sync_amplitude(feature, sync_specs):
    base_amplitudes = {
        "sync_fast": 3.9,
        "sync_slow": 3.3,
        "sync_inverse": -3.7,
        "sync_subtle": 2.7,
    }
    if feature in base_amplitudes:
        return base_amplitudes[feature]

    for spec in sync_specs:
        if spec["name"] == feature:
            return spec["sign"] * spec["amplitude"]

    return 3.0


def _make_clean_frame(length, rng, num_features=50, sync_specs=None, noise_specs=None):
    t = np.arange(length)
    latent = _make_latent(length, rng)
    aux = np.sin(2 * np.pi * t / 91.0 + 1.4) + rng.normal(0.0, 0.08, length)
    if sync_specs is None:
        sync_specs = []

    data = {
        MAIN_FEATURE: latent + rng.normal(0.0, 0.10, length),
        "sync_fast": 0.92 * latent + 0.12 * aux + rng.normal(0.0, 0.10, length),
        "sync_slow": 0.72 * np.roll(latent, 2) + 0.25 * aux + rng.normal(0.0, 0.13, length),
        "sync_inverse": -0.85 * latent + rng.normal(0.0, 0.12, length),
        "sync_subtle": 0.48 * latent + 0.42 * aux + rng.normal(0.0, 0.16, length),
        "decoy_early": 0.20 * latent + rng.normal(0.0, 0.38, length),
        "decoy_late": -0.15 * latent + rng.normal(0.0, 0.38, length),
    }

    for spec in sync_specs:
        data[spec["name"]] = (
            spec["latent_weight"] * latent
            + spec["aux_weight"] * aux
            + 0.20 * np.sin(2 * np.pi * t / spec["period"] + spec["phase"])
            + rng.normal(0.0, spec["noise"], length)
        )

    if noise_specs is None:
        noise_specs = _make_noise_specs(num_features - len(data), rng)

    for idx, spec in enumerate(noise_specs):
        data[f"noise_{idx + 1}"] = (
            spec["weak_latent"] * latent
            + spec["weak_aux"] * aux
            + 0.28 * np.sin(2 * np.pi * t / spec["period"] + spec["phase"])
            + rng.normal(0.0, 0.14, length)
        )

    return pd.DataFrame(data)


def _default_events(
    test_length,
    sync_feature_pool=None,
    num_events=3,
    sync_features_per_event=3,
    rng=None,
):
    if sync_feature_pool is None:
        anchors = [
            (int(test_length * 0.20), int(test_length * 0.20) + 36),
            (int(test_length * 0.48), int(test_length * 0.48) + 42),
            (int(test_length * 0.77), int(test_length * 0.77) + 38),
        ]
        return [
            SyntheticEvent(
                event_id=1,
                start=anchors[0][0],
                end=anchors[0][1],
                sync_features=("sync_fast", "sync_slow", "sync_inverse"),
                offsets={"sync_fast": 0, "sync_slow": 3, "sync_inverse": -2},
            ),
            SyntheticEvent(
                event_id=2,
                start=anchors[1][0],
                end=anchors[1][1],
                sync_features=("sync_fast", "sync_subtle"),
                offsets={"sync_fast": 1, "sync_subtle": -4},
            ),
            SyntheticEvent(
                event_id=3,
                start=anchors[2][0],
                end=anchors[2][1],
                sync_features=("sync_slow", "sync_inverse", "sync_subtle"),
                offsets={"sync_slow": 0, "sync_inverse": 5, "sync_subtle": 2},
            ),
        ]

    if rng is None:
        rng = np.random.default_rng(0)

    sync_feature_pool = list(sync_feature_pool)
    num_events = max(1, int(num_events))
    sync_features_per_event = max(
        1,
        min(int(sync_features_per_event), len(sync_feature_pool)),
    )

    if num_events == 1:
        centers = np.array([int(test_length * 0.50)])
    else:
        centers = np.linspace(int(test_length * 0.12), int(test_length * 0.88), num_events)
    base_length = max(24, min(48, int(test_length / max(num_events * 3, 1))))
    step = max(1, sync_features_per_event // 2)
    events = []

    for event_idx, center in enumerate(centers, start=1):
        length = base_length + int(rng.integers(-5, 6))
        start = int(round(center - length / 2))
        start = max(10, min(test_length - length - 2, start))
        end = start + length - 1

        pool_start = ((event_idx - 1) * step) % len(sync_feature_pool)
        selected = [
            sync_feature_pool[(pool_start + offset) % len(sync_feature_pool)]
            for offset in range(sync_features_per_event)
        ]
        offsets = {
            feature: int(rng.integers(-5, 6))
            for feature in selected
        }
        events.append(
            SyntheticEvent(
                event_id=event_idx,
                start=start,
                end=end,
                sync_features=tuple(selected),
                offsets=offsets,
            )
        )

    return events


def _pulse(length, amplitude, rng):
    x = np.linspace(-1.0, 1.0, length)
    envelope = 0.55 + 0.45 * np.exp(-(x**2) / 0.18)
    wobble = 1.0 + 0.08 * np.sin(np.linspace(0.0, 3 * np.pi, length))
    return amplitude * envelope * wobble + rng.normal(0.0, abs(amplitude) * 0.04, length)


def _clip_interval(start, end, length):
    clipped_start = max(0, int(start))
    clipped_end = min(length - 1, int(end))
    if clipped_end < clipped_start:
        return None
    return clipped_start, clipped_end


def _interval_overlap_size(left_start, left_end, right_start, right_end):
    return max(0, min(int(left_end), int(right_end)) - max(int(left_start), int(right_start)) + 1)


def _expanded_event_windows(events, radius, length):
    windows = []
    for event in events:
        interval = _clip_interval(event.start - radius, event.end + radius, length)
        if interval is not None:
            windows.append(interval)
    return windows


def _overlaps_any_window(start, end, windows):
    return any(
        _interval_overlap_size(start, end, window_start, window_end) > 0
        for window_start, window_end in windows
    )


def _place_interval_outside_windows(preferred_start, interval_length, total_length, windows):
    interval_length = int(interval_length)
    if interval_length <= 0:
        raise ValueError("distractor interval length must be positive")
    max_start = total_length - interval_length
    if max_start < 0:
        raise ValueError(
            f"distractor interval length {interval_length} exceeds test length {total_length}"
        )

    preferred_start = max(0, min(int(preferred_start), max_start))
    best = None
    for start in range(max_start + 1):
        end = start + interval_length - 1
        if _overlaps_any_window(start, end, windows):
            continue
        distance = abs(start - preferred_start)
        candidate = (distance, start, end)
        if best is None or candidate < best:
            best = candidate

    if best is None:
        raise ValueError(
            "Could not place distractor anomaly outside expanded main anomaly windows"
        )

    _, start, end = best
    return start, end


def _inject_delta(delta, feature, start, end, amplitude, rng):
    interval = _clip_interval(start, end, len(delta))
    if interval is None:
        return None
    left, right = interval
    delta.loc[left:right, feature] += _pulse(right - left + 1, amplitude, rng)
    return left, right


def _edge_taper(length):
    weights = np.ones(int(length), dtype=float)
    edge = min(6, max(1, int(length) // 5))
    if edge <= 0:
        return weights
    ramp = np.linspace(0.25, 1.0, edge)
    weights[:edge] = ramp
    weights[-edge:] = np.minimum(weights[-edge:], ramp[::-1])
    return weights


def _inject_relational_fragment(
    delta,
    clean_df,
    feature,
    start,
    end,
    rng,
    source_exclusion_windows,
    strength=0.8,
):
    interval = _clip_interval(start, end, len(delta))
    if interval is None:
        return None

    left, right = interval
    length = right - left + 1
    max_source_start = len(clean_df) - length
    if max_source_start < 0:
        return None

    target_main = clean_df.loc[left:right, MAIN_FEATURE].to_numpy(dtype=np.float64)
    target_main_std = max(float(target_main.std()), 1e-6)
    best_source = None
    for source_start in range(max_source_start + 1):
        source_end = source_start + length - 1
        if _overlaps_any_window(source_start, source_end, source_exclusion_windows):
            continue
        source_main = clean_df.loc[source_start:source_end, MAIN_FEATURE].to_numpy(dtype=np.float64)
        source_main_std = max(float(source_main.std()), 1e-6)
        target_z = (target_main - float(target_main.mean())) / target_main_std
        source_z = (source_main - float(source_main.mean())) / source_main_std
        mismatch = float(np.mean(np.abs(target_z - source_z)))
        distance = abs(source_start - left)
        candidate = (mismatch, -distance, source_start, source_end)
        if best_source is None or candidate > best_source:
            best_source = candidate

    if best_source is None:
        preferred_source = int(rng.integers(0, max_source_start + 1))
        source_left, source_right = _place_interval_outside_windows(
            preferred_start=preferred_source,
            interval_length=length,
            total_length=len(clean_df),
            windows=source_exclusion_windows,
        )
    else:
        _, _, source_left, source_right = best_source

    target = clean_df.loc[left:right, feature].to_numpy(dtype=np.float64)
    source = clean_df.loc[source_left:source_right, feature].to_numpy(dtype=np.float64)
    target_mean = float(target.mean())
    target_std = float(target.std())
    source_mean = float(source.mean())
    source_std = float(source.std())

    if source_std < 1e-8:
        scaled_source = source - source_mean + target_mean
    else:
        scaled_source = ((source - source_mean) / source_std) * max(target_std, 1e-3) + target_mean

    strength = float(np.clip(strength, 0.0, 1.0))
    weights = _edge_taper(length) * strength
    replacement = target * (1.0 - weights) + scaled_source * weights
    delta.loc[left:right, feature] += replacement - target
    return left, right, source_left, source_right


def _inject_relational_latent_break(
    delta,
    clean_df,
    feature,
    start,
    end,
    rng,
    source_exclusion_windows,
    strength=0.22,
):
    interval = _clip_interval(start, end, len(delta))
    if interval is None:
        return None

    left, right = interval
    length = right - left + 1
    max_source_start = len(clean_df) - length
    if max_source_start < 0:
        return None

    target_feature = clean_df.loc[left:right, feature].to_numpy(dtype=np.float64)
    target_main = clean_df.loc[left:right, MAIN_FEATURE].to_numpy(dtype=np.float64)
    target_feature_std = max(float(target_feature.std()), 1e-6)
    target_main_std = max(float(target_main.std()), 1e-6)
    target_main_z = (target_main - float(target_main.mean())) / target_main_std

    best_source = None
    for source_start in range(max_source_start + 1):
        source_end = source_start + length - 1
        if _overlaps_any_window(source_start, source_end, source_exclusion_windows):
            continue

        source_feature = clean_df.loc[source_start:source_end, feature].to_numpy(dtype=np.float64)
        source_main = clean_df.loc[source_start:source_end, MAIN_FEATURE].to_numpy(dtype=np.float64)
        source_feature_std = max(float(source_feature.std()), 1e-6)
        source_main_std = max(float(source_main.std()), 1e-6)
        source_feature_z = (source_feature - float(source_feature.mean())) / source_feature_std
        source_main_z = (source_main - float(source_main.mean())) / source_main_std

        main_mismatch = float(np.mean(np.abs(target_main_z - source_main_z)))
        feature_mismatch = float(np.mean(np.abs((target_feature - float(target_feature.mean())) / target_feature_std - source_feature_z)))
        distance = abs(source_start - left)
        candidate = (main_mismatch, -feature_mismatch, -distance, source_start, source_end)
        if best_source is None or candidate > best_source:
            best_source = candidate

    if best_source is None:
        return _inject_relational_fragment(
            delta,
            clean_df,
            feature,
            start,
            end,
            rng,
            source_exclusion_windows,
            strength=strength,
        )

    _, _, _, source_left, source_right = best_source
    source_feature = clean_df.loc[source_left:source_right, feature].to_numpy(dtype=np.float64)
    source_feature_std = float(source_feature.std())
    if source_feature_std < 1e-8:
        latent_candidate = source_feature - float(source_feature.mean()) + float(target_feature.mean())
    else:
        latent_candidate = (
            (source_feature - float(source_feature.mean())) / source_feature_std
        ) * target_feature_std + float(target_feature.mean())

    strength = float(np.clip(strength, 0.0, 1.0))
    weights = _edge_taper(length) * strength
    replacement = target_feature * (1.0 - weights) + latent_candidate * weights
    delta.loc[left:right, feature] += replacement - target_feature
    return left, right, source_left, source_right


def _mark_injected_interval(labels_per_feature, rows, feature, start, end, kind, event_id=""):
    interval = _clip_interval(start, end, len(labels_per_feature))
    if interval is None:
        return

    left, right = interval
    labels_per_feature.loc[left:right, feature] = 1
    rows.append(
        {
            "event_id": event_id,
            "feature": feature,
            "kind": kind,
            "start": left,
            "end": right,
            "length": right - left + 1,
        }
    )


def _events_to_frame(events):
    rows = []
    for event in events:
        rows.append(
            {
                "event_id": event.event_id,
                "start": event.start,
                "end": event.end,
                "sync_features": "|".join(event.sync_features),
                "offsets_json": json.dumps(event.offsets, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def _injected_intervals_to_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["event_id", "feature", "kind", "start", "end", "length"],
    )


def build_feature_roles(features, events):
    sync_events = {feature: [] for feature in features}
    for event in events:
        for feature in event.sync_features:
            sync_events.setdefault(feature, []).append(event.event_id)

    rows = []
    for feature in features:
        event_ids = sync_events.get(feature, [])
        if feature == MAIN_FEATURE:
            role = "MAIN"
        elif event_ids:
            role = "SYNC"
        elif feature.startswith("decoy_"):
            role = "DECOY"
        else:
            role = "NO_SYNC"

        rows.append(
            {
                "feature": feature,
                "role": role,
                "is_main": int(role == "MAIN"),
                "is_true_sync_any_event": int(role == "SYNC"),
                "sync_event_ids": "|".join(str(event_id) for event_id in event_ids),
            }
        )

    return pd.DataFrame(rows)


def _role_lookup(feature_roles):
    return {
        row["feature"]: row
        for row in feature_roles.to_dict("records")
    }


def _feature_plot_label(feature, role_map):
    role = role_map[feature]["role"]
    event_ids = role_map[feature]["sync_event_ids"]
    if role == "SYNC" and event_ids:
        return f"{feature} [SYNC e{event_ids.replace('|', ',e')}]"
    return f"{feature} [{role}]"


def _sparse_feature_ticks(features, max_ticks=80, important_features=None):
    if important_features is None:
        important_features = []
    if len(features) <= max_ticks:
        return list(range(len(features)))

    important = [
        features.index(feature)
        for feature in important_features
        if feature in features
    ]
    remaining_slots = max(0, max_ticks - len(set(important)))
    if remaining_slots > 0:
        spaced = np.linspace(0, len(features) - 1, remaining_slots, dtype=int).tolist()
    else:
        spaced = []
    return sorted(set(important + spaced))


def _set_sparse_feature_labels(ax, features, role_map=None, max_ticks=80, important_features=None):
    tick_indices = _sparse_feature_ticks(
        features,
        max_ticks=max_ticks,
        important_features=important_features,
    )
    ax.set_yticks(tick_indices)
    if role_map is None:
        labels = [features[idx] for idx in tick_indices]
    else:
        labels = [_feature_plot_label(features[idx], role_map) for idx in tick_indices]
    ax.set_yticklabels(labels, fontsize=7)


def generate_synthetic_benchmark(
    dataset=DEFAULT_DATASET,
    train_length=1200,
    test_length=900,
    seed=7,
    num_features=50,
    num_sync_features=40,
    num_events=1,
    sync_features_per_event=8,
    scenario="medium",
    sync_amplitude_scale=None,
    main_amplitude=6.0,
    distractor_exclusion_radius=0,
    benchmark_kind="additive",
):
    if num_features < BASE_FEATURE_COUNT + 1:
        raise ValueError(f"num_features must be at least {BASE_FEATURE_COUNT + 1}")

    scenario = str(scenario).lower()
    benchmark_kind = str(benchmark_kind).lower()
    if benchmark_kind not in BENCHMARK_KINDS:
        allowed = ", ".join(BENCHMARK_KINDS)
        raise ValueError(f"Unknown benchmark_kind {benchmark_kind!r}. Allowed: {allowed}")
    sync_amplitude_scale = _scenario_scale(scenario, sync_amplitude_scale)
    main_amplitude = float(main_amplitude)
    distractor_exclusion_radius = max(0, int(distractor_exclusion_radius))
    relational_strength = float(np.clip(sync_amplitude_scale, 0.35, 1.0))
    relational_latent_strength = float(np.clip(0.45 * sync_amplitude_scale, 0.12, 0.55))

    rng = np.random.default_rng(seed)
    max_sync_features = max(len(BASE_SYNC_FEATURES), num_features - 1 - len(DECOY_FEATURES))
    num_sync_features = max(
        len(BASE_SYNC_FEATURES),
        min(int(num_sync_features), max_sync_features),
    )
    extra_sync_count = num_sync_features - len(BASE_SYNC_FEATURES)
    sync_specs = _make_sync_specs(extra_sync_count, rng)
    if benchmark_kind in ("relational", "relational_latent"):
        sync_specs = _specialize_relational_sync_specs(
            sync_specs,
            sync_features_per_event,
            rng,
        )
    sync_feature_pool = list(BASE_SYNC_FEATURES) + [spec["name"] for spec in sync_specs]

    occupied_count = 1 + len(sync_feature_pool) + len(DECOY_FEATURES)
    noise_specs = _make_noise_specs(num_features - occupied_count, rng)
    train_sync_specs = sync_specs
    test_sync_specs = sync_specs
    train_noise_specs = noise_specs
    test_noise_specs = noise_specs
    _assert_same_generation_specs(
        train_sync_specs,
        test_sync_specs,
        train_noise_specs,
        test_noise_specs,
    )
    train = _make_clean_frame(
        train_length,
        rng,
        num_features=num_features,
        sync_specs=train_sync_specs,
        noise_specs=train_noise_specs,
    )
    test_clean = _make_clean_frame(
        test_length,
        rng,
        num_features=num_features,
        sync_specs=test_sync_specs,
        noise_specs=test_noise_specs,
    )
    delta = pd.DataFrame(0.0, index=test_clean.index, columns=test_clean.columns)
    labels_per_feature = pd.DataFrame(0, index=test_clean.index, columns=test_clean.columns)
    injected_interval_rows = []

    events = _default_events(
        test_length,
        sync_feature_pool=sync_feature_pool,
        num_events=num_events,
        sync_features_per_event=sync_features_per_event,
        rng=rng,
    )
    relational_source_windows = _expanded_event_windows(events, 8, len(test_clean))
    relational_source_rows = []
    for event in events:
        direction = 1.0 if event.event_id % 2 else -1.0
        _inject_delta(
            delta,
            MAIN_FEATURE,
            event.start,
            event.end,
            main_amplitude * direction,
            rng,
        )
        _mark_injected_interval(
            labels_per_feature,
            injected_interval_rows,
            MAIN_FEATURE,
            event.start,
            event.end,
            kind="main",
            event_id=event.event_id,
        )
        for feature in event.sync_features:
            shifted_start = event.start + event.offsets.get(feature, 0)
            shifted_end = event.end + event.offsets.get(feature, 0)
            if benchmark_kind == "additive":
                amplitude = _sync_amplitude(feature, sync_specs) * sync_amplitude_scale
                injected = _inject_delta(
                    delta,
                    feature,
                    shifted_start,
                    shifted_end,
                    amplitude * direction,
                    rng,
                )
                injection_strength = ""
            elif benchmark_kind == "relational_latent":
                injected = _inject_relational_latent_break(
                    delta,
                    test_clean,
                    feature,
                    shifted_start,
                    shifted_end,
                    rng,
                    source_exclusion_windows=relational_source_windows,
                    strength=relational_latent_strength,
                )
                injection_strength = relational_latent_strength
            else:
                injected = _inject_relational_fragment(
                    delta,
                    test_clean,
                    feature,
                    shifted_start,
                    shifted_end,
                    rng,
                    source_exclusion_windows=relational_source_windows,
                    strength=relational_strength,
                )
                injection_strength = relational_strength

            if benchmark_kind != "additive" and injected is not None:
                left, right, source_left, source_right = injected
                relational_source_rows.append(
                    {
                        "event_id": int(event.event_id),
                        "feature": feature,
                        "target_start": int(left),
                        "target_end": int(right),
                        "source_start": int(source_left),
                        "source_end": int(source_right),
                        "strength": injection_strength,
                    }
                )

            if injected is not None:
                _mark_injected_interval(
                    labels_per_feature,
                    injected_interval_rows,
                    feature,
                    shifted_start,
                    shifted_end,
                    kind="sync",
                    event_id=event.event_id,
                )

    forbidden_windows = _expanded_event_windows(
        events,
        distractor_exclusion_radius,
        len(test_clean),
    )
    decoy_intervals = [
        ("decoy_early", int(test_length * 0.08), int(test_length * 0.08) + 28, 4.1),
        ("decoy_late", int(test_length * 0.63), int(test_length * 0.63) + 31, -3.8),
        ("noise_3", int(test_length * 0.36), int(test_length * 0.36) + 16, 3.2),
    ]
    for feature, start, end, amplitude in decoy_intervals:
        if feature not in delta.columns:
            continue
        interval_length = int(end) - int(start) + 1
        start, end = _place_interval_outside_windows(
            preferred_start=start,
            interval_length=interval_length,
            total_length=len(test_clean),
            windows=forbidden_windows,
        )
        _inject_delta(delta, feature, start, end, amplitude, rng)
        _mark_injected_interval(
            labels_per_feature,
            injected_interval_rows,
            feature,
            start,
            end,
            kind="distractor",
        )

    test = test_clean + delta
    train["attack"] = 0
    test["attack"] = 0
    for event in events:
        test.loc[event.start : event.end, "attack"] = 1

    data_dir = Path("data") / dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    feature_names = [column for column in train.columns if column != "attack"]
    train.to_csv(data_dir / "train.csv")
    test.to_csv(data_dir / "test.csv")
    with (data_dir / "list.txt").open("w", encoding="utf-8") as handle:
        for feature in feature_names:
            handle.write(f"{feature}\n")

    generation_specs = {
        "dataset": dataset,
        "seed": int(seed),
        "scenario": scenario,
        "benchmark_kind": benchmark_kind,
        "sync_amplitude_scale": float(sync_amplitude_scale),
        "main_amplitude": float(main_amplitude),
        "distractor_exclusion_radius": int(distractor_exclusion_radius),
        "num_features": int(num_features),
        "num_sync_features": int(num_sync_features),
        "num_events": int(num_events),
        "sync_features_per_event": int(sync_features_per_event),
        "train_length": int(train_length),
        "test_length": int(test_length),
        "train_test_specs_match": True,
        "relational_injection": {
            "method": {
                "additive": "",
                "relational": "time_fragment_replacement",
                "relational_latent": "latent_counterfactual_blend",
            }[benchmark_kind],
            "strength": {
                "additive": "",
                "relational": relational_strength,
                "relational_latent": relational_latent_strength,
            }[benchmark_kind],
            "source_exclusion": "true main anomaly intervals expanded by 8 points",
            "edge_taper": True,
            "source_intervals": _json_safe(relational_source_rows),
        },
        "sync_specs": _json_safe(sync_specs),
        "noise_specs": _json_safe(noise_specs),
    }

    return {
        "dataset": dataset,
        "data_dir": data_dir,
        "train": train,
        "test": test,
        "test_clean": test_clean,
        "delta": delta,
        "labels_per_feature": labels_per_feature,
        "injected_intervals": _injected_intervals_to_frame(injected_interval_rows),
        "events": events,
        "features": feature_names,
        "sync_feature_pool": sync_feature_pool,
        "generation_specs": generation_specs,
    }


def build_synthetic_feature_errors(delta, features, output_path, seed=7):
    rng = np.random.default_rng(seed + 1000)
    base_noise = np.abs(rng.normal(0.06, 0.025, size=(len(delta), len(features))))
    anomaly_component = np.abs(delta[features].to_numpy(dtype=np.float64))
    residual_noise = np.abs(rng.normal(0.0, 0.07, size=anomaly_component.shape))
    feature_errors = base_noise + anomaly_component + residual_noise

    errors_df = pd.DataFrame(feature_errors, columns=features)
    errors_df.insert(0, "source_index", np.arange(len(delta)))
    errors_df.insert(0, "t", np.arange(len(delta)))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_df.to_csv(output_path, index=False)
    return errors_df


def run_gdn_feature_errors(
    dataset,
    feature_errors_path,
    output_dir,
    device="cpu",
    epochs=20,
    slide_win=8,
    slide_stride=1,
    batch=64,
    dim=32,
    out_layer_inter_dim=64,
    topk=5,
    seed=7,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_errors_path = Path(feature_errors_path)
    feature_errors_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "gdn_run.log"

    command = [
        sys.executable,
        "main.py",
        "-dataset",
        dataset,
        "-save_path_pattern",
        f"{dataset}_benchmark",
        "-slide_stride",
        str(slide_stride),
        "-slide_win",
        str(slide_win),
        "-batch",
        str(batch),
        "-epoch",
        str(epochs),
        "-comment",
        dataset,
        "-random_seed",
        str(seed),
        "-decay",
        "0",
        "-dim",
        str(dim),
        "-out_layer_num",
        "1",
        "-out_layer_inter_dim",
        str(out_layer_inter_dim),
        "-val_ratio",
        "0.2",
        "-report",
        "best",
        "-topk",
        str(topk),
        "-device",
        device,
        "-feature_errors_path",
        str(feature_errors_path),
    ]

    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(" ".join(command) + "\n\n")
        log_handle.flush()
        subprocess.run(
            command,
            cwd=Path(__file__).resolve().parent,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )

    if not feature_errors_path.exists():
        raise FileNotFoundError(
            f"GDN finished but feature_errors file was not created: {feature_errors_path}"
        )

    return pd.read_csv(feature_errors_path), log_path


def detect_main_intervals(
    test_df,
    detector="prophet",
    z_threshold=3.2,
    max_gap=4,
    min_interval_length=5,
    true_events=None,
    prophet_interval_width=0.99,
):
    if detector == "oracle":
        return pd.DataFrame(
            [
                {
                    "interval_start": event.start,
                    "interval_end": event.end,
                    "length": event.end - event.start + 1,
                    "num_points": event.end - event.start + 1,
                }
                for event in true_events
            ]
        )

    series = test_df[MAIN_FEATURE].astype(float)

    if detector == "prophet":
        anomaly_df = detect_main_anomalies_prophet(
            series,
            timestamps=np.arange(len(series)),
            interval_width=prophet_interval_width,
            min_interval_length=min_interval_length,
        )
        return anomaly_points_to_intervals(
            anomaly_df,
            time_col="original_time",
            flag_col="is_anomaly",
            max_gap=max_gap,
            min_interval_length=min_interval_length,
        )

    if detector != "zscore":
        raise ValueError(f"Unknown detector: {detector}")

    median = float(series.median())
    mad = float(np.median(np.abs(series - median)))
    scale = 1.4826 * mad if mad > 1e-12 else float(series.std())
    robust_z = np.abs((series - median) / (scale + 1e-12))
    anomaly_df = pd.DataFrame(
        {
            "original_time": np.arange(len(series)),
            "is_anomaly": robust_z > z_threshold,
        }
    )
    return anomaly_points_to_intervals(
        anomaly_df,
        time_col="original_time",
        flag_col="is_anomaly",
        max_gap=max_gap,
        min_interval_length=min_interval_length,
    )


def score_main_intervals(intervals, series):
    if intervals.empty:
        return intervals.copy()

    series = pd.Series(series).astype(float).reset_index(drop=True)
    median = float(series.median())
    mad = float(np.median(np.abs(series - median)))
    scale = 1.4826 * mad if mad > 1e-12 else float(series.std())
    robust_z = np.abs((series - median) / (scale + 1e-12))

    scored = intervals.copy()
    peak_scores = []
    mean_scores = []
    total_scores = []
    for _, row in scored.iterrows():
        start = max(0, int(row["interval_start"]))
        end = min(len(robust_z) - 1, int(row["interval_end"]))
        if start > end:
            values = pd.Series(dtype=float)
        else:
            values = robust_z.iloc[start : end + 1]
        peak = float(values.max()) if not values.empty else 0.0
        mean = float(values.mean()) if not values.empty else 0.0
        total = float(values.sum()) if not values.empty else 0.0
        peak_scores.append(peak)
        mean_scores.append(mean)
        total_scores.append(total)

    scored["selection_peak_z"] = peak_scores
    scored["selection_mean_z"] = mean_scores
    scored["selection_total_z"] = total_scores
    scored["selection_score"] = (
        scored["selection_mean_z"]
        + 0.25 * scored["selection_peak_z"]
        + 0.01 * scored["selection_total_z"]
    )
    return scored


def _interval_overlap(left_start, left_end, right_start, right_end):
    start = max(int(left_start), int(right_start))
    end = min(int(left_end), int(right_end))
    return max(0, end - start + 1)


def _interval_iou(left_start, left_end, right_start, right_end):
    overlap = _interval_overlap(left_start, left_end, right_start, right_end)
    if overlap == 0:
        return 0.0
    left_len = int(left_end) - int(left_start) + 1
    right_len = int(right_end) - int(right_start) + 1
    union = left_len + right_len - overlap
    return overlap / union


def _match_interval_to_event(interval, events):
    best_event = None
    best_iou = 0.0
    for event in events:
        iou = _interval_iou(
            interval["interval_start"],
            interval["interval_end"],
            event.start,
            event.end,
        )
        if iou > best_iou:
            best_iou = iou
            best_event = event
    return best_event, best_iou


def _summarize_ranking_metrics(per_interval_metrics, events, eval_ks):
    ranking_summary = {}
    if not per_interval_metrics.empty:
        metric_columns = ["mrr"]
        for k in eval_ks:
            metric_columns.extend(
                [
                    f"precision_at_{k}",
                    f"recall_at_{k}",
                    f"hit_at_{k}",
                    f"ndcg_at_{k}",
                ]
            )
        ranking_summary = {
            f"mean_{column}": float(per_interval_metrics[column].mean())
            for column in metric_columns
            if column in per_interval_metrics.columns
        }

    for k in eval_ks:
        ranking_summary.update(end_to_end_event_metrics(per_interval_metrics, events, k))
    return ranking_summary


def interval_detection_metrics(pred_intervals, events, iou_threshold=0.1):
    pred_rows = pred_intervals.to_dict("records")
    matched_true = set()
    pred_matches = []

    for pred_id, interval in enumerate(pred_rows):
        event, iou = _match_interval_to_event(interval, events)
        is_match = event is not None and iou >= iou_threshold and event.event_id not in matched_true
        if is_match:
            matched_true.add(event.event_id)
        pred_matches.append(
            {
                "pred_interval_id": pred_id,
                "interval_start": int(interval["interval_start"]),
                "interval_end": int(interval["interval_end"]),
                "matched_event_id": event.event_id if is_match else "",
                "best_event_id": event.event_id if event else "",
                "best_iou": iou,
                "is_true_positive": int(is_match),
            }
        )

    tp = len(matched_true)
    precision = tp / len(pred_rows) if pred_rows else 0.0
    recall = tp / len(events) if events else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_best_iou = (
        float(np.mean([row["best_iou"] for row in pred_matches])) if pred_matches else 0.0
    )

    return {
        "interval_precision": precision,
        "interval_recall": recall,
        "interval_f1": f1,
        "mean_best_iou": mean_best_iou,
        "matched_events": tp,
        "predicted_intervals": len(pred_rows),
        "true_events": len(events),
    }, pd.DataFrame(pred_matches)


def ranking_metrics(ranked_features, true_features, k):
    true_set = set(true_features)
    top_k = ranked_features[:k]
    hits = [1 if feature in true_set else 0 for feature in top_k]

    precision_at_k = sum(hits) / k if k else 0.0
    recall_at_k = sum(hits) / len(true_set) if true_set else 0.0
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
        "mrr": mrr,
        f"ndcg_at_{k}": ndcg_at_k,
    }


def run_synchrony_searches(
    intervals,
    events,
    feature_errors_path,
    dataset,
    radius,
    threshold_quantile,
    top_k,
    eval_ks=None,
):
    if eval_ks is None:
        eval_ks = [top_k]
    eval_ks = sorted({int(k) for k in eval_ks if int(k) > 0})

    ranking_rows = []
    all_score_rows = []
    per_interval_metrics = []
    search_results = []

    for pred_interval_id, interval in intervals.iterrows():
        event, iou = _match_interval_to_event(interval, events)
        true_features = event.sync_features if event and iou > 0 else tuple()

        result = synchronous_search_interval(
            feature_errors_path,
            reference_feature=MAIN_FEATURE,
            start=int(interval["interval_start"]),
            end=int(interval["interval_end"]),
            radius=radius,
            threshold_quantile=threshold_quantile,
            top_k=None,
            dataset=dataset,
        )
        search_results.append((pred_interval_id, interval, event, iou, result))

        ranked_features = [row["feature"] for row in result["results"]]
        metrics = {}
        for k in eval_ks:
            metrics.update(ranking_metrics(ranked_features, true_features, k))
        metrics.update(
            {
                "pred_interval_id": pred_interval_id,
                "interval_start": int(interval["interval_start"]),
                "interval_end": int(interval["interval_end"]),
                "matched_event_id": event.event_id if event and iou > 0 else "",
                "best_iou": iou,
                "true_features": "|".join(true_features),
            }
        )
        per_interval_metrics.append(metrics)

        for rank, row in enumerate(result["results"][:top_k], start=1):
            ranking_rows.append(
                {
                    "pred_interval_id": pred_interval_id,
                    "matched_event_id": event.event_id if event and iou > 0 else "",
                    "rank": rank,
                    "feature": row["feature"],
                    "is_true_sync_feature": int(row["feature"] in true_features),
                    "sync_score": row["sync_score"],
                    "raw_sync_score": row["raw_sync_score"],
                    "relation_corr": row["relation_corr"],
                    "strict_anomaly_points": row["strict_anomaly_points"],
                    "peak_source_index": row["peak_source_index"],
                }
            )

        for rank, row in enumerate(result["results"], start=1):
            peak_error_over_threshold = _safe_divide(row["peak_error"], row["threshold"])
            strict_mean_error_over_threshold = _safe_divide(
                row["strict_mean_error"],
                row["threshold"],
            )
            all_score_rows.append(
                {
                    "pred_interval_id": pred_interval_id,
                    "matched_event_id": event.event_id if event and iou > 0 else "",
                    "interval_start": int(interval["interval_start"]),
                    "interval_end": int(interval["interval_end"]),
                    "rank": rank,
                    "feature": row["feature"],
                    "is_predicted_sync_top_k": int(rank <= top_k),
                    "is_true_sync_feature": int(row["feature"] in true_features),
                    "sync_score": row["sync_score"],
                    "raw_sync_score": row["raw_sync_score"],
                    "relation_corr": row["relation_corr"],
                    "relation_weight": row["relation_weight"],
                    "peak_error": row["peak_error"],
                    "strict_mean_error": row["strict_mean_error"],
                    "threshold": row["threshold"],
                    "peak_error_over_threshold": peak_error_over_threshold,
                    "strict_mean_error_over_threshold": strict_mean_error_over_threshold,
                    "strict_anomaly_points": row["strict_anomaly_points"],
                    "anomaly_points_in_window": row["anomaly_points_in_window"],
                    "strict_coverage": row["strict_coverage"],
                    "window_coverage": row["window_coverage"],
                    "peak_source_index": row["peak_source_index"],
                }
            )

    return (
        pd.DataFrame(ranking_rows),
        pd.DataFrame(all_score_rows),
        pd.DataFrame(per_interval_metrics),
        search_results,
    )


def end_to_end_event_metrics(per_interval_metrics, events, k):
    if per_interval_metrics.empty:
        return {f"event_recall_at_{k}": 0.0, f"event_hit_rate_at_{k}": 0.0}

    hit_col = f"hit_at_{k}"
    recall_col = f"recall_at_{k}"
    rows = []
    for event in events:
        event_rows = per_interval_metrics[
            per_interval_metrics["matched_event_id"].astype(str) == str(event.event_id)
        ]
        if event_rows.empty:
            rows.append({"event_id": event.event_id, "hit": 0.0, "recall": 0.0})
            continue
        rows.append(
            {
                "event_id": event.event_id,
                "hit": float(event_rows[hit_col].max()),
                "recall": float(event_rows[recall_col].max()),
            }
        )

    event_df = pd.DataFrame(rows)
    return {
        f"event_recall_at_{k}": float(event_df["recall"].mean()),
        f"event_hit_rate_at_{k}": float(event_df["hit"].mean()),
    }


def _write_summary(path, summary):
    rows = [{"metric": key, "value": value} for key, value in summary.items()]
    pd.DataFrame(rows).to_csv(path, index=False)


def _format_metric_value(value):
    if value == "":
        return ""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(numeric):
        return ""
    return f"{numeric:.6g}"


def _write_markdown_table(path, frame):
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                value = _format_metric_value(value)
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_metrics_table(summary):
    top_k = int(summary.get("top_k", 5) or 5)
    rows = []
    for section, metric, description in _metric_rows_for_top_k(top_k):
        rows.append(
            {
                "section": section,
                "metric": metric,
                "value": _format_metric_value(summary.get(metric, "")),
                "description": description,
            }
        )
    return pd.DataFrame(rows, columns=["section", "metric", "value", "description"])


def write_metrics_table(summary, csv_path, markdown_path):
    table = build_metrics_table(summary)
    table.to_csv(csv_path, index=False)
    _write_markdown_table(markdown_path, table)
    return table


def _safe_divide(numerator, denominator):
    return float(numerator) / (float(denominator) + 1e-12)


def _add_row_span(ax, start, end, y_center, color, alpha, zorder=0):
    ax.add_patch(
        Rectangle(
            (start, y_center - 0.44),
            end - start + 1,
            0.88,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=zorder,
        )
    )


def _plot_main_series(test_df, events, intervals, output_path):
    x = np.arange(len(test_df))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, test_df[MAIN_FEATURE], color="black", linewidth=1.2, label="main series")

    for idx, event in enumerate(events):
        ax.axvspan(
            event.start,
            event.end,
            color="tab:green",
            alpha=0.18,
            label="true main anomaly" if idx == 0 else None,
        )

    for idx, (_, interval) in enumerate(intervals.iterrows()):
        ax.axvspan(
            interval["interval_start"],
            interval["interval_end"],
            color="tab:red",
            alpha=0.14,
            label="detected interval" if idx == 0 else None,
        )

    ax.set_title("Synthetic main series: true and detected anomaly intervals")
    ax.set_xlabel("time")
    ax.set_ylabel(MAIN_FEATURE)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_all_series_overview(test_df, events, intervals, feature_roles, output_path):
    features = feature_roles["feature"].tolist()
    role_map = _role_lookup(feature_roles)
    x = np.arange(len(test_df))
    important_features = feature_roles.loc[
        feature_roles["role"].isin(["MAIN", "SYNC", "DECOY"]),
        "feature",
    ].tolist()

    if len(features) > 150:
        matrix_rows = []
        for feature in features:
            values = test_df[feature].to_numpy(dtype=float)
            centered = values - np.nanmedian(values)
            scale = np.nanpercentile(np.abs(centered), 90)
            matrix_rows.append(np.clip(centered / (scale + 1e-12), -3.0, 3.0))

        fig, ax = plt.subplots(figsize=(16, min(34, max(12, 0.035 * len(features)))))
        image = ax.imshow(
            np.asarray(matrix_rows),
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            extent=[x[0], x[-1], len(features) - 0.5, -0.5],
        )
        for idx, event in enumerate(events):
            ax.axvspan(
                event.start,
                event.end,
                color="tab:green",
                alpha=0.10,
                label="true main interval" if idx == 0 else None,
            )
        for idx, (_, interval) in enumerate(intervals.iterrows()):
            ax.axvspan(
                interval["interval_start"],
                interval["interval_end"],
                color="tab:red",
                alpha=0.10,
                label="detected main interval" if idx == 0 else None,
            )
        ax.set_title("All synthetic time series heatmap with anomaly intervals")
        ax.set_xlabel("time")
        ax.set_ylabel("feature / role")
        _set_sparse_feature_labels(
            ax,
            features,
            role_map=role_map,
            max_ticks=90,
            important_features=important_features,
        )
        fig.colorbar(image, ax=ax, label="robust normalized value")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return

    role_colors = {
        "MAIN": "black",
        "SYNC": "tab:green",
        "DECOY": "tab:orange",
        "NO_SYNC": "tab:blue",
    }

    fig, ax = plt.subplots(figsize=(16, max(11, 0.30 * len(features))))
    y_positions = np.arange(len(features))[::-1]
    y_by_feature = dict(zip(features, y_positions))

    main_y = y_by_feature[MAIN_FEATURE]
    for event in events:
        _add_row_span(ax, event.start, event.end, main_y, "tab:green", 0.18, zorder=0)

    for _, interval in intervals.iterrows():
        _add_row_span(
            ax,
            interval["interval_start"],
            interval["interval_end"],
            main_y,
            "tab:red",
            0.18,
            zorder=0,
        )

    for event in events:
        for feature in event.sync_features:
            if feature not in y_by_feature:
                continue
            shifted_start = event.start + event.offsets.get(feature, 0)
            shifted_end = event.end + event.offsets.get(feature, 0)
            _add_row_span(
                ax,
                shifted_start,
                shifted_end,
                y_by_feature[feature],
                "tab:green",
                0.10,
                zorder=0,
            )

    for feature in features:
        values = test_df[feature].to_numpy(dtype=float)
        centered = values - np.nanmedian(values)
        scale = np.nanpercentile(np.abs(centered), 90)
        normalized = 0.34 * np.clip(centered / (scale + 1e-12), -1.5, 1.5)
        role = role_map[feature]["role"]
        ax.plot(
            x,
            y_by_feature[feature] + normalized,
            color=role_colors[role],
            linewidth=1.0 if role != "NO_SYNC" else 0.75,
            alpha=0.95 if role != "NO_SYNC" else 0.72,
        )

    ax.set_yticks([y_by_feature[feature] for feature in features])
    ax.set_yticklabels(
        [_feature_plot_label(feature, role_map) for feature in features],
        fontsize=7,
    )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-1, len(features))
    ax.set_title("All synthetic time series with feature roles and anomaly intervals")
    ax.set_xlabel("time")
    ax.set_ylabel("feature / role")
    ax.grid(True, axis="x", alpha=0.20)

    legend_items = [
        Line2D([0], [0], color="black", lw=2, label="MAIN series"),
        Line2D([0], [0], color="tab:green", lw=2, label="true sync feature"),
        Line2D([0], [0], color="tab:orange", lw=2, label="decoy feature"),
        Line2D([0], [0], color="tab:blue", lw=2, label="no-sync feature"),
        Patch(facecolor="tab:green", alpha=0.18, label="true main interval"),
        Patch(facecolor="tab:red", alpha=0.18, label="detected main interval"),
    ]
    ax.legend(handles=legend_items, loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_ground_truth_sync_matrix(features, events, feature_roles, output_path):
    role_map = _role_lookup(feature_roles)
    matrix = np.zeros((len(features), len(events)), dtype=int)

    for event_idx, event in enumerate(events):
        main_idx = features.index(MAIN_FEATURE)
        matrix[main_idx, event_idx] = 2
        for feature in event.sync_features:
            if feature in features:
                matrix[features.index(feature), event_idx] = 1

    cmap = ListedColormap(["#f8fafc", "#22c55e", "#111827"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    important_features = feature_roles.loc[
        feature_roles["role"].isin(["MAIN", "SYNC", "DECOY"]),
        "feature",
    ].tolist()
    fig, ax = plt.subplots(figsize=(8, min(34, max(10, 0.08 * len(features)))))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    ax.set_title("Ground truth: synchronous features per injected event")
    ax.set_xlabel("event")
    ax.set_ylabel("feature / role")
    ax.set_xticks(np.arange(len(events)))
    ax.set_xticklabels([f"e{event.event_id}\n{event.start}..{event.end}" for event in events])
    _set_sparse_feature_labels(
        ax,
        features,
        role_map=role_map,
        max_ticks=90,
        important_features=important_features,
    )

    for x_pos in np.arange(-0.5, len(events), 1):
        ax.axvline(x_pos, color="white", linewidth=0.8)
    for y_pos in np.arange(-0.5, len(features), 1):
        ax.axhline(y_pos, color="white", linewidth=0.4)

    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2], shrink=0.7)
    colorbar.ax.set_yticklabels(["not sync", "true sync", "main"])
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_feature_error_heatmap(errors_df, events, output_path):
    features = [column for column in errors_df.columns if column not in ("t", "source_index")]
    matrix = errors_df[features].T.to_numpy(dtype=float)
    if "source_index" in errors_df.columns:
        x_values = errors_df["source_index"].to_numpy(dtype=float)
    else:
        x_values = np.arange(len(errors_df), dtype=float)

    fig, ax = plt.subplots(figsize=(14, min(34, max(6, 0.08 * len(features)))))
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        extent=[x_values[0], x_values[-1], len(features) - 0.5, -0.5],
    )
    ax.set_title("Synthetic feature_errors[t, i]")
    ax.set_xlabel("time")
    ax.set_ylabel("feature")
    _set_sparse_feature_labels(ax, features, max_ticks=90)

    for event in events:
        ax.axvline(event.start, color="cyan", linewidth=1.0, alpha=0.8)
        ax.axvline(event.end, color="cyan", linewidth=1.0, alpha=0.8)

    fig.colorbar(image, ax=ax, label="absolute prediction error")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_ranking_bars(search_results, output_dir, top_k):
    paths = []
    for pred_interval_id, interval, event, iou, result in search_results:
        rows = result["results"][:top_k]
        if not rows:
            continue
        true_features = set(event.sync_features) if event and iou > 0 else set()
        features = [row["feature"] for row in rows]
        scores = [row["sync_score"] for row in rows]
        colors = ["tab:green" if feature in true_features else "tab:blue" for feature in features]

        fig, ax = plt.subplots(figsize=(10, max(4, 0.42 * len(features))))
        ax.barh(features, scores, color=colors)
        ax.invert_yaxis()
        ax.set_title(
            f"Top-{top_k} synchronous candidates for interval "
            f"{int(interval['interval_start'])}..{int(interval['interval_end'])}"
        )
        ax.set_xlabel("sync_score")
        ax.grid(True, axis="x", alpha=0.25)
        if true_features:
            ax.text(
                0.99,
                0.02,
                f"true: {', '.join(sorted(true_features))}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
            )
        fig.tight_layout()
        path = output_dir / f"sync_ranking_interval_{pred_interval_id}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def _plot_all_sync_score_bars(sync_scores, feature_roles, output_dir, top_k, max_intervals=None):
    if sync_scores.empty:
        return []

    role_map = _role_lookup(feature_roles)
    paths = []
    for idx, (pred_interval_id, interval_scores) in enumerate(sync_scores.groupby("pred_interval_id")):
        if max_intervals is not None and idx >= max_intervals:
            break
        rows = interval_scores.sort_values("rank")
        labels = [
            _feature_plot_label(feature, role_map) if feature in role_map else feature
            for feature in rows["feature"]
        ]
        colors = [
            "tab:green" if is_true else "tab:blue"
            for is_true in rows["is_true_sync_feature"].astype(bool)
        ]
        edgecolors = [
            "black" if is_pred else "none"
            for is_pred in rows["is_predicted_sync_top_k"].astype(bool)
        ]
        linewidths = [
            1.3 if is_pred else 0.0
            for is_pred in rows["is_predicted_sync_top_k"].astype(bool)
        ]

        fig, ax = plt.subplots(figsize=(12, min(34, max(9, 0.08 * len(rows)))))
        ax.barh(
            labels,
            rows["sync_score"].to_numpy(dtype=float),
            color=colors,
            edgecolor=edgecolors,
            linewidth=linewidths,
        )
        ax.invert_yaxis()
        ax.set_title(f"Synchrony score for every candidate, interval {pred_interval_id}")
        ax.set_xlabel("sync_score")
        ax.grid(True, axis="x", alpha=0.25)
        legend_items = [
            Patch(facecolor="tab:green", label="true sync feature"),
            Patch(facecolor="tab:blue", label="not true sync"),
            Patch(facecolor="white", edgecolor="black", label=f"predicted sync: top-{top_k}"),
        ]
        ax.legend(handles=legend_items, loc="lower right")
        if len(labels) > 120:
            tick_indices = _sparse_feature_ticks(labels, max_ticks=90)
            ax.set_yticks(tick_indices)
            ax.set_yticklabels([labels[idx] for idx in tick_indices], fontsize=7)
        else:
            ax.tick_params(axis="y", labelsize=7)
        fig.tight_layout()
        path = output_dir / f"sync_scores_all_features_interval_{pred_interval_id}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    return paths


def _plot_sync_score_heatmap(sync_scores, feature_roles, output_path):
    if sync_scores.empty:
        return

    role_map = _role_lookup(feature_roles)
    features = [
        feature
        for feature in feature_roles["feature"].tolist()
        if feature != MAIN_FEATURE and feature in set(sync_scores["feature"])
    ]
    interval_ids = sorted(sync_scores["pred_interval_id"].unique())
    matrix = np.full((len(features), len(interval_ids)), np.nan)
    rank_matrix = np.full((len(features), len(interval_ids)), np.nan)
    pred_matrix = np.zeros((len(features), len(interval_ids)), dtype=bool)
    true_matrix = np.zeros((len(features), len(interval_ids)), dtype=bool)

    feature_pos = {feature: idx for idx, feature in enumerate(features)}
    interval_pos = {interval_id: idx for idx, interval_id in enumerate(interval_ids)}

    for row in sync_scores.itertuples():
        feature = row.feature
        if feature not in feature_pos:
            continue
        y = feature_pos[feature]
        x = interval_pos[row.pred_interval_id]
        matrix[y, x] = float(row.sync_score)
        rank_matrix[y, x] = float(row.rank)
        pred_matrix[y, x] = bool(row.is_predicted_sync_top_k)
        true_matrix[y, x] = bool(row.is_true_sync_feature)

    important_features = feature_roles.loc[
        feature_roles["role"].isin(["SYNC", "DECOY"]),
        "feature",
    ].tolist()
    fig, ax = plt.subplots(figsize=(9, min(34, max(10, 0.08 * len(features)))))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title("Synchrony score for every candidate feature")
    ax.set_xlabel("detected main interval")
    ax.set_ylabel("candidate feature / role")
    ax.set_xticks(np.arange(len(interval_ids)))
    ax.set_xticklabels([f"interval {interval_id}" for interval_id in interval_ids])
    _set_sparse_feature_labels(
        ax,
        features,
        role_map=role_map,
        max_ticks=90,
        important_features=important_features,
    )

    for y in range(len(features)):
        for x in range(len(interval_ids)):
            if true_matrix[y, x]:
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#22c55e",
                        linewidth=2.0,
                    )
                )
            if pred_matrix[y, x]:
                rank = int(rank_matrix[y, x])
                ax.text(
                    x,
                    y,
                    str(rank),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7,
                    fontweight="bold",
                )

    for x_pos in np.arange(-0.5, len(interval_ids), 1):
        ax.axvline(x_pos, color="white", linewidth=0.6, alpha=0.6)

    colorbar = fig.colorbar(image, ax=ax, label="sync_score")
    colorbar.ax.tick_params(labelsize=8)
    legend_items = [
        Patch(facecolor="none", edgecolor="#22c55e", linewidth=2.0, label="true sync cell"),
        Patch(facecolor="black", label="number = predicted top-K rank"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_false_positive_diagnostics(sync_scores):
    columns = [
        "event_id",
        "feature",
        "is_true_sync_feature",
        "rank",
        "sync_score",
        "raw_sync_score",
        "peak_error",
        "threshold",
        "peak_error_over_threshold",
        "strict_coverage",
        "window_coverage",
        "strict_mean_error_over_threshold",
        "relation_corr",
        "relation_weight",
    ]

    if sync_scores.empty:
        return pd.DataFrame(columns=columns)

    false_positives = sync_scores[
        (sync_scores["is_predicted_sync_top_k"].astype(bool))
        & (~sync_scores["is_true_sync_feature"].astype(bool))
    ].copy()
    if false_positives.empty:
        return pd.DataFrame(columns=columns)

    false_positives["event_id"] = false_positives["matched_event_id"]
    false_positives = false_positives.sort_values("sync_score", ascending=False)
    return false_positives[columns]


def build_false_positive_label_diagnostics(
    sync_scores,
    labels_per_feature,
    injected_intervals,
    radius,
):
    columns = [
        "event_id",
        "feature",
        "rank",
        "interval_start",
        "interval_end",
        "expanded_start",
        "expanded_end",
        "strict_label_points",
        "expanded_label_points",
        "is_injected_distractor",
        "distractor_intervals",
        "distractor_overlaps_main_interval",
    ]
    if sync_scores.empty:
        return pd.DataFrame(columns=columns)

    false_positives = sync_scores[
        (sync_scores["is_predicted_sync_top_k"].astype(bool))
        & (~sync_scores["is_true_sync_feature"].astype(bool))
    ].copy()
    if false_positives.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    max_index = len(labels_per_feature) - 1
    distractors = injected_intervals[injected_intervals["kind"] == "distractor"]

    for row in false_positives.itertuples():
        feature = row.feature
        strict_start = int(row.interval_start)
        strict_end = int(row.interval_end)
        expanded_start = max(0, strict_start - radius)
        expanded_end = min(max_index, strict_end + radius)

        if feature in labels_per_feature.columns:
            strict_label_points = int(
                labels_per_feature.loc[strict_start:strict_end, feature].sum()
            )
            expanded_label_points = int(
                labels_per_feature.loc[expanded_start:expanded_end, feature].sum()
            )
        else:
            strict_label_points = 0
            expanded_label_points = 0

        feature_distractors = distractors[distractors["feature"] == feature]
        overlaps = []
        for distractor in feature_distractors.itertuples():
            if _interval_overlap(strict_start, strict_end, distractor.start, distractor.end) > 0:
                overlaps.append(f"{int(distractor.start)}..{int(distractor.end)}")

        all_distractor_intervals = [
            f"{int(distractor.start)}..{int(distractor.end)}"
            for distractor in feature_distractors.itertuples()
        ]

        rows.append(
            {
                "event_id": row.matched_event_id,
                "feature": feature,
                "rank": int(row.rank),
                "interval_start": strict_start,
                "interval_end": strict_end,
                "expanded_start": expanded_start,
                "expanded_end": expanded_end,
                "strict_label_points": strict_label_points,
                "expanded_label_points": expanded_label_points,
                "is_injected_distractor": int(not feature_distractors.empty),
                "distractor_intervals": "|".join(all_distractor_intervals),
                "distractor_overlaps_main_interval": "|".join(overlaps),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def build_sync_score_group_summary(sync_scores):
    columns = [
        "candidate_group",
        "count",
        "mean_sync_score",
        "median_sync_score",
        "std_sync_score",
        "min_sync_score",
        "max_sync_score",
    ]
    if sync_scores.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    group_specs = [
        ("true_sync_features", sync_scores["is_true_sync_feature"].astype(bool)),
        ("false_candidates", ~sync_scores["is_true_sync_feature"].astype(bool)),
    ]

    for group_name, mask in group_specs:
        values = sync_scores.loc[mask, "sync_score"].astype(float)
        rows.append(
            {
                "candidate_group": group_name,
                "count": int(values.count()),
                "mean_sync_score": float(values.mean()) if not values.empty else 0.0,
                "median_sync_score": float(values.median()) if not values.empty else 0.0,
                "std_sync_score": float(values.std(ddof=0)) if not values.empty else 0.0,
                "min_sync_score": float(values.min()) if not values.empty else 0.0,
                "max_sync_score": float(values.max()) if not values.empty else 0.0,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def _plot_sync_score_boxplot(sync_scores, output_path):
    if sync_scores.empty:
        return

    true_scores = sync_scores.loc[
        sync_scores["is_true_sync_feature"].astype(bool),
        "sync_score",
    ].astype(float)
    false_scores = sync_scores.loc[
        ~sync_scores["is_true_sync_feature"].astype(bool),
        "sync_score",
    ].astype(float)
    if true_scores.empty or false_scores.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    box = ax.boxplot(
        [true_scores.to_numpy(), false_scores.to_numpy()],
        tick_labels=["true sync", "false candidates"],
        patch_artist=True,
        showmeans=True,
    )
    colors = ["tab:green", "tab:blue"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)

    jitter_rng = np.random.default_rng(0)
    ax.scatter(
        1 + jitter_rng.normal(0, 0.025, len(true_scores)),
        true_scores,
        color="tab:green",
        alpha=0.45,
        s=16,
    )
    ax.scatter(
        2 + jitter_rng.normal(0, 0.025, len(false_scores)),
        false_scores,
        color="tab:blue",
        alpha=0.20,
        s=12,
    )
    ax.set_title("sync_score distribution: true sync vs false candidates")
    ax.set_ylabel("sync_score")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_metrics(per_interval_metrics, output_path, top_k):
    if per_interval_metrics.empty:
        return

    labels = [
        f"interval {row.pred_interval_id}\nevent {row.matched_event_id or '-'}"
        for row in per_interval_metrics.itertuples()
    ]
    precision = per_interval_metrics[f"precision_at_{top_k}"].to_numpy(dtype=float)
    recall = per_interval_metrics[f"recall_at_{top_k}"].to_numpy(dtype=float)
    ndcg = per_interval_metrics[f"ndcg_at_{top_k}"].to_numpy(dtype=float)

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width, precision, width=width, label=f"precision@{top_k}")
    ax.bar(x, recall, width=width, label=f"recall@{top_k}")
    ax.bar(x + width, ndcg, width=width, label=f"ndcg@{top_k}")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Synchrony ranking metrics per detected interval")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_benchmark(
    dataset=DEFAULT_DATASET,
    output_dir=DEFAULT_OUTPUT_DIR,
    train_length=1200,
    test_length=900,
    seed=7,
    num_features=50,
    num_sync_features=40,
    num_events=1,
    sync_features_per_event=8,
    scenario="medium",
    sync_amplitude_scale=None,
    main_amplitude=6.0,
    benchmark_kind="additive",
    distractor_exclusion_radius=None,
    feature_errors_source="gdn",
    main_detector="prophet",
    z_threshold=3.2,
    max_gap=4,
    min_interval_length=5,
    radius=8,
    threshold_quantile=0.98,
    top_k=0,
    iou_threshold=0.1,
    prophet_interval_width=0.7,
    max_main_intervals=1,
    final_artifacts_only=False,
    device="cpu",
    gdn_epochs=20,
    gdn_slide_win=8,
    gdn_batch=64,
    gdn_dim=32,
    gdn_topk=10,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = str(scenario).lower()
    benchmark_kind = str(benchmark_kind).lower()
    sync_amplitude_scale = _scenario_scale(scenario, sync_amplitude_scale)
    if distractor_exclusion_radius is None:
        distractor_exclusion_radius = radius

    generated = generate_synthetic_benchmark(
        dataset=dataset,
        train_length=train_length,
        test_length=test_length,
        seed=seed,
        num_features=num_features,
        num_sync_features=num_sync_features,
        num_events=num_events,
        sync_features_per_event=sync_features_per_event,
        scenario=scenario,
        sync_amplitude_scale=sync_amplitude_scale,
        main_amplitude=main_amplitude,
        distractor_exclusion_radius=distractor_exclusion_radius,
        benchmark_kind=benchmark_kind,
    )
    events = generated["events"]
    features = generated["features"]
    candidate_count = max(1, len(features) - 1)
    if top_k is None or int(top_k) <= 0:
        top_k = sync_features_per_event
    top_k = min(max(1, int(top_k)), candidate_count)

    generation_specs_path = output_dir / "generation_specs.json"
    with generation_specs_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(generated["generation_specs"]), handle, indent=2)

    gt_events_path = output_dir / "ground_truth_events.csv"
    _events_to_frame(events).to_csv(gt_events_path, index=False)
    feature_roles = build_feature_roles(features, events)

    feature_errors_path = output_dir / "feature_errors.csv"
    gdn_log_path = ""
    if feature_errors_source == "gdn":
        errors_df, gdn_log_path = run_gdn_feature_errors(
            dataset=dataset,
            feature_errors_path=feature_errors_path,
            output_dir=output_dir,
            device=device,
            epochs=gdn_epochs,
            slide_win=gdn_slide_win,
            batch=gdn_batch,
            dim=gdn_dim,
            topk=min(gdn_topk, len(features)),
            seed=seed,
        )
    elif feature_errors_source == "synthetic":
        errors_df = build_synthetic_feature_errors(
            generated["delta"],
            features,
            feature_errors_path,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown feature_errors_source: {feature_errors_source}")

    intervals = detect_main_intervals(
        generated["test"],
        detector=main_detector,
        z_threshold=z_threshold,
        max_gap=max_gap,
        min_interval_length=min_interval_length,
        true_events=events,
        prophet_interval_width=prophet_interval_width,
    )
    intervals = score_main_intervals(intervals, generated["test"][MAIN_FEATURE])
    if max_main_intervals and max_main_intervals > 0 and len(intervals) > max_main_intervals:
        intervals = (
            intervals.sort_values(
                ["selection_score", "selection_total_z", "interval_start"],
                ascending=[False, False, True],
            )
            .head(max_main_intervals)
            .sort_values("interval_start")
            .reset_index(drop=True)
        )
    detected_intervals_path = output_dir / "detected_main_intervals.csv"
    intervals.to_csv(detected_intervals_path, index=False)

    interval_summary, _ = interval_detection_metrics(
        intervals,
        events,
        iou_threshold=iou_threshold,
    )

    ranking_summary = {}
    sync_scores = None
    rankings_path = None
    sync_scores_path = None
    all_score_bar_plots = []
    if not final_artifacts_only:
        eval_ks = sorted({top_k, min(10, candidate_count), min(20, candidate_count)})
        rankings, sync_scores, per_interval_metrics, _ = run_synchrony_searches(
            intervals,
            events,
            feature_errors_path,
            dataset=dataset,
            radius=radius,
            threshold_quantile=threshold_quantile,
            top_k=top_k,
            eval_ks=eval_ks,
        )
        rankings_path = output_dir / "sync_rankings.csv"
        sync_scores_path = output_dir / "sync_scores_all_features.csv"
        rankings.to_csv(rankings_path, index=False)
        sync_scores.to_csv(sync_scores_path, index=False)

        ranking_summary = _summarize_ranking_metrics(
            per_interval_metrics,
            events,
            eval_ks,
        )

    summary = {
        **interval_summary,
        **ranking_summary,
    }
    summary.update(
        {
            "top_k": top_k,
            "radius": radius,
            "threshold_quantile": threshold_quantile,
            "main_detector": main_detector,
            "prophet_interval_width": prophet_interval_width if main_detector == "prophet" else "",
            "max_main_intervals": max_main_intervals if max_main_intervals else "",
            "feature_errors_source": feature_errors_source,
            "dataset": dataset,
            "seed": seed,
            "scenario": scenario,
            "benchmark_kind": benchmark_kind,
            "sync_amplitude_scale": sync_amplitude_scale,
            "distractor_exclusion_radius": distractor_exclusion_radius,
            "num_features": len(features),
            "num_sync_feature_pool": len(generated["sync_feature_pool"]),
            "num_active_sync_features": int((feature_roles["role"] == "SYNC").sum()),
            "num_events": len(events),
            "sync_features_per_event": sync_features_per_event,
            "gdn_epochs": gdn_epochs if feature_errors_source == "gdn" else "",
            "gdn_slide_win": gdn_slide_win if feature_errors_source == "gdn" else "",
            "gdn_topk": min(gdn_topk, len(features)) if feature_errors_source == "gdn" else "",
        }
    )

    summary_path = None
    metrics_table_csv_path = None
    metrics_table_md_path = None
    if not final_artifacts_only:
        summary_path = output_dir / "metrics_summary.csv"
        _write_summary(summary_path, summary)
        metrics_table_csv_path = output_dir / "metrics_table.csv"
        metrics_table_md_path = output_dir / "metrics_table.md"
        write_metrics_table(summary, metrics_table_csv_path, metrics_table_md_path)

    main_plot = output_dir / "main_intervals.png"
    all_series_plot = output_dir / "all_series_with_roles.png"
    _plot_main_series(generated["test"], events, intervals, main_plot)
    _plot_all_series_overview(
        generated["test"],
        events,
        intervals,
        feature_roles,
        all_series_plot,
    )
    if not final_artifacts_only and sync_scores is not None:
        all_score_bar_plots = _plot_all_sync_score_bars(
            sync_scores,
            feature_roles,
            output_dir,
            top_k,
            max_intervals=1,
        )

    manifest = {
        "data_dir": str(generated["data_dir"]),
        "generation_specs": str(generation_specs_path),
        "ground_truth_events": str(gt_events_path),
        "feature_errors": str(feature_errors_path),
        "detected_main_intervals": str(detected_intervals_path),
        "gdn_log": str(gdn_log_path) if gdn_log_path else "",
        "plots": [
            str(main_plot),
            str(all_series_plot),
        ]
        + [str(path) for path in all_score_bar_plots],
    }
    if not final_artifacts_only:
        manifest.update(
            {
                "sync_rankings": str(rankings_path),
                "sync_scores_all_features": str(sync_scores_path),
                "metrics_summary": str(summary_path),
                "metrics_table_csv": str(metrics_table_csv_path),
                "metrics_table_md": str(metrics_table_md_path),
            }
        )
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return summary, manifest


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate and evaluate a synthetic benchmark for synchronous anomalies."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--train-length", type=int, default=1200)
    parser.add_argument("--test-length", type=int, default=900)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-features", type=int, default=50)
    parser.add_argument("--num-sync-features", type=int, default=40)
    parser.add_argument("--num-events", type=int, default=1)
    parser.add_argument("--sync-features-per-event", type=int, default=8)
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_SYNC_AMPLITUDE_SCALE),
        default="medium",
        help="Single-run scenario controlling sync anomaly amplitude.",
    )
    parser.add_argument(
        "--sync-amplitude-scale",
        type=float,
        default=None,
        help="Override the scenario sync anomaly amplitude scale.",
    )
    parser.add_argument(
        "--main-amplitude",
        type=float,
        default=6.0,
        help="Amplitude injected into the main series for each synthetic main anomaly.",
    )
    parser.add_argument(
        "--benchmark-kind",
        choices=BENCHMARK_KINDS,
        default="additive",
        help="Synthetic injection type: additive spikes or relational dependency breaks.",
    )
    parser.add_argument(
        "--distractor-exclusion-radius",
        type=int,
        default=None,
        help="Keep distractor anomalies outside true main intervals expanded by this radius; defaults to --radius.",
    )
    parser.add_argument(
        "--feature-errors-source",
        choices=["gdn", "synthetic"],
        default="gdn",
        help="Use real GDN prediction errors or fast synthetic errors.",
    )
    parser.add_argument(
        "--main-detector",
        choices=["zscore", "oracle", "prophet"],
        default="prophet",
        help="External detector used to find main-series intervals.",
    )
    parser.add_argument("--z-threshold", type=float, default=3.2)
    parser.add_argument("--max-gap", type=int, default=4)
    parser.add_argument("--min-interval-length", type=int, default=5)
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--threshold-quantile", type=float, default=0.98)
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Ranking cutoff. Use 0 to default to --sync-features-per-event.",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument("--prophet-interval-width", type=float, default=0.7)
    parser.add_argument(
        "--max-main-intervals",
        type=int,
        default=1,
        help="Keep only the strongest N detected main intervals; use 0 to keep all.",
    )
    parser.add_argument(
        "--final-artifacts-only",
        action="store_true",
        help="Save only files needed by the final GDN baseline vs learned sync head experiment.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gdn-epochs", type=int, default=20)
    parser.add_argument("--gdn-slide-win", type=int, default=8)
    parser.add_argument("--gdn-batch", type=int, default=64)
    parser.add_argument("--gdn-dim", type=int, default=32)
    parser.add_argument("--gdn-topk", type=int, default=10)
    return parser


def main():
    args = build_parser().parse_args()
    try:
        summary, manifest = run_benchmark(
            dataset=args.dataset,
            output_dir=args.output_dir,
            train_length=args.train_length,
            test_length=args.test_length,
            seed=args.seed,
            num_features=args.num_features,
            num_sync_features=args.num_sync_features,
            num_events=args.num_events,
            sync_features_per_event=args.sync_features_per_event,
            scenario=args.scenario,
            sync_amplitude_scale=args.sync_amplitude_scale,
            main_amplitude=args.main_amplitude,
            benchmark_kind=args.benchmark_kind,
            distractor_exclusion_radius=args.distractor_exclusion_radius,
            feature_errors_source=args.feature_errors_source,
            main_detector=args.main_detector,
            z_threshold=args.z_threshold,
            max_gap=args.max_gap,
            min_interval_length=args.min_interval_length,
            radius=args.radius,
            threshold_quantile=args.threshold_quantile,
            top_k=args.top_k,
            iou_threshold=args.iou_threshold,
            prophet_interval_width=args.prophet_interval_width,
            max_main_intervals=args.max_main_intervals,
            final_artifacts_only=args.final_artifacts_only,
            device=args.device,
            gdn_epochs=args.gdn_epochs,
            gdn_slide_win=args.gdn_slide_win,
            gdn_batch=args.gdn_batch,
            gdn_dim=args.gdn_dim,
            gdn_topk=args.gdn_topk,
        )
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc

    print("Synthetic benchmark finished.")
    print(f"Data: {manifest['data_dir']}")
    if "metrics_summary" in manifest:
        print(f"Metrics: {manifest['metrics_summary']}")
    if "metrics_table_md" in manifest:
        print(f"Metrics table: {manifest['metrics_table_md']}")
    if "sync_rankings" in manifest:
        print(f"Rankings: {manifest['sync_rankings']}")
    print("Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("Plots:")
    for plot_path in manifest["plots"]:
        print(f"  {plot_path}")


if __name__ == "__main__":
    main()
