"""Run all fault-injection and control scenarios from data/test/manifest.csv."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_csv
from src.make_test_data import CONTROL_SCENARIOS, FAULT_SCENARIOS, MANIFEST_PATH
from src.run_holdout import (
    count_false_alarm_episodes,
    load_production_pipeline,
    plot_replay,
    replay_dataframe,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained profile across all generated scenario CSVs."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to evaluate (default: %(default)s).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(MANIFEST_PATH),
        help="Path to scenario manifest CSV (default: %(default)s).",
    )
    return parser.parse_args()


def plot_scenario_overview(
    profile: str,
    scenario: str,
    traces_by_severity: dict[str, list[np.ndarray]],
    fault_window: tuple[int, int] | None,
    out_path: Path,
) -> None:
    """Plot median score trace across seeds per severity for one scenario."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.4))

    ax.axhspan(0, 30, color="#2ecc71", alpha=0.12)
    ax.axhspan(30, 70, color="#f39c12", alpha=0.13)
    ax.axhspan(70, 100, color="#e74c3c", alpha=0.12)
    ax.axhline(30, color="#27ae60", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(70, color="#c0392b", linestyle="--", linewidth=0.8, alpha=0.7)

    if fault_window is not None:
        ax.axvspan(
            fault_window[0],
            fault_window[1],
            color="#7f8c8d",
            alpha=0.20,
            label="Fault Window",
        )

    palette = {
        "mild": "#3498db",
        "moderate": "#e67e22",
        "severe": "#c0392b",
        "control": "#1f4e79",
    }
    for severity, score_list in traces_by_severity.items():
        mat = np.vstack(score_list)
        median_trace = np.median(mat, axis=0)
        x = np.arange(len(median_trace))
        ax.plot(
            x,
            median_trace,
            label=f"{severity} (median of {len(score_list)} seeds)",
            color=palette.get(severity, "#2c3e50"),
            linewidth=1.5,
        )

    ax.set_ylim(0, 102)
    ax.set_xlabel("Reading Index (1 Hz)")
    ax.set_ylabel("Median Score (%)")
    ax.set_title(f"Scenario Overview ({profile}): {scenario}")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_scenarios(profile: str, manifest_path: Path = MANIFEST_PATH) -> pd.DataFrame:
    """Replay every manifest CSV, aggregate per-(scenario, severity) metrics, and plot."""
    pipeline = load_production_pipeline(profile)
    manifest = pd.read_csv(manifest_path)
    out_dir = config.get_results_dir(profile) / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Scenario Evaluation | profile={profile} | backend={pipeline.backend_name} | "
        f"runs={len(manifest)} ==="
    )

    per_run_rows = []
    traces: dict[tuple[str, str], list[np.ndarray]] = {}
    example_runs: dict[str, tuple[pd.DataFrame, int, int]] = {}

    for row in manifest.itertuples(index=False):
        scenario = str(row.scenario)
        severity = str(row.severity)
        seed = int(row.seed)
        file_path = Path(str(row.file))
        fault_start = int(row.fault_start)
        fault_end = int(row.fault_end)
        is_fault = fault_start >= 0

        df_raw = load_csv(file_path, is_anomaly_free=False)
        res = replay_dataframe(df_raw, pipeline, apply_clean=True)

        scores = res["score"].to_numpy(dtype=np.float64)
        bands = res["band"].to_numpy()
        alerts = res["alert"].to_numpy(dtype=bool)
        y = res["true_label"].to_numpy(dtype=int)

        traces.setdefault((scenario, severity), []).append(scores)

        # Save moderate (or control) seed 0 for detailed example plot
        target_sev = "moderate" if is_fault else "control"
        if severity == target_sev and seed == 0:
            example_runs[scenario] = (res, fault_start, fault_end)

        max_score = float(np.max(scores))
        warn_s = round(float(np.sum(bands == "Warning")) / float(config.SAMPLE_RATE_HZ), 2)
        anom_s = round(float(np.sum(bands == "Anomaly")) / float(config.SAMPLE_RATE_HZ), 2)
        fa_total = count_false_alarm_episodes(alerts, y)
        normal_rows = int(np.sum(y == 0))

        if is_fault:
            pre_alerts = alerts[:fault_start]
            pre_labels = y[:fault_start]
            fa_before = count_false_alarm_episodes(pre_alerts, pre_labels)

            fault_alert_idxs = np.where(alerts[fault_start:fault_end])[0]
            if len(fault_alert_idxs) > 0:
                first_alert = int(fault_start + fault_alert_idxs[0])
                delay_s: float | str = round(
                    (first_alert - fault_start) / float(config.SAMPLE_RATE_HZ), 2
                )
                post_end = min(len(alerts), fault_end + 60)
                cleared_60 = bool(np.any(~alerts[fault_end:post_end]))
            else:
                first_alert = "missed"
                delay_s = "missed"
                cleared_60 = np.nan
        else:
            fa_before = fa_total
            any_alert_idxs = np.where(alerts)[0]
            first_alert = int(any_alert_idxs[0]) if len(any_alert_idxs) > 0 else "none"
            delay_s = "n/a"
            cleared_60 = np.nan

        per_run_rows.append(
            {
                "scenario": scenario,
                "severity": severity,
                "seed": seed,
                "file": file_path.as_posix(),
                "fault_start": fault_start,
                "fault_end": fault_end,
                "normal_rows": normal_rows,
                "max_score": round(max_score, 4),
                "first_alert_index": first_alert,
                "detection_delay_s": delay_s,
                "false_alarm_episodes_before_fault": fa_before,
                "false_alarm_episodes_total": fa_total,
                "alert_cleared_60s": cleared_60,
                "warning_seconds": warn_s,
                "anomaly_seconds": anom_s,
            }
        )

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(out_dir / "per_run.csv", index=False)

    # Aggregate per (scenario, severity)
    summary_rows = []
    group_order = list(dict.fromkeys(zip(manifest["scenario"], manifest["severity"])))
    for scenario, severity in group_order:
        sub = per_run_df[
            (per_run_df["scenario"] == scenario) & (per_run_df["severity"] == severity)
        ]
        is_fault = scenario in FAULT_SCENARIOS
        n_runs = len(sub)
        total_normal_hours = float(sub["normal_rows"].sum()) / (
            float(config.SAMPLE_RATE_HZ) * 3600.0
        )
        fa_total = int(sub["false_alarm_episodes_total"].sum())
        fa_per_hr = fa_total / total_normal_hours if total_normal_hours > 0 else 0.0

        if is_fault:
            numeric_delays = pd.to_numeric(sub["detection_delay_s"], errors="coerce").dropna()
            det_rate = float(len(numeric_delays)) / float(n_runs)
            within_60_rate = float(np.sum(numeric_delays <= 60.0)) / float(n_runs)
            median_delay: float | str = (
                round(float(np.median(numeric_delays)), 2)
                if len(numeric_delays) > 0
                else "missed"
            )
            worst_delay: float | str = (
                round(float(np.max(numeric_delays)), 2)
                if len(numeric_delays) > 0
                else "missed"
            )
            clears = sub["alert_cleared_60s"].dropna()
            clears_rate: float | str = (
                round(float(clears.astype(bool).mean()), 4) if len(clears) > 0 else "n/a"
            )
        else:
            det_rate = np.nan
            within_60_rate = np.nan
            median_delay = "n/a"
            worst_delay = "n/a"
            clears_rate = "n/a"

        summary_rows.append(
            {
                "scenario": scenario,
                "severity": severity,
                "n_runs": n_runs,
                "detection_rate": round(det_rate, 4) if not np.isnan(det_rate) else "n/a",
                "within_60s_rate": (
                    round(within_60_rate, 4) if not np.isnan(within_60_rate) else "n/a"
                ),
                "median_delay_s": median_delay,
                "worst_delay_s": worst_delay,
                "fa_episodes_total": fa_total,
                "fa_per_normal_hour": round(fa_per_hr, 2),
                "alert_clears_rate": clears_rate,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    # Overview PNG per scenario + detailed moderate/control example PNG per scenario
    all_scenarios = list(FAULT_SCENARIOS) + list(CONTROL_SCENARIOS)
    for scenario in all_scenarios:
        sev_map = {
            sev: traces[(sc, sev)]
            for (sc, sev) in traces
            if sc == scenario
        }
        fw = (300, 700) if scenario in FAULT_SCENARIOS else None
        plot_scenario_overview(
            profile=profile,
            scenario=scenario,
            traces_by_severity=sev_map,
            fault_window=fw,
            out_path=out_dir / f"{scenario}_overview.png",
        )
        if scenario in example_runs:
            ex_df, f_start, f_end = example_runs[scenario]
            ex_sev = "moderate" if scenario in FAULT_SCENARIOS else "control"
            plot_replay(
                title=f"Example Run ({profile}): {scenario} ({ex_sev}, seed=0)",
                scores=ex_df["score"].to_numpy(dtype=np.float64),
                alerts=ex_df["alert"].to_numpy(dtype=bool),
                true_labels=ex_df["true_label"].to_numpy(dtype=int),
                out_path=out_dir / f"{scenario}_example.png",
                fault_window=(f_start, f_end) if f_start >= 0 else None,
            )

    print("\n--- Scenario Summary ---")
    print(summary_df.to_string(index=False))

    print("\n--- Informational Pass/Fail Report ---")
    for ctrl in ("normal_baseline", "sensor_glitch", "slow_drift"):
        row = summary_df[summary_df["scenario"] == ctrl].iloc[0]
        fa = int(row["fa_episodes_total"])
        if ctrl in ("normal_baseline", "sensor_glitch"):
            status = "PASS" if fa == 0 else "FAIL"
            print(f"  [{status}] {ctrl}: false-alarm episodes = {fa} (expected 0)")
        else:
            print(f"  [INFO] {ctrl}: false-alarm episodes = {fa} (slow thermal drift control)")

    for sc in FAULT_SCENARIOS:
        for sev in ("mild", "moderate", "severe"):
            row = summary_df[
                (summary_df["scenario"] == sc) & (summary_df["severity"] == sev)
            ].iloc[0]
            if sev == "severe":
                w60 = float(row["within_60s_rate"])
                status = "PASS" if w60 >= 0.90 else "FAIL"
                print(
                    f"  [{status}] {sc} (severe): within-60s={w60:.1%} "
                    f"(det_rate={float(row['detection_rate']):.1%}, "
                    f"median_delay={row['median_delay_s']}s, expected >=90% within 60s)"
                )
            else:
                print(
                    f"  [INFO] {sc} ({sev}): det_rate={float(row['detection_rate']):.1%}, "
                    f"median_delay={row['median_delay_s']}s"
                )

    print(f"\nSaved scenario outputs to {out_dir.as_posix()}")
    return summary_df


def main() -> None:
    """CLI entry point for scenario evaluation."""
    args = parse_args()
    run_scenarios(args.profile, Path(args.manifest))


if __name__ == "__main__":
    main()
