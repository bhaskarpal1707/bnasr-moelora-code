from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator
)


# ============================================================
# CONFIGURATION
# ============================================================

LOG_DIR = Path(
    "/home/ujjwal/bnasr-moelora/results/logs/"
    "whisper_static_K1_r8_seed42_2"
)


OUTPUT_DIR = Path(
    "/home/ujjwal/bnasr-moelora/results/visualizations_2/"
    "whisper_static_K1_r8_seed42_2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# METRICS TO EXTRACT
# ============================================================

METRICS = [
    "loss/asr",
    "loss/balance",
    "loss/total",
    "loss/validation",
    "expert_utilization/P_0",
    "expert_utilization/entropy",
    "expert_utilization/entropy_normalized",
]


# ============================================================
# FIND TENSORBOARD EVENT FILES
# ============================================================

event_files = sorted(
    LOG_DIR.glob("events.out.tfevents.*")
)

print(f"\nFound {len(event_files)} TensorBoard event files\n")


# Dictionary to store all metric values
metrics_data = {
    metric: []
    for metric in METRICS
}


# ============================================================
# READ EVENT FILES
# ============================================================

for event_file in event_files:

    try:

        print(
            f"Reading: {event_file.name}"
        )

        ea = EventAccumulator(
            str(event_file),
            size_guidance={
                "scalars": 0
            }
        )

        ea.Reload()

        available_tags = ea.Tags().get(
            "scalars",
            []
        )

        for metric in METRICS:

            if metric in available_tags:

                events = ea.Scalars(metric)

                for event in events:

                    metrics_data[metric].append(
                        {
                            "step": event.step,
                            "value": event.value,
                            "wall_time": event.wall_time,
                            "source_file": event_file.name,
                        }
                    )

    except Exception as e:

        print(
            f"\nWARNING: Could not read "
            f"{event_file.name}"
        )

        print(f"Reason: {e}\n")


# ============================================================
# CREATE CLEAN DATAFRAMES
# ============================================================

dfs = {}

print("\n" + "=" * 70)
print("METRIC SUMMARY")
print("=" * 70)


for metric, values in metrics_data.items():

    if not values:

        print(
            f"{metric}: NO DATA FOUND"
        )

        continue


    # Convert to DataFrame
    df = pd.DataFrame(values)


    # Sort by training step and time
    df = df.sort_values(
        ["step", "wall_time"]
    )


    # Training was resumed multiple times.
    # Keep the latest value for duplicate steps.
    df = df.drop_duplicates(
        subset="step",
        keep="last"
    )


    # Sort again by step
    df = df.sort_values(
        "step"
    ).reset_index(
        drop=True
    )


    # Store DataFrame
    dfs[metric] = df


    # Create safe filename
    safe_name = metric.replace(
        "/",
        "_"
    )


    # Save CSV
    csv_path = (
        OUTPUT_DIR /
        f"{safe_name}.csv"
    )


    df.to_csv(
        csv_path,
        index=False
    )


    print(
        f"{metric:40s} | "
        f"{len(df):6d} points | "
        f"step {df['step'].min()} "
        f"-> {df['step'].max()}"
    )


# ============================================================
# PLOTTING FUNCTION
# ============================================================

def plot_metric(
    metric,
    title,
    ylabel,
    smooth_window=None,
):

    if metric not in dfs:

        print(
            f"\nSkipping {metric}: "
            f"no data found"
        )

        return


    df = dfs[metric]


    plt.figure(
        figsize=(12, 5)
    )


    # Raw values
    plt.plot(
        df["step"],
        df["value"],
        alpha=0.35,
        label="Raw"
    )


    # Moving average
    if smooth_window is not None:

        smoothed = (
            df["value"]
            .rolling(
                window=smooth_window,
                min_periods=1
            )
            .mean()
        )


        plt.plot(
            df["step"],
            smoothed,
            linewidth=2,
            label=(
                f"Moving Average "
                f"({smooth_window})"
            )
        )


    plt.xlabel(
        "Global Step"
    )

    plt.ylabel(
        ylabel
    )

    plt.title(
        title
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()


    safe_name = metric.replace(
        "/",
        "_"
    )


    output_path = (
        OUTPUT_DIR /
        f"{safe_name}.png"
    )


    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    print(
        f"Saved plot: "
        f"{output_path}"
    )


# ============================================================
# GENERATE LOSS PLOTS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PLOTS")
print("=" * 70)


plot_metric(
    metric="loss/total",
    title="Total Training Loss",
    ylabel="Loss",
    smooth_window=50,
)


plot_metric(
    metric="loss/asr",
    title="ASR Training Loss",
    ylabel="ASR Loss",
    smooth_window=50,
)


plot_metric(
    metric="loss/balance",
    title="MoE Load Balancing Loss",
    ylabel="Balance Loss",
    smooth_window=50,
)


plot_metric(
    metric="loss/validation",
    title="Validation Loss",
    ylabel="Validation Loss",
    smooth_window=None,
)


# ============================================================
# GENERATE EXPERT UTILIZATION PLOTS
# ============================================================

plot_metric(
    metric="expert_utilization/P_0",
    title="Expert Utilization Probability (P_0)",
    ylabel="Probability",
    smooth_window=50,
)


plot_metric(
    metric="expert_utilization/entropy",
    title="Expert Routing Entropy",
    ylabel="Entropy",
    smooth_window=50,
)


plot_metric(
    metric="expert_utilization/entropy_normalized",
    title="Normalized Expert Routing Entropy",
    ylabel="Normalized Entropy",
    smooth_window=50,
)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("VISUALIZATION COMPLETE")
print("=" * 70)

print(
    f"\nOutput directory:\n"
    f"{OUTPUT_DIR}"
)

print()