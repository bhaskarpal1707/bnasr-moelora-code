from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator
)


# ============================================================
# CONFIGURATION
# ============================================================

# LOG_DIR = Path(
#     "/home/ujjwal/bnasr-moelora/results/logs/"
#     "whisper_static_K1_r8_seed42_5"
# )
# OUTPUT_DIR = Path(
#     "/home/ujjwal/bnasr-moelora/results/visualizations_5/"
#     "whisper_static_K1_r8_seed42_5"
# )

# ------------------

# LOG_DIR = Path(
#     "/home/ujjwal/bnasr-moelora/results/logs/"
#     "whisper_phi_pool_K3_r8_seed42_pool_1"
# )
# OUTPUT_DIR = Path(
#     "/home/ujjwal/bnasr-moelora/results/visualizations_pool_1/"
#     "whisper_phi_pool_K3_r8_seed42_pool_1"
# )

# -----------------

LOG_DIR = Path(
    "/home/ujjwal/bnasr-moelora/results/structured_logs/whisper_static_K1_r8_seed42"
)
OUTPUT_DIR = Path(
    "/home/ujjwal/bnasr-moelora/results/structured_visualization/whisper_static_K1_r8_seed42"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# METRICS
# ============================================================

METRICS = [
    "loss/total",
    "loss/asr",
    "loss/balance",
    "loss/validation",
    "expert_utilization/P_0",
    "expert_utilization/entropy",
    "expert_utilization/entropy_normalized",
]


# ============================================================
# FIND EVENT FILES
# ============================================================

event_files = sorted(
    LOG_DIR.glob("events.out.tfevents.*")
)

print(f"\nFound {len(event_files)} TensorBoard event files")


if not event_files:
    raise FileNotFoundError(
        f"No TensorBoard event files found in:\n{LOG_DIR}"
    )


# ============================================================
# STORE METRICS
# ============================================================

metrics_data = {
    metric: []
    for metric in METRICS
}


# ============================================================
# READ ALL EVENT FILES
# ============================================================

print("\nReading TensorBoard event files...\n")


for event_file in event_files:

    try:

        print(f"Reading: {event_file.name}")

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
                        }
                    )

    except Exception as e:

        print(
            f"\nWARNING: Could not read "
            f"{event_file.name}"
        )

        print(f"Reason: {e}\n")


# ============================================================
# CLEAN DATA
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


    df = pd.DataFrame(values)


    # Sort by step and timestamp
    df = df.sort_values(
        ["step", "wall_time"]
    )


    # Multiple training resumes can create duplicate steps.
    # Keep the newest value.
    df = df.drop_duplicates(
        subset="step",
        keep="last"
    )


    # Sort final data by step
    df = df.sort_values(
        "step"
    ).reset_index(
        drop=True
    )


    dfs[metric] = df


    print(
        f"{metric:40s} | "
        f"{len(df):6d} points | "
        f"Step {df['step'].min()} -> "
        f"{df['step'].max()}"
    )


# ============================================================
# SMOOTHING FUNCTION
# ============================================================

def moving_average(series, window=50):

    return series.rolling(
        window=window,
        min_periods=1
    ).mean()


# ============================================================
# PLOT FUNCTION
# ============================================================

def plot_metric(
    ax,
    metric,
    title,
    ylabel,
    color,
    smooth_window=50,
):

    if metric not in dfs:

        ax.text(
            0.5,
            0.5,
            "No data available",
            horizontalalignment="center",
            verticalalignment="center",
            transform=ax.transAxes,
            fontsize=14,
        )

        ax.set_title(title)

        return


    df = dfs[metric]


    # --------------------------------------------------------
    # RAW DATA
    # --------------------------------------------------------

    ax.plot(
        df["step"],
        df["value"],
        color=color,
        alpha=0.25,
        linewidth=1,
        label="Raw",
    )


    # --------------------------------------------------------
    # SMOOTHED DATA
    # --------------------------------------------------------

    if smooth_window is not None:

        smoothed = moving_average(
            df["value"],
            window=smooth_window,
        )


        ax.plot(
            df["step"],
            smoothed,
            color=color,
            linewidth=2.5,
            label=f"Moving Average ({smooth_window})",
        )


    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=10,
    )


    ax.set_xlabel(
        "Global Step",
        fontsize=11,
    )


    ax.set_ylabel(
        ylabel,
        fontsize=11,
    )


    ax.grid(
        alpha=0.25,
        linestyle="--",
    )


    ax.legend(
        fontsize=9,
    )


# ============================================================
# CREATE DASHBOARD
# ============================================================

print("\nCreating dashboard...")


fig = plt.figure(
    figsize=(20, 22)
)


# Grid:
#
# Row 1: Total Loss | ASR Loss
# Row 2: Balance Loss | Validation Loss
# Row 3: Expert P_0 | Expert Entropy
# Row 4: Normalized Entropy (Full Width)


grid = fig.add_gridspec(
    nrows=4,
    ncols=2,
    hspace=0.45,
    wspace=0.25,
)


# ============================================================
# LOSS METRICS
# ============================================================

ax1 = fig.add_subplot(
    grid[0, 0]
)

plot_metric(
    ax=ax1,
    metric="loss/total",
    title="Total Training Loss",
    ylabel="Loss",
    color="tab:blue",
    smooth_window=50,
)


ax2 = fig.add_subplot(
    grid[0, 1]
)

plot_metric(
    ax=ax2,
    metric="loss/asr",
    title="ASR Training Loss",
    ylabel="ASR Loss",
    color="tab:green",
    smooth_window=50,
)


ax3 = fig.add_subplot(
    grid[1, 0]
)

plot_metric(
    ax=ax3,
    metric="loss/balance",
    title="MoE Load Balancing Loss",
    ylabel="Balance Loss",
    color="tab:orange",
    smooth_window=50,
)


ax4 = fig.add_subplot(
    grid[1, 1]
)

plot_metric(
    ax=ax4,
    metric="loss/validation",
    title="Validation Loss",
    ylabel="Validation Loss",
    color="tab:red",
    smooth_window=None,
)


# ============================================================
# EXPERT UTILIZATION METRICS
# ============================================================

ax5 = fig.add_subplot(
    grid[2, 0]
)

plot_metric(
    ax=ax5,
    metric="expert_utilization/P_0",
    title="Expert Utilization Probability (P_0)",
    ylabel="Probability",
    color="tab:purple",
    smooth_window=50,
)


ax6 = fig.add_subplot(
    grid[2, 1]
)

plot_metric(
    ax=ax6,
    metric="expert_utilization/entropy",
    title="Expert Routing Entropy",
    ylabel="Entropy",
    color="tab:brown",
    smooth_window=50,
)


# ============================================================
# NORMALIZED ENTROPY - FULL WIDTH
# ============================================================

ax7 = fig.add_subplot(
    grid[3, :]
)

plot_metric(
    ax=ax7,
    metric="expert_utilization/entropy_normalized",
    title="Normalized Expert Routing Entropy",
    ylabel="Normalized Entropy",
    color="tab:pink",
    smooth_window=50,
)


# ============================================================
# DASHBOARD TITLE
# ============================================================

fig.suptitle(
    "whisper_static_K1_r8_seed42_static_bs_1_mbs1\n"
    "Training Loss and Expert Utilization Dashboard",
    fontsize=22,
    fontweight="bold",
    y=0.98,
)


# ============================================================
# SAVE DASHBOARD
# ============================================================

output_path = (
    OUTPUT_DIR /
    "training_dashboard.png"
)


plt.savefig(
    output_path,
    dpi=250,
    bbox_inches="tight",
)


plt.close()


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("DASHBOARD CREATED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nSaved dashboard:\n"
    f"{output_path}"
)

print()


