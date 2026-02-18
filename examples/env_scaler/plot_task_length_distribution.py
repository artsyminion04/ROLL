"""Plot distributions for EnvScaler datasets."""

import json
import re

import matplotlib.pyplot as plt
from datasets import load_dataset


def count_subtasks(task_text: str) -> int:
    """Count numbered subtasks in a task description.

    Matches lines starting with a number followed by a period or parenthesis,
    e.g. "1. ...", "2. ...", "3) ...".
    """
    matches = re.findall(r"(?:^|\n)\s*(\d+)\s*[.)]\s", task_text)
    if not matches:
        return 1
    return max(int(m) for m in matches)


def main() -> None:
    dataset = load_dataset("XXHStudyHard/EnvScaler-SFT-Scenario", split="train")

    subtask_counts = [count_subtasks(row["task"]) for row in dataset]

    min_count = min(subtask_counts)
    max_count = max(subtask_counts)
    avg_count = sum(subtask_counts) / len(subtask_counts)

    print(f"Total tasks: {len(subtask_counts)}")
    print(f"Subtask count range: {min_count} - {max_count}")
    print(f"Average subtask count: {avg_count:.2f}")

    bins = range(min_count, max_count + 2)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(subtask_counts, bins=bins, edgecolor="black", alpha=0.7, align="left")
    ax.set_xlabel("Number of Subtasks")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Subtask Counts\n(XXHStudyHard/EnvScaler-SFT-Scenario)")
    ax.set_xticks(range(min_count, max_count + 1))

    stats_text = f"n={len(subtask_counts)}  min={min_count}  max={max_count}  avg={avg_count:.1f}"
    ax.text(0.98, 0.95, stats_text, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.savefig("examples/env_scaler/task_length_sft_distribution.png", dpi=150)
    print("Saved to examples/env_scaler/task_length_distribution.png")
    plt.show()


def plot_traj_completion_lengths() -> None:
    """Plot the distribution of gold completion lengths (number of messages) from EnvScaler-SFT-Traj-9K."""
    dataset = load_dataset("XXHStudyHard/EnvScaler-SFT-Traj-9K", split="train")

    entries = [
        (row["task_info"]["task_id"], len(json.loads(row["messages"])))
        for row in dataset
        if row["traj_type"] == "non_conversation"
    ]
    msg_counts = [count for _, count in entries]

    min_len = min(msg_counts)
    max_len = max(msg_counts)
    avg_len = sum(msg_counts) / len(msg_counts)
    median_len = sorted(msg_counts)[len(msg_counts) // 2]

    print(f"\n--- Gold Completion Lengths (EnvScaler-SFT-Traj-9K) ---")
    print(f"Total trajectories: {len(msg_counts)}")
    print(f"Message count range: {min_len} - {max_len}")
    print(f"Average: {avg_len:.1f}  Median: {median_len}")

    # Print sample task_ids per bucket
    num_bins = 50
    bin_width = (max_len - min_len) / num_bins
    buckets: dict[int, list[str]] = {}
    for task_id, count in entries:
        bucket = int((count - min_len) / bin_width) if bin_width > 0 else 0
        bucket = min(bucket, num_bins - 1)
        buckets.setdefault(bucket, []).append(task_id)

    print(f"\nSample task_ids per bucket (bucket_idx: msg_range -> task_ids):")
    for b in sorted(buckets):
        lo = min_len + int(b * bin_width)
        hi = min_len + int((b + 1) * bin_width)
        sample = buckets[b][:6]
        print(f"  [{lo}-{hi}) ({len(buckets[b])} total): {sample}")

    _, ax = plt.subplots(figsize=(10, 6))
    ax.hist(msg_counts, bins=50, edgecolor="black", alpha=0.7)
    ax.set_xlabel("Number of Messages")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Gold Completion Lengths (non-conversation)\n(XXHStudyHard/EnvScaler-SFT-Traj-9K)")
    ax.axvline(avg_len, color="red", linestyle="--", linewidth=1, label=f"mean={avg_len:.1f}")
    ax.axvline(median_len, color="orange", linestyle="--", linewidth=1, label=f"median={median_len}")
    ax.legend()

    stats_text = f"n={len(msg_counts)}  min={min_len}  max={max_len}  avg={avg_len:.1f}  med={median_len}"
    ax.text(0.98, 0.95, stats_text, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.savefig("examples/env_scaler/traj_completion_length_distribution.png", dpi=150)
    print("Saved to examples/env_scaler/traj_completion_length_distribution.png")
    plt.show()


if __name__ == "__main__":
    plot_traj_completion_lengths()
