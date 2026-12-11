import argparse
import csv
import json
from pathlib import Path

from run_experiments import RUNS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    names = [run["name"] for run in RUNS]
    files = [args.results / name / "metrics.json" for name in names]
    if not all(path.is_file() for path in files):
        parser.error("All five measured metrics.json files are required")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    baseline = rows[0]
    for row in rows:
        row["delta_mean_reward"] = row["final_mean_reward"] - baseline["final_mean_reward"]
        row["delta_success_pp"] = row["success_rate_pct"] - baseline["success_rate_pct"]

    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    for name in names:
        with (args.results / name / "rewards.csv").open(encoding="utf-8") as stream:
            points = list(csv.DictReader(stream))
        axis.plot([int(row["iteration"]) for row in points],
                  [float(row["mean_reward"]) for row in points], label=name)
    axis.set(xlabel="PPO iteration", ylabel="Mean reward (run-specific weights)")
    axis.legend()
    fig.savefig(args.results / "mean_reward.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    bars = axis.barh(names, [row["success_rate_pct"] for row in rows])
    axis.bar_label(bars, labels=[f"{row['successes']}/{row['episodes']}" for row in rows],
                   padding=4)
    axis.set(xlim=(0, 115), xlabel="Success rate (%)")
    axis.set_xticks(range(0, 101, 20))
    axis.invert_yaxis()
    fig.savefig(args.results / "success_rate.png", dpi=160)
    plt.close(fig)

    with (args.results / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
