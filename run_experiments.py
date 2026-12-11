import argparse
import ast
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNS = json.loads((ROOT / "experiments.json").read_text(encoding="utf-8"))
EPISODES = 10
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def configure(source, scales):
    if not scales:
        return source
    assignments = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and ast.unparse(node.targets[0]) == "env_cfg"
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "registry.get_default_config"
    ]
    if len(assignments) != 1:
        raise ValueError("Expected one env_cfg = registry.get_default_config(...) assignment")
    node = assignments[0]
    lines = source.splitlines(keepends=True)
    changes = [
        f"{' ' * node.col_offset}env_cfg.reward_config.scales.{key} = {value!r}\n"
        for key, value in scales.items()
    ]
    lines[node.end_lineno:node.end_lineno] = changes
    return "".join(lines)


def execute(args, cwd, log):
    command = [sys.executable, "-u", *map(str, args)]
    with log.open("x", encoding="utf-8") as output:
        output.write(f"Command: {command!r}\n")
        output.flush()
        result = subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT)
        output.write(f"\nExit code: {result.returncode}\n")
    result.check_returncode()


def rewards(log):
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="replace"))
    blocks = re.split(r"Learning iteration\s+(\d+)\s*/\s*\d+", text, flags=re.I)
    points = []
    for step, block in zip(blocks[1::2], blocks[2::2]):
        matches = re.findall(rf"Mean reward\s*:\s*({NUMBER})", block, re.I)
        if matches:
            points.append((int(step), float(matches[-1])))
    return points


def success_count(log):
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="replace"))
    matches = re.findall(r"success rate\s*[:=]\s*(\d+)\s*/\s*(\d+)", text, re.I)
    if len(matches) != 1:
        raise ValueError(f"Expected one success-rate summary in {log}")
    successes, episodes = map(int, matches[0])
    if episodes != EPISODES or not 0 <= successes <= episodes:
        raise ValueError(f"Invalid evaluation summary in {log}")
    return successes


def run(upstream, results, recipe, num_envs):
    name = recipe["name"]
    print(f"Starting {name}", flush=True)
    run_dir = results / name
    checkpoints = upstream / "logs" / name
    if checkpoints.exists():
        raise FileExistsError(checkpoints)
    run_dir.mkdir()
    flags = ["--exp_name", name, "--seed", "1"]
    if "max_iters" in recipe:
        flags += ["--max_iters", str(recipe["max_iters"])]
    if num_envs is not None:
        flags += ["--num_envs", str(num_envs)]
    (run_dir / "requested_config.json").write_text(
        json.dumps({**recipe, "train_flags": flags, "eval_episodes": EPISODES}, indent=2),
        encoding="utf-8",
    )
    source = (upstream / "train.py").read_text(encoding="utf-8")
    entry = upstream / f".practice2_{name}.py"
    train_log = run_dir / "train.log"
    started = time.monotonic()
    with entry.open("x", encoding="utf-8") as script:
        script.write(configure(source, recipe.get("scale", {})))
    try:
        execute([entry, *flags], upstream, train_log)
    finally:
        entry.unlink()
    seconds = round(time.monotonic() - started, 2)
    (run_dir / "training_seconds.txt").write_text(str(seconds), encoding="utf-8")

    models = [path for path in checkpoints.glob("model_*.pt")
              if path.stem.removeprefix("model_").isdigit()]
    checkpoint = max(models, key=lambda path: int(path.stem.removeprefix("model_")))
    inference_log = run_dir / "inference.log"
    execute(["inference.py", "--checkpoint", checkpoint, "--episodes", EPISODES,
             "--record", run_dir / "inference.mp4"], upstream, inference_log)

    points = rewards(train_log)
    if not points or points[-1][0] != int(checkpoint.stem.removeprefix("model_")):
        raise ValueError(f"Could not match final mean reward to {checkpoint}")
    with (run_dir / "rewards.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", "mean_reward"])
        writer.writerows(points)
    successes = success_count(inference_log)
    metrics = dict(experiment=name, final_mean_reward=points[-1][1],
                   successes=successes, episodes=EPISODES,
                   success_rate_pct=100 * successes / EPISODES, training_seconds=seconds,
                   checkpoint=str(checkpoint.relative_to(upstream)))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run the course's five PandaPickCube PPO experiments")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--num-envs", type=int)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    results = args.results.resolve()
    for path in [upstream / "train.py", upstream / "inference.py"]:
        if not path.is_file():
            parser.error(f"Required course file is missing: {path}")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    results.mkdir(parents=True)
    failed = []
    for recipe in RUNS:
        try:
            run(upstream, results, recipe, args.num_envs)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            failed.append(recipe["name"])
            print(f"{recipe['name']}: {error}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
