"""Compare a later JPlag benchmark with S-3's cited FIRE baseline."""
import argparse
import math
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from run import SCENARIOS, qrel_path, qrels, save_json, score, sha256


JAR_SHA256 = "952459d996b5ba398ed8f69083c767acb8d4220ef43e81c0cad97e1e430ffe2c"


def read_matches(path, ids):
    candidates = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split(";")
        left = ids[Path(parts[0]).name]
        for index in range(1, len(parts) - 1, 3):
            right = ids[Path(parts[index + 1]).name]
            pair = tuple(sorted((left, right)))
            candidates[pair] = max(candidates.get(pair, 0), float(parts[index + 2]) / 100)
    return candidates


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--benchmark", type=Path, required=True)
    cli.add_argument("--jar", type=Path, required=True)
    cli.add_argument("--language", choices=SCENARIOS, required=True)
    cli.add_argument("--scenario", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.scenario not in SCENARIOS[args.language] or sha256(args.jar) != JAR_SHA256:
        cli.error("Unsupported scenario or unrecognized JPlag JAR")
    folder = args.benchmark / "TEST_FULL" / args.language / args.scenario
    files = sorted(path for path in folder.iterdir() if path.is_file() and not path.name.startswith("."))
    if not files:
        cli.error("No benchmark input files found")
    args.out.mkdir(parents=True, exist_ok=True)
    qrel = qrel_path(args.data, args.language, args.scenario)
    evaluator = args.data / "soco14-update.py"
    labels = qrels(qrel)
    started = time.monotonic()
    java_lang, min_match = ("java19", "9") if args.language == "java" else ("c/c++", "12")
    with tempfile.TemporaryDirectory() as temp, (args.out / "jplag.log").open("wb") as log:
        output = Path(temp) / "jplag"
        input_root = Path(temp) / "input"
        input_root.mkdir()
        suffix = ".java" if args.language == "java" else ".cpp"
        staged = {}
        for path in files:
            name = path.name + suffix
            shutil.copyfile(path, input_root / name)
            staged[name] = path.name
        command = ["java", "-Xmx2g", "-jar", str(args.jar), "-vq", "-l", java_lang, "-t", min_match, "-r", str(output),
                   "-m", str(math.comb(len(files), 2)), "-c", *(str(input_root / name) for name in staged)]
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        candidates = read_matches(output / "matches_avg.csv", staged)
    ranked = sorted(((value, pair) for pair, value in candidates.items()), reverse=True)
    selected = [(left, right, value) for value, (left, right) in ranked[:len(labels)]]
    result = score(selected, labels, qrel, evaluator, args.out / args.scenario)
    save_json(args.out / "jplag.json", {
        "version": "2.12.1-SNAPSHOT", "jar_sha256": JAR_SHA256, "language": args.language,
        "scenario": args.scenario, "files": len(files), "candidate_pairs": len(candidates),
        "minimum_token_match": int(min_match), "top_n": len(labels), "result": result,
        "elapsed_seconds": time.monotonic() - started, "hardware": platform.platform(),
        "provenance": "reconstruction", "command": command,
    })
    print(result)


if __name__ == "__main__":
    main()
