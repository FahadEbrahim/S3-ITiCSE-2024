"""Run Dolos on one SOCO scenario and score its highest-similarity pairs."""
import argparse
import csv
import heapq
import platform
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from run import SCENARIOS, qrel_path, qrels, save_json, score, sha256


def ranked_pairs(path, limit):
    with path.open(encoding="utf-8", newline="") as stream:
        def candidates():
            for row in csv.DictReader(stream):
                a, b = sorted(Path(row[key]).name for key in ("leftFilePath", "rightFilePath"))
                yield float(row["similarity"]), a, b

        return [(a, b, similarity) for similarity, a, b in heapq.nlargest(limit, candidates())]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--raw-zip", type=Path, required=True)
    cli.add_argument("--dolos", default="dolos", help="Path to the Dolos 2.5.1 executable.")
    cli.add_argument("--language", choices=SCENARIOS, required=True)
    cli.add_argument("--scenario", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.scenario not in SCENARIOS[args.language]:
        cli.error("Scenario does not belong to the language")
    archive_sha = sha256(args.raw_zip)
    version = subprocess.check_output([args.dolos, "--version"], text=True).strip()
    if not version.startswith("Dolos v2.5.1\n"):
        raise ValueError("Expected the pinned Dolos 2.5.1 executable")
    evaluator = args.data / "soco14-update.py"
    qrel = qrel_path(args.data, args.language, args.scenario)
    labels = qrels(qrel)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(args.raw_zip) as archive:
        stage = Path(temp)
        source = stage / "code"
        source.mkdir()
        scope = f"/{args.language}/{args.scenario}/"
        files = []
        for member in sorted(archive.namelist()):
            if scope in member and not member.endswith("/"):
                path = source / Path(member).name
                path.write_bytes(archive.read(member))
                files.append(str(path))
        if not files:
            raise ValueError(f"No {args.language} files for scenario {args.scenario} in the ZIP")
        output = stage / "dolos"
        command = [args.dolos, "run", "-l", args.language, "-f", "csv", "-o", str(output),
                   "-k", "23", "-w", "17", *files]
        with (args.out / "dolos.log").open("wb") as log:
            subprocess.run(command, check=True, timeout=240, stdout=log, stderr=subprocess.STDOUT)
        result_file = output / "pairs.csv"
        scores_sha = sha256(result_file)
        result = score(ranked_pairs(result_file, len(labels)), labels, qrel, evaluator, args.out / args.scenario)
    save_json(args.out / "fresh-dolos.json", {
        "version": version, "command": command, "language": args.language, "scenario": args.scenario,
        "input_archive_sha256": archive_sha, "pairs_csv_sha256": scores_sha, "files": len(files),
        "elapsed_seconds": time.monotonic() - started, "hardware": platform.platform(),
        "provenance": "fresh rerun", "metrics": result,
    })
    print(result)


if __name__ == "__main__":
    main()
