"""Download and verify the historical SOCO_SBERT archive from Hugging Face."""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


ARCHIVE_URL = (
    "https://huggingface.co/datasets/buelfhood/soco-sbert-historical/resolve/"
    "d2bb3567edac3847dd6b3e194bdc624826b5bf99/SOCO_SBERT.zip"
)
ARCHIVE_SHA256 = "be186daf85cfdbc787f7217a0ff826a9adcb9c03af2f4e1ba42c14571d2a428f"
ARCHIVE_BYTES = 13_403_929
RANGE_BYTES = 4 * 1024 * 1024
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "local"


def download(output):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use --out to choose another directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        archive = work / "SOCO_SBERT.zip"
        with archive.open("wb") as stream:
            # Short range requests avoid a truncated transfer from the Hub's storage endpoint.
            for start in range(0, ARCHIVE_BYTES, RANGE_BYTES):
                end = min(start + RANGE_BYTES, ARCHIVE_BYTES) - 1
                request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=60) as response:
                    part = response.read()
                    expected_range = f"bytes {start}-{end}/{ARCHIVE_BYTES}"
                    if response.headers.get("Content-Range") != expected_range or len(part) != end - start + 1:
                        raise ValueError(f"Incomplete SOCO_SBERT.zip download at bytes {start}-{end}")
                    stream.write(part)
        with archive.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise ValueError("SOCO_SBERT.zip checksum differs from the verified historical archive")
        staged = work / "snapshot"
        with ZipFile(archive) as bundle:
            bundle.extractall(staged)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    download(args.out)
    print(f"Verified historical SOCO inputs are in {args.out}")


if __name__ == "__main__":
    main()
