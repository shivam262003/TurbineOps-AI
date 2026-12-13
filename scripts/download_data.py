"""Download the original UCI yearly CSV files (dataset DOI: 10.24432/C5WC95)."""

import argparse
from pathlib import Path
import sys
import urllib.request
import zipfile

DEFAULT_URL = (
    "https://archive.ics.uci.edu/static/public/551/"
    "gas%2Bturbine%2Bco%2Band%2Bnox%2Bemission%2Bdata%2Bset.zip"
)


def download_and_extract(destination: Path, url: str = DEFAULT_URL) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / "uci_gas_turbine_dataset.zip"
    print(f"Downloading the UCI archive to {archive_path} ...")
    try:
        urllib.request.urlretrieve(url, archive_path)
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection or download the ZIP "
            "manually from https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set "
            f"and place it in {destination}. Original error: {exc}"
        ) from exc

    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        extracted = []
        for year in range(2011, 2016):
            wanted = f"gt_{year}.csv"
            match = next((name for name in names if Path(name).name.lower() == wanted), None)
            if not match:
                raise RuntimeError(f"Could not find {wanted} inside the downloaded ZIP.")
            content = archive.read(match)
            (destination / wanted).write_bytes(content)
            extracted.append(wanted)

    print("Downloaded files:")
    for name in extracted:
        print(f"  - {destination / name}")
    print("The raw ZIP is kept for provenance; do not edit the original CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/raw"))
    parser.add_argument("--url", default=DEFAULT_URL, help="Optional mirror URL for the UCI ZIP.")
    args = parser.parse_args()
    try:
        download_and_extract(args.destination, args.url)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
