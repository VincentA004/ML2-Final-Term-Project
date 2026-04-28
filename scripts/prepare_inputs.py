"""Write Boltz-2 YAML inputs for the final protein set."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTEINS_DIR = PROJECT_ROOT / "data" / "proteins"
INPUTS_DIR = PROJECT_ROOT / "data" / "inputs"
METADATA_FILE = PROJECT_ROOT / "data" / "metadata.json"


def fetch_canonical_sequence(pdb_id: str) -> str:
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id}/download"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    lines = r.text.splitlines()
    seq_chars: list[str] = []
    in_first_record = False
    for line in lines:
        if line.startswith(">"):
            if in_first_record:
                break
            in_first_record = True
            continue
        if in_first_record:
            seq_chars.append(line.strip())
    seq = "".join(seq_chars)
    if not seq:
        raise RuntimeError(f"RCSB FASTA for {pdb_id} returned no sequence")
    STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
    seq = "".join(c for c in seq if c in STANDARD)
    return seq


def write_yaml(pdb_id: str, sequence: str, out_path: Path) -> None:
    doc = {
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}}
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=str(METADATA_FILE))
    args = ap.parse_args()

    if not Path(args.metadata).exists():
        print(f"metadata.json not found at {args.metadata}")
        print("Expected shape: {\"PDBID\": {\"category\": \"A|B|C\", ...}, ...}")
        sys.exit(1)

    with open(args.metadata) as f:
        metadata: dict = json.load(f)

    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for pdb_id in sorted(metadata.keys()):
        seq = fetch_canonical_sequence(pdb_id)
        out = INPUTS_DIR / f"{pdb_id}.yaml"
        write_yaml(pdb_id, seq, out)
        meta_len = metadata[pdb_id].get("length", "?")
        print(f"  {pdb_id}: canonical={len(seq)} res  (metadata length={meta_len}) -> {out.relative_to(PROJECT_ROOT)}")
        time.sleep(0.1)

    print(f"\nWrote {len(metadata)} YAML inputs to {INPUTS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
