"""Collect RCSB candidates for the three protein categories."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import requests
from rcsbsearchapi import rcsb_attributes as attrs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAND_DIR = PROJECT_ROOT / "data" / "candidates"

TOP_N_DOWNLOAD = 30
MAX_CSV_ROWS = 150


def hard_filter_query(deposit_date_min: str = "2025-01-01"):
    q = (
        (attrs.rcsb_entry_info.polymer_entity_count_protein == 1)
        & (attrs.rcsb_entry_info.polymer_entity_count_nucleic_acid == 0)
        & (attrs.rcsb_entry_info.deposited_polymer_entity_instance_count == 1)
        & (attrs.entity_poly.rcsb_sample_sequence_length >= 80)
        & (attrs.entity_poly.rcsb_sample_sequence_length <= 256)
        & (attrs.rcsb_entry_info.resolution_combined <= 2.5)
        & (attrs.rcsb_accession_info.deposit_date >= deposit_date_min)
    )
    return q


def search_category(category: str):
    base = hard_filter_query()
    if category == "A":
        query = base
    elif category == "B":
        query = base
    elif category == "C":
        query = base & (attrs.rcsb_entry_info.nonpolymer_entity_count >= 1)
    else:
        raise ValueError(category)

    return list(query("entry"))


def fetch_metadata(pdb_ids: list[str]) -> list[dict]:
    out = []
    CHUNK = 50
    for i in range(0, len(pdb_ids), CHUNK):
        chunk = pdb_ids[i : i + CHUNK]
        gql = {
            "query": """
              query ($ids: [String!]!) {
                entries(entry_ids: $ids) {
                  rcsb_id
                  struct { title }
                  exptl { method }
                  rcsb_entry_info {
                    resolution_combined
                    nonpolymer_entity_count
                    deposited_polymer_entity_instance_count
                  }
                  rcsb_accession_info { deposit_date }
                  polymer_entities {
                    entity_poly {
                      rcsb_sample_sequence_length
                      rcsb_non_std_monomer_count
                    }
                    rcsb_entity_source_organism { ncbi_scientific_name }
                  }
                  nonpolymer_entities {
                    pdbx_entity_nonpoly { comp_id name }
                    nonpolymer_comp { chem_comp { formula_weight } }
                  }
                }
              }
            """,
            "variables": {"ids": chunk},
        }
        r = requests.post("https://data.rcsb.org/graphql", json=gql, timeout=60)
        r.raise_for_status()
        data = r.json()["data"]["entries"] or []
        for e in data:
            poly = (e.get("polymer_entities") or [{}])[0]
            seq_len = (poly.get("entity_poly") or {}).get("rcsb_sample_sequence_length")
            non_std = (poly.get("entity_poly") or {}).get("rcsb_non_std_monomer_count", 0)
            organisms = poly.get("rcsb_entity_source_organism") or []
            organism = organisms[0]["ncbi_scientific_name"] if organisms else ""
            nonpoly = e.get("nonpolymer_entities") or []
            heavy_ligands = []
            for np_ent in nonpoly:
                nonpoly_info = np_ent.get("pdbx_entity_nonpoly") or {}
                chem_comp = ((np_ent.get("nonpolymer_comp") or {})
                             .get("chem_comp") or {})
                mw = chem_comp.get("formula_weight")  # Daltons
                comp_id = nonpoly_info.get("comp_id") or ""
                if comp_id in {"HOH", "DOD"}:  # waters
                    continue
                if mw is not None and mw >= 100:
                    heavy_ligands.append(comp_id)
            resolution = (e.get("rcsb_entry_info") or {}).get("resolution_combined")
            if isinstance(resolution, list) and resolution:
                resolution = resolution[0]
            methods = [m.get("method", "") for m in (e.get("exptl") or [])]
            out.append({
                "pdb_id": e["rcsb_id"],
                "title": (e.get("struct") or {}).get("title", ""),
                "length": seq_len,
                "resolution": resolution,
                "deposit_date": (e.get("rcsb_accession_info") or {}).get("deposit_date", ""),
                "organism": organism,
                "method": ";".join(methods),
                "non_std_monomers": non_std or 0,
                "heavy_ligand_count": len(heavy_ligands),
                "heavy_ligand_comp_ids": ";".join(heavy_ligands),
            })
        time.sleep(0.2)
    return out


def fetch_disorder_pdb_ids(
    pdb_ids: list[str], min_stretch: int = 15
) -> dict[str, int]:
    out: dict[str, int] = {}
    CHUNK = 50
    for i in range(0, len(pdb_ids), CHUNK):
        chunk = pdb_ids[i : i + CHUNK]
        instance_ids = [f"{p}.A" for p in chunk]
        gql = {
            "query": """
              query ($ids: [String!]!) {
                polymer_entity_instances(instance_ids: $ids) {
                  rcsb_id
                  rcsb_polymer_instance_feature {
                    type
                    feature_positions { beg_seq_id end_seq_id }
                  }
                }
              }
            """,
            "variables": {"ids": instance_ids},
        }
        r = requests.post("https://data.rcsb.org/graphql", json=gql, timeout=60)
        r.raise_for_status()
        entries = r.json().get("data", {}).get("polymer_entity_instances") or []
        for e in entries:
            pid = e["rcsb_id"].split(".")[0]
            longest = 0
            for feat in e.get("rcsb_polymer_instance_feature", []) or []:
                if feat.get("type") != "UNOBSERVED_RESIDUE_XYZ":
                    continue
                for fp in feat.get("feature_positions", []) or []:
                    beg = fp.get("beg_seq_id")
                    end = fp.get("end_seq_id")
                    if beg is None or end is None:
                        continue
                    longest = max(longest, end - beg + 1)
            if longest >= min_stretch:
                out[pid] = longest
        time.sleep(0.2)
    return out


def download_pdbs(pdb_ids: list[str], out_dir: Path, limit: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for pid in pdb_ids:
        if downloaded >= limit:
            break
        pdb_dest = out_dir / f"{pid}.pdb"
        cif_dest = out_dir / f"{pid}.cif"
        if pdb_dest.exists() or cif_dest.exists():
            downloaded += 1
            continue
        got = False
        for ext, starts_with in [("pdb", "HEADER"), ("cif", "data_")]:
            url = f"https://files.rcsb.org/download/{pid}.{ext}"
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and r.text.startswith(starts_with):
                    (out_dir / f"{pid}.{ext}").write_text(r.text)
                    downloaded += 1
                    got = True
                    break
            except Exception as e:
                print(f"  skip {pid}.{ext}: {e}", file=sys.stderr)
        if not got:
            print(f"  skip {pid}: no .pdb or .cif available", file=sys.stderr)
        time.sleep(0.05)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run_category(category: str, skip_download: bool) -> None:
    print(f"\n=== Category {category} ===")
    hits = search_category(category)
    print(f"  RCSB hits: {len(hits)}")

    disorder_map: dict[str, int] = {}
    if category == "B":
        scan_hits = hits[:min(len(hits), 1500)]
        print(f"  scanning {len(scan_hits)} hits for >=15-res unobserved stretches...")
        disorder_map = fetch_disorder_pdb_ids(scan_hits, min_stretch=15)
        hits = list(disorder_map.keys())
        print(f"  entries with disordered stretch: {len(hits)}")

    hits = hits[:MAX_CSV_ROWS]
    print(f"  fetching metadata for {len(hits)} entries")
    meta = fetch_metadata(hits) if hits else []

    if category == "B" and disorder_map:
        for m in meta:
            m["longest_missing_stretch"] = disorder_map.get(m["pdb_id"], 0)

    ALLOWED_METHODS = {"X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"}
    pre = len(meta)
    meta = [m for m in meta if any(mm in ALLOWED_METHODS for mm in m.get("method", "").split(";"))]
    print(f"  after method filter (X-ray/cryo-EM): {len(meta)} (was {pre})")

    pre = len(meta)
    meta = [m for m in meta if (m.get("non_std_monomers") or 0) == 0]
    print(f"  after non-std-monomer filter: {len(meta)} (was {pre})")

    if category == "C":
        meta = [m for m in meta if (m.get("heavy_ligand_count") or 0) >= 1]
        print(f"  after heavy-ligand filter: {len(meta)}")

    meta.sort(key=lambda m: (m.get("resolution") or 9.0, m.get("length") or 0))

    csv_path = CAND_DIR / f"{category}.csv"
    write_csv(meta, csv_path)
    print(f"  wrote {csv_path} ({len(meta)} rows)")

    if skip_download:
        return

    top_ids = [m["pdb_id"] for m in meta[:TOP_N_DOWNLOAD]]
    print(f"  downloading top {len(top_ids)} PDBs to data/candidates/{category}/")
    download_pdbs(top_ids, CAND_DIR / category, TOP_N_DOWNLOAD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true", help="Skip PDB downloads")
    ap.add_argument("--categories", default="A,B,C")
    args = ap.parse_args()

    for cat in args.categories.split(","):
        run_category(cat.strip(), args.skip_download)

    print("\nDone. Review the CSVs in data/candidates/.")
    if not args.skip_download:
        print("Downloaded structures are in data/candidates/{A,B,C}/.")


if __name__ == "__main__":
    main()
