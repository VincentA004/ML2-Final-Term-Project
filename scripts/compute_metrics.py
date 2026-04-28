"""Compute structure metrics for ablation and trajectory runs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, PDBIO, MMCIFParser
from Bio.PDB.DSSP import DSSP
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.vectors import calc_dihedral
from tmtools import tm_align

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTEINS_DIR = PROJECT_ROOT / "data" / "proteins"
RESULTS_DIR = PROJECT_ROOT / "results"
METADATA = json.loads((PROJECT_ROOT / "data" / "metadata.json").read_text())

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}


_COORD_FLOATS = re.compile(r"-?\d+\.\d+")


def _sanitize_pdb_text(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        if (line.startswith(("ATOM", "HETATM"))) and len(line) >= 30:
            floats = _COORD_FLOATS.findall(line[30:])
            if len(floats) >= 3:
                x, y, z = (float(v) for v in floats[:3])

                def _fit(v: float) -> str:
                    return f"{max(-999.999, min(9999.999, v)):8.3f}"

                m3 = list(_COORD_FLOATS.finditer(line[30:]))[:3]
                tail_start = 30 + m3[2].end()
                line = line[:30] + _fit(x) + _fit(y) + _fit(z) + line[tail_start:]
        out_lines.append(line)
    return "\n".join(out_lines)


def load_structure(path: Path):
    if path.suffix.lower() == ".cif":
        parser = MMCIFParser(QUIET=True)
        return parser.get_structure(path.stem, str(path))
    parser = PDBParser(QUIET=True)
    text = _sanitize_pdb_text(path.read_text())
    return parser.get_structure(path.stem, io.StringIO(text))


def get_ca_coords_and_seq(structure) -> tuple[np.ndarray, str]:
    coords: list[list[float]] = []
    seq_chars: list[str] = []
    model = next(structure.get_models())
    for chain in model:
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            if "CA" not in residue:
                continue
            coords.append(residue["CA"].get_coord().tolist())
            one = THREE_TO_ONE.get(residue.get_resname(), "X")
            seq_chars.append(one)
    return np.array(coords), "".join(seq_chars)


def compute_tm(pred_path: Path, ref_path: Path) -> float | None:
    try:
        pred = load_structure(pred_path)
        ref = load_structure(ref_path)
        pc, ps = get_ca_coords_and_seq(pred)
        rc, rs = get_ca_coords_and_seq(ref)
        if len(pc) < 3 or len(rc) < 3:
            return None
        result = tm_align(pc, rc, ps, rs)
        return float(result.tm_norm_chain2)
    except Exception as e:
        print(f"  ! tm-score failed for {pred_path}: {e}", file=sys.stderr)
        return None


def compute_clash(path: Path) -> float | None:
    try:
        structure = load_structure(path)
        atoms = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    if not is_aa(residue, standard=True):
                        continue
                    for atom in residue:
                        element = (atom.element or atom.get_name()[0]).upper()
                        if element == "H":
                            continue
                        atoms.append((
                            atom.get_coord(),
                            element,
                            residue.get_id()[1],
                            chain.id,
                        ))
            break
        n = len(atoms)
        if n == 0:
            return None
        coords = np.array([a[0] for a in atoms])
        elements = [a[1] for a in atoms]
        res_idx = np.array([a[2] for a in atoms])

        diff = coords[None, :, :] - coords[:, None, :]
        dist = np.linalg.norm(diff, axis=-1)

        radii = np.array([VDW.get(e, 1.7) for e in elements])
        thr = radii[None, :] + radii[:, None] - 0.4

        res_diff = np.abs(res_idx[None, :] - res_idx[:, None])
        mask_ignore = (res_diff <= 1) | np.eye(n, dtype=bool)

        clashes = (dist < thr) & ~mask_ignore
        n_clashes = int(clashes.sum() / 2)
        return 1000.0 * n_clashes / n
    except Exception as e:
        print(f"  ! clash failed for {path}: {e}", file=sys.stderr)
        return None


DSSP_AVAILABLE = shutil.which("mkdssp") is not None


def _dssp_three_class(code: str) -> str:
    return {
        "H": "H", "G": "H", "I": "H",
        "E": "E", "B": "E",
    }.get(code, "L")


def _ss_from_dssp(path: Path) -> dict[tuple[str, int], str]:
    structure = load_structure(path)
    model = next(structure.get_models())
    dssp = DSSP(model, str(path), dssp="mkdssp")
    out: dict[tuple[str, int], str] = {}
    for key in dssp.keys():
        chain_id, (het, resnum, icode) = key
        ss = dssp[key][2]
        out[(chain_id, resnum)] = _dssp_three_class(ss)
    return out


def _ss_from_dihedrals(path: Path) -> dict[tuple[str, int], str]:
    structure = load_structure(path)
    model = next(structure.get_models())
    out: dict[tuple[str, int], str] = {}
    for chain in model:
        residues = [r for r in chain if is_aa(r, standard=True)
                    and all(a in r for a in ("N", "CA", "C"))]
        for i, res in enumerate(residues):
            if i == 0 or i == len(residues) - 1:
                out[(chain.id, res.get_id()[1])] = "L"
                continue
            try:
                prev, curr, nxt = residues[i - 1], res, residues[i + 1]
                phi = np.degrees(calc_dihedral(
                    prev["C"].get_vector(), curr["N"].get_vector(),
                    curr["CA"].get_vector(), curr["C"].get_vector()))
                psi = np.degrees(calc_dihedral(
                    curr["N"].get_vector(), curr["CA"].get_vector(),
                    curr["C"].get_vector(), nxt["N"].get_vector()))
            except Exception:
                out[(chain.id, res.get_id()[1])] = "L"
                continue
            if -90 <= phi <= -30 and -80 <= psi <= -5:
                out[(chain.id, res.get_id()[1])] = "H"
            elif -180 <= phi <= -80 and 80 <= psi <= 180:
                out[(chain.id, res.get_id()[1])] = "E"
            else:
                out[(chain.id, res.get_id()[1])] = "L"
    return out


def compute_ss(pred_path: Path, ref_path: Path) -> tuple[float | None, int]:
    ss_fn = _ss_from_dssp if DSSP_AVAILABLE else _ss_from_dihedrals
    try:
        pred_ss = ss_fn(pred_path)
        ref_ss = ss_fn(ref_path)
    except Exception as e:
        print(f"  ! ss failed for {pred_path}: {e}", file=sys.stderr)
        return None, 0
    pred_by_num = {k[1]: v for k, v in pred_ss.items()}
    ref_by_num = {k[1]: v for k, v in ref_ss.items()}
    common = sorted(set(pred_by_num) & set(ref_by_num))
    if not common:
        return None, 0
    n_match = sum(1 for n in common if pred_by_num[n] == ref_by_num[n])
    return n_match / len(common), len(common)


def render_snapshot_pdb(snapshot_npy: Path, template_pdb: Path, out_pdb: Path) -> bool:
    coords = np.load(snapshot_npy)
    if coords.ndim == 3:
        coords = coords[0]
    structure = load_structure(template_pdb)
    atom_list = []
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    atom_list.append(atom)
        break
    if len(coords) < len(atom_list):
        return False
    for atom, xyz in zip(atom_list, coords[:len(atom_list)]):
        atom.set_coord(np.asarray(xyz, dtype=float))
    io = PDBIO()
    io.set_structure(structure)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(out_pdb))
    return True


def _find_pred_pdb(run_dir: Path, pdb_id: str) -> Path | None:
    patt = f"boltz_results_{pdb_id}/predictions/{pdb_id}/*_model_0.pdb"
    matches = list(run_dir.glob(patt))
    if matches:
        return matches[0]
    # Fall back to mmCIF, convert on the fly.
    cif_matches = list(run_dir.glob(f"boltz_results_{pdb_id}/predictions/{pdb_id}/*_model_0.cif"))
    if cif_matches:
        return cif_matches[0]
    return None


def iter_ablation_predictions():
    root = RESULTS_DIR / "ablation"
    if not root.exists():
        return
    for pdb_dir in sorted(root.iterdir()):
        if not pdb_dir.is_dir():
            continue
        pdb_id = pdb_dir.name
        for run_dir in sorted(pdb_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            m = re.match(r"T(\d+)_seed(\d+)$", run_dir.name)
            if not m:
                continue
            T, seed = int(m.group(1)), int(m.group(2))
            pred = _find_pred_pdb(run_dir, pdb_id)
            if pred is None:
                continue
            yield pdb_id, T, seed, pred


def iter_trajectory_predictions(tmp_render_dir: Path):
    root = RESULTS_DIR / "trajectories"
    if not root.exists():
        return
    for pdb_dir in sorted(root.iterdir()):
        if not pdb_dir.is_dir():
            continue
        pdb_id = pdb_dir.name
        for seed_dir in sorted(pdb_dir.iterdir()):
            if not seed_dir.is_dir():
                continue
            m = re.match(r"seed(\d+)$", seed_dir.name)
            if not m:
                continue
            seed = int(m.group(1))
            final_pdb = _find_pred_pdb(seed_dir / "boltz_out", pdb_id)
            traj_dir = seed_dir / "traj"
            if final_pdb is None or not traj_dir.exists():
                continue
            for npy in sorted(traj_dir.glob("step_*.npy")):
                step = int(re.search(r"step_(\d+)\.npy", npy.name).group(1))
                rendered = tmp_render_dir / f"{pdb_id}_seed{seed}_step{step:03d}.pdb"
                if not rendered.exists():
                    if not render_snapshot_pdb(npy, final_pdb, rendered):
                        continue
                yield pdb_id, seed, step, rendered


def reference_pdb(pdb_id: str) -> Path:
    for ext in ("pdb", "cif"):
        p = PROTEINS_DIR / f"{pdb_id}.{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"reference structure missing for {pdb_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "metrics.csv"))
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-trajectory", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"DSSP available: {DSSP_AVAILABLE} "
          f"({'using mkdssp' if DSSP_AVAILABLE else 'falling back to phi/psi'})")

    fieldnames = [
        "pdb_id", "category", "run_type", "T", "seed", "step",
        "tm_score", "clash_score", "ss_accuracy", "ss_coverage",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        if not args.skip_ablation:
            print("\n== ablation ==")
            for pdb_id, T, seed, pred in iter_ablation_predictions():
                cat = METADATA.get(pdb_id, {}).get("category", "?")
                ref = reference_pdb(pdb_id)
                tm = compute_tm(pred, ref)
                clash = compute_clash(pred)
                ss, ss_cov = compute_ss(pred, ref)
                row = {
                    "pdb_id": pdb_id, "category": cat,
                    "run_type": "ablation", "T": T, "seed": seed, "step": -1,
                    "tm_score": tm, "clash_score": clash,
                    "ss_accuracy": ss, "ss_coverage": ss_cov,
                }
                writer.writerow(row)
                f.flush()
                print(f"  {pdb_id}  T={T:<2} seed={seed}  tm={tm} clash={clash} ss={ss}")

        if not args.skip_trajectory:
            print("\n== trajectory ==")
            tmp_render = RESULTS_DIR / "_rendered_snapshots"
            for pdb_id, seed, step, snap_pdb in iter_trajectory_predictions(tmp_render):
                cat = METADATA.get(pdb_id, {}).get("category", "?")
                ref = reference_pdb(pdb_id)
                tm = compute_tm(snap_pdb, ref)
                clash = compute_clash(snap_pdb)
                ss, ss_cov = compute_ss(snap_pdb, ref)
                row = {
                    "pdb_id": pdb_id, "category": cat,
                    "run_type": "trajectory", "T": 48, "seed": seed, "step": step,
                    "tm_score": tm, "clash_score": clash,
                    "ss_accuracy": ss, "ss_coverage": ss_cov,
                }
                writer.writerow(row)
                f.flush()
                print(f"  {pdb_id}  seed={seed} step={step:03d}  tm={tm} clash={clash} ss={ss}")

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
