#!/usr/bin/env python3
"""Copy a completed run's verified scientific charts into GitHub documentation.

Usage:
    python export_github_figures.py
    python export_github_figures.py --source gui_runs/figures_YYYYMMDD_HHMMSS

Only actual generated figures referenced by gallery_manifest.json are copied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
OUTPUT_DIR = DOCS_DIR / "figures"
VALID_NAME = re.compile(r"\d\d_[a-z0-9_]+\.(?:png|svg)\Z")


def find_latest() -> Path:
    candidates = [ROOT / "results" / "figures"]
    candidates.extend((ROOT / "gui_runs").glob("figures_*/"))
    matches = [p for p in candidates if (p / "gallery_manifest.json").is_file()]
    if not matches:
        raise FileNotFoundError("No generated figure gallery found. Run the model with plotting enabled first.")
    return max(matches, key=lambda p: (p / "gallery_manifest.json").stat().st_mtime)


def export(source: Path | None = None, destination: Path = OUTPUT_DIR) -> list[Path]:
    src = Path(source).expanduser().resolve() if source else find_latest()
    root = src / "gallery_manifest.json"
    if not root.is_file():
        raise FileNotFoundError(f"Not a completed figure gallery: {src}")
    manifest = json.loads(root.read_text(encoding="utf-8"))
    if manifest.get("format") not in (
        "Galactic Census scientific visualization gallery v1",
        "Forgan MCR scientific visualization gallery v1",  # galleries made before the rename
    ):
        raise ValueError("Invalid gallery manifest format")
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    sections = []
    for record in manifest.get("generated", []):
        raw_files = record.get("files", [])
        for name in raw_files:
            if not isinstance(name, str) or not VALID_NAME.fullmatch(name):
                raise ValueError(f"Unexpected figure filename: {name!r}")
            target = src / name
            if not target.is_file():
                raise FileNotFoundError(f"Missing gallery figure: {target}")
            # Never follow input filenames outside the source directory.
            if target.resolve().parent != src:
                raise ValueError(f"Unsafe source path: {name}")
            shutil.copyfile(target, dest / name)
            copied.append(dest / name)
        png = next((name for name in raw_files if name.endswith('.png')), None)
        if png:
            sections.append((str(record.get('description', record.get('figure'))), png))
    if not copied:
        raise ValueError("The source gallery has no images available for export")
    shutil.copyfile(root, dest / "gallery_manifest.json")
    lines = [
        "# Simulation figures",
        "",
        "These figures were exported from an actual Galactic Census simulation.",
        "They are conditional model results, not observations of extraterrestrial civilizations.",
        "The 5th–95th percentiles show variation across Monte Carlo realizations at the chosen",
        "parameters; they are **not** scientific or posterior confidence intervals.",
        "",
        f"Source gallery created (UTC): `{manifest.get('created_utc', 'unknown')}`  ",
        f"Physics version(s): `{', '.join(manifest.get('physics_versions', []))}`",
        "",
        "## Run information",
        "",
    ]
    for scenario in manifest.get("scenarios", []):
        n = scenario.get("n_realizations", "?")
        finite = scenario.get("alive_now_finite", "?")
        sampling = scenario.get("run_metadata", {})
        mode = sampling.get("galaxy_mode", "not recorded")
        sample_size = sampling.get("cells_per_mcr", "not recorded")
        lines.append(f"- `{scenario.get('label', 'unknown')}`: {n} realizations; "
                     f"{finite} resolved alive-now estimates; "
                     f"sampling mode `{mode}`, cells/stars per MCR `{sample_size}`")
    lines += ["", "## Figures", ""]
    for title, png in sections:
        lines += [f"### {title}", "", f"![{title}](figures/{png})", ""]
    lines += [
        "## Reproducing the images", "",
        "Run the model with plotting enabled, then run `python export_github_figures.py`.",
        "For an alternate run pass `--source PATH_TO_GALLERY`.",
        "Original source values and scientific diagnostics should be retained separately from the images.", "",
    ]
    (DOCS_DIR / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported {len(copied)} image files to {dest}")
    print(f"Updated {DOCS_DIR / 'FIGURES.md'}")
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Source folder containing gallery_manifest.json (default: newest model run)")
    args = parser.parse_args()
    export(args.source)


if __name__ == "__main__":
    main()
