"""End-to-end reproducibility run: raw OULAD CSVs -> table -> models -> evaluation.

Executes notebooks 01 -> 05 in order, in place (outputs are saved inside each
notebook), and stops at the first failing cell.

    python scripts/run_all.py              # all five notebooks
    python scripts/run_all.py 05           # only notebooks whose name starts with 05
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "01_data_pipeline.ipynb",
    "02_feature_engineering.ipynb",
    "03_classical_models.ipynb",
    "04_ensemble_models.ipynb",
    "05_evaluation.ipynb",
]


def main(prefixes):
    raw = ROOT / "data" / "raw"
    missing = [f for f in ["studentInfo.csv", "studentRegistration.csv", "studentVle.csv",
                           "studentAssessment.csv", "assessments.csv"] if not (raw / f).exists()]
    if missing:
        sys.exit(f"Missing raw OULAD files in {raw}: {missing}")

    todo = [n for n in NOTEBOOKS if not prefixes or n.startswith(tuple(prefixes))]
    for name in todo:
        path = ROOT / "notebooks" / name
        nb = nbformat.read(path, as_version=4)
        t0 = time.time()
        print(f"running {name} ...", flush=True)
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.write(nb, path)
        print(f"  ok ({time.time() - t0:.0f} s)", flush=True)
    print("All notebooks ran without error.")


if __name__ == "__main__":
    main(sys.argv[1:])
