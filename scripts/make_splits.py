"""Write the subject-level 5-fold split to splits/subject_5fold_seed0.csv and print a leakage report.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/make_splits.py
"""
from pathlib import Path

from eviora.io import load_metadata
from eviora.eval.splits import attach, leakage_report, recording_folds, subject_folds

K, SEED = 5, 0
meta = load_metadata("trimmed")
folds = subject_folds(meta, K, SEED)
out = Path("splits") / f"subject_{K}fold_seed{SEED}.csv"
out.parent.mkdir(exist_ok=True)
folds.to_csv(out, index=False)
print("wrote", out, "|", len(folds), "subjects")
print(folds.groupby(["fold", "cohort"]).size().unstack())

print("\n=== subject-level split (ours) ===")
print(leakage_report(meta, attach(meta, folds)).to_string())
print("\n=== recording-level split (paper-style) ===")
print(leakage_report(meta, recording_folds(meta, K, SEED)).to_string())
