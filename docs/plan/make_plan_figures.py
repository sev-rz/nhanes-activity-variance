"""Draw the illustration figure of the M8 plan from the derived NHANES minute matrices.

Usage: python -I make_plan_figures.py DERIVED_DIR SUBJECT_INFO_CSV OUT_DIR
Reads only the first 3,000 participant-days of each matrix (an illustration, not a result).
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = 3000
BIN = 30
ACCENT = "#1F4E9A"

derived, subject_info, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
minutes = [f"min_{m:04d}" for m in range(1, 1441)]
mims = pd.read_csv(derived / "nhanes_1440_PAXMTSM.csv.xz", nrows=ROWS)
pred = pd.read_csv(derived / "nhanes_1440_PAXPREDM.csv.xz", nrows=ROWS)
flag = pd.read_csv(derived / "nhanes_1440_PAXQFM.csv.xz", nrows=ROWS)
age = pd.read_csv(subject_info).set_index("SEQN")["age_in_years_at_screening"]

worn = np.isin(pred[minutes].to_numpy(), [1, 2]) & (flag[minutes].to_numpy() == 0)
raw = mims[minutes].to_numpy()
y = np.where(worn & (raw >= 0), np.log1p(raw), np.nan)
wake_valid = ((pred[minutes].to_numpy() == 1) & (flag[minutes].to_numpy() == 0)).sum(1)
valid = mims.PAXDAYM.between(2, 8).to_numpy() & (wake_valid >= 600) & (mims.SEQN.map(age) >= 20).to_numpy()

blocks = y.reshape(len(y), 1440 // BIN, BIN)
count = (~np.isnan(blocks)).sum(2)
bin_mean = np.where(count >= BIN // 2, np.nansum(blocks, 2) / np.maximum(count, 1), np.nan)  # >= 15 of 30 minutes observed

days_per_person = pd.Series(valid).groupby(mims.SEQN.to_numpy()).sum()
person = int(days_per_person[days_per_person >= 7].index[0])
rows = np.flatnonzero((mims.SEQN.to_numpy() == person) & valid)
population = np.nanmean(bin_mean[valid], axis=0)
n_adults = mims.SEQN[valid].nunique()

hours = np.arange(1440) / 60
bin_centres = (np.arange(1440 // BIN) + 0.5) * BIN / 60
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)

day_row = rows[2]
for k in range(0, 48, 2):
    axes[0].axvspan(k * BIN / 60, (k + 1) * BIN / 60, color="0.94", lw=0)
axes[0].plot(hours, y[day_row], color="0.55", lw=0.5, label="minute values")
axes[0].step(np.arange(49) * BIN / 60, np.append(bin_mean[day_row], bin_mean[day_row][-1]), where="post", color=ACCENT, lw=1.4, label="30-min bin means")
axes[0].set_xlabel("clock time (h)")
axes[0].set_ylabel("log(1 + MIMS)")
axes[0].set_xticks(range(0, 25, 6))
axes[0].legend(frameon=False, loc="upper left", fontsize=8)

for r in rows:
    axes[1].plot(bin_centres, bin_mean[r], color=ACCENT, lw=0.6, alpha=0.35)
axes[1].plot(bin_centres, np.nanmean(bin_mean[rows], 0), color=ACCENT, lw=2, label=f"this person, mean of {len(rows)} days")
axes[1].plot(bin_centres, population, color="0.2", lw=1.2, ls="--", label=f"mean of {n_adults} adults")
axes[1].set_xlabel("clock time (h)")
axes[1].set_xticks(range(0, 25, 6))
axes[1].legend(frameon=False, loc="upper left", fontsize=8)

fig.tight_layout()
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "bins_and_levels.pdf")
print("person", person, "valid days", len(rows), "adults in illustration", n_adults)
