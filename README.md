# Between people, between days, within a day: wrist activity in NHANES 2011-2014

**Question.** How much of the variation in wrist activity comes from differences between people, between days of the same person, and within a day? This is project M8 of the MSc course *Statistical Methods for Digital Health* (MBZUAI, Fall 2026).

**Answer.** Mostly not from differences between people. These results come from 8,423 adults in NHANES 2011-2014 (55,526 valid days), with the outcome log(1 + MIMS) per minute:

- The shared daily rhythm explains 30% of the variance. Of the rest, 20.1% (95% CI 19.8 to 20.5%) is between people, 37.9% between days and 41.9% within half-hours.
- People differ more in *when* they are active than in *how* active they are. The overall level is 22% of the person variance. The main person shape moves the whole day earlier or later.
- The three pre-registered hypotheses hold:
  - H1: one day is a poor measure of a person's half-hour activity. The mean reliability is 0.29.
  - H2: seven days are enough for the daily mean. The reliability is 0.91, and 2.7 days would reach 0.8.
  - H3: knowing a person's timing pattern lowers the error of predicting their last day by 15%, compared with knowing only their level.
- Two validation checks fail, and a post-hoc analysis shows why. A person's weekend days differ from their weekdays in a person-specific way that the model does not allow for. In people with 7 valid days, the last day is predicted within 2% of the model's expected error when it is a weekday, but with 34% more error when it is a weekend day. A post-hoc extension with separate weekday and weekend person effects puts the correlation of the two at 0.88 for the daily mean and 0.61 in the early morning, fixes most of the weekend error and leaves the typical-week reliability at 0.913. Days close in time are also more alike, which neither model includes, so V1 and V2 still miss their rules.

Author: Sevinch Rakhmon-Zoda (ORCID [0009-0009-5944-4320](https://orcid.org/0009-0009-5944-4320)). Instructor: Marcos Matabuena.

## Documents

| Path | Content |
|---|---|
| `reports/pdf/M8_report.pdf` | The final report (source `reports/report/M8_report.tex`) |
| `reports/slides/M8_slides.pptx` | Defense slides (12) with speaker notes, built by `reports/slides/make_slides.py` |
| `reports/pdf/M8_report_guide.pdf` | Report guide: every decision with its alternatives and evidence, the experiments, how to read each figure, defense questions |
| `docs/plan/M8_plan.pdf` | The analysis plan, written and reviewed before the analysis: hypotheses and decision rules |
| `docs/decisions.md` | Dated decision log |

## Reproduce the results

The setup needs [uv](https://docs.astral.sh/uv/) and an internet connection. It was tested on macOS on Apple silicon.

```bash
git clone https://github.com/sev-rz/nhanes-activity-variance.git
cd nhanes-activity-variance
uv sync                                                    # Python 3.12 and the locked packages
uv run python -I code/m8_mims.py fetch data      # minute matrices (276 MB, SHA-256 checked) + small CDC participant files
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/m8_mims.ipynb
```

The notebook writes every table, figure and quoted number to `results/`. To rebuild the minute matrices from the original CDC files instead of the release, run the two commands below. They download 17.5 GB and the build takes about 40 minutes.

```bash
uv run python -I code/m8_mims.py download data/raw
uv run python -I code/m8_mims.py build data/raw data/processed
```

To rebuild the documents, run these commands. [tectonic](https://tectonic-typesetting.github.io/) builds the LaTeX files. The slide builder needs python-pptx and the deck helper named in the script.

```bash
cd reports/report && tectonic M8_report.tex && cd ../guide && tectonic M8_report_guide.tex
```

## Hardware

These figures were measured on 2026-12-08 on an Apple M5 laptop with 10 cores and 16 GB of RAM:

| | |
|---|---|
| Notebook run time (1,000 bootstrap resamples; 1,000 REML refits on 8 processes) | 12 min |
| Loading the minute matrices | 10 s, 3.1 GB peak |
| Raw CDC files / processed matrices | 17.5 GB / 276 MB |

No GPU or cluster is needed.

## Method

- **Data.** NHANES 2011-2012 and 2013-2014 wrist accelerometry: MIMS per minute, the CDC wear status and quality flags.
  - Participants: adults 20+, device on the non-dominant wrist, at least 4 valid days.
  - Valid day: one of recording days 2-8, with at least 10 h of usable wake wear.
  - Sleep minutes are kept, and non-wear and flagged minutes are dropped.
- **Model.** The course's random-intercept model with person and day effects that change over the day, on 48 half-hour bins:
  `Y_ijkm = mu_w(t) + b_i(k) + u_ij(k) + e_ijkm`.
- **Estimation.** Person and day covariance matrices are estimated with the method of moments of Di et al. (2009), each participant counting once. The diagonals give the shares at each time of day (Part A). Sums and eigenvectors give the split into level and timing and the main shapes, which is multilevel FPCA (Part B).
- **Reliability.** The reliability of a D-day average is `R_D = Cb / (Cb + Cu / D)`. It equals the course's shrinkage weight.
- **Baselines.**
  - B1: the scalar random-intercept model by REML.
  - B2: FPCA of all days pooled.
- **Validation.**
  - V1: the first half against the second half of each person's days.
  - V2: prediction of each person's last day with four predictors.
  - V3: replication in each survey cycle.
- **Uncertainty.** Intervals come from 1,000 bootstrap resamples of participants.
- **Sensitivity analyses.** Waking minutes only, 10- and 60-minute bins, and looser valid-day rules.

## Repository layout

| Path | Content |
|---|---|
| `code/m8_mims.py` | Every function of the project (download, build, cohort, model, bootstrap, baselines, validation, figures, numbers) |
| `notebooks/m8_mims.ipynb` | Runs the functions in order, with outputs |
| `results/` | `tables/*.csv`, `figures/*.pdf\|png`, `results.json` and `numbers.tex` (the numbers quoted in the report and the slides) |
| `data/raw/`, `data/processed/` | Not committed; see their README files for sources and checksums |

## Data and licence

NHANES data are public domain, from the U.S. National Center for Health Statistics. The code is released under the MIT licence. To cite this work, use `CITATION.cff`.
