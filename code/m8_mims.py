"""Participant, day and minute variation in NHANES 2011-2014 wrist activity (MIMS).

Course project M8 of Statistical Methods for Digital Health. The course asks Python
projects to keep every function in one script; this is that script. The notebook
`notebooks/m8_mims.ipynb` calls the functions in order and writes `results/`.

The model, for participant i, valid day j, half-hour bin k and minute m in the bin, is

    Y_ijkm = mu_w(t) + b_i(k) + u_ij(k) + e_ijkm,        Y = log(1 + MIMS),

with person covariance Cb, day covariance Cu and minute variance s2m(k), estimated by the
method of moments of Di et al. (2009). The approved plan is `docs/plan/M8_plan.pdf`.

Command line (the notebook runs the analysis itself):
    python -I code/m8_mims.py fetch data                        # ready minute matrices (276 MB) + small CDC files
    python -I code/m8_mims.py download data/raw                 # or: 10 CDC files, 17.5 GB,
    python -I code/m8_mims.py build data/raw data/processed     # then build them, about 40 min
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import warnings
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------
# Constants and settings
# ---------------------------------------------------------------------------------------

MINUTES_PER_DAY = 1440
SAMPLES_PER_MINUTE = 80 * 60  # the NHANES PAM records at 80 Hz
VARIABLES = ("PAXPREDM", "PAXMTSM", "PAXQFM")
CYCLES = {"G": "2011", "H": "2013"}  # NHANES letter and first survey year
SMALL_FILES = ("DEMO", "BMX", "PAXDAY", "PAXHD")
CDC_SMALL_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{cycle}.xpt"
CDC_LARGE_URL = "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_{cycle}.xpt"
CHUNK_ROWS = 2_000_000
WAKE, SLEEP = 1, 2  # PAXPREDM codes; 3 (non-wear) and 4 (unknown) are dropped
WAKING_MINUTES = (8 * 60, 20 * 60)  # "waking bins" of hypothesis H1: 08:00 to 20:00
PREDICTORS = ("population mean", "raw personal mean", "shrunken mean (iii)", "scalar model (iv)")


@dataclass(frozen=True)
class Settings:
    """Analysis choices. The defaults are the approved plan (decisions D1 to D3)."""

    min_age: int = 20  # D1: adults
    min_wake_minutes: int = 600  # valid day: at least 10 h of valid wake wear
    min_days: int = 4  # valid participant: at least 4 valid days
    bin_width: int = 30  # D2: minutes per bin
    keep_sleep: bool = True  # D3: sleep minutes stay in the curves


# ---------------------------------------------------------------------------------------
# 1. Download and build the minute matrices from the CDC files
# ---------------------------------------------------------------------------------------


def download_cdc(raw_dir: Path, minute_files: bool = True) -> None:
    """Download the NHANES 2011-2014 files used here into raw_dir, skipping files present.

    minute_files=False skips the two PAXMIN files (17.5 GB), which only the build step needs.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    urls = [CDC_LARGE_URL.format(cycle=cycle) for cycle in CYCLES] if minute_files else []
    urls += [CDC_SMALL_URL.format(year=year, name=name, cycle=cycle) for cycle, year in CYCLES.items() for name in SMALL_FILES]
    for url in urls:
        path = raw_dir / url.rsplit("/", 1)[1]
        if path.exists():
            continue
        print(f"downloading {url}", flush=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)


RELEASE_URL = "https://github.com/sev-rz/nhanes-activity-variance/releases/download/v1.0.0/{name}"
PROCESSED_SHA256 = {
    "nhanes_1440_PAXMTSM.csv.xz": "a9bb8dc44cc43493ae812d2e87f73966861a54f60450118cbaca52113aa465b9",
    "nhanes_1440_PAXPREDM.csv.xz": "993f9664f7f36e3ff0ee0f240d47555f21f8cb8d5dff71694004a76c5224504d",
    "nhanes_1440_PAXQFM.csv.xz": "77d9fd1a11a9eba676110d5bc4e0b506880c14736271291ab0fb177e2683890c",
}


def fetch_processed(processed_dir: Path) -> None:
    """Download the three minute matrices from the GitHub release and check their SHA-256."""
    import hashlib

    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in PROCESSED_SHA256.items():
        path = processed_dir / name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(RELEASE_URL.format(name=name), partial)
            partial.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{path}: SHA-256 {digest} differs from the release ({expected}); delete it and fetch again")


def fetch_data(data_dir: Path) -> None:
    """Get what the notebook needs without the CDC minute files: the processed minute matrices
    from the GitHub release into data_dir/processed and the small CDC files into data_dir/raw."""
    download_cdc(data_dir / "raw", minute_files=False)
    fetch_processed(data_dir / "processed")


def day_index(paxday_path: Path) -> pd.DataFrame:
    """Read PAXDAY and return one row per participant-day with its clock start minute.

    Columns: SEQN, PAXDAYM, PAXDAYWM, PAXSSNDP (first 80 Hz sample of the day) and
    start_minute (clock minute of the day's first sample, seconds dropped).
    """
    days = pd.read_sas(paxday_path, format="xport", encoding="latin-1")
    days = days[["SEQN", "PAXDAYD", "PAXDAYWD", "PAXSSNDP", "PAXMSTD"]]
    days = days.rename(columns={"PAXDAYD": "PAXDAYM", "PAXDAYWD": "PAXDAYWM"})
    days = days.sort_values(["SEQN", "PAXDAYM"]).reset_index(drop=True)
    clock = days["PAXMSTD"].str.split(":", expand=True).astype(int)
    days["start_minute"] = clock[0] * 60 + clock[1]
    for column in ("SEQN", "PAXDAYM", "PAXDAYWM", "PAXSSNDP"):
        days[column] = days[column].astype(np.int64)
    return days.drop(columns="PAXMSTD")


def build_cycle(paxmin_path: Path, paxday_path: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Place every PAXMIN minute of one cycle into (participant-day, clock minute) cells.

    Returns the day index and one float32 matrix per variable, each of shape (n_days, 1440).
    Raises if a minute has no day in PAXDAY, falls off the 24-h grid, or two minutes share
    a cell, because any of these means the clock alignment is wrong.
    """
    days = day_index(paxday_path)
    day_keys = pd.MultiIndex.from_frame(days[["SEQN", "PAXDAYM"]])
    day_first_sample = days["PAXSSNDP"].to_numpy()
    day_start_minute = days["start_minute"].to_numpy()
    matrices = {name: np.full((len(days), MINUTES_PER_DAY), np.nan, dtype=np.float32) for name in VARIABLES}
    minutes_read = 0

    with pd.read_sas(paxmin_path, format="xport", chunksize=CHUNK_ROWS, encoding="latin-1") as reader:
        for chunk in reader:
            seqn = chunk["SEQN"].to_numpy().astype(np.int64)
            day = pd.to_numeric(chunk["PAXDAYM"]).to_numpy().astype(np.int64)  # stored as text in PAXMIN
            row = day_keys.get_indexer(pd.MultiIndex.from_arrays([seqn, day]))
            if (row < 0).any():
                raise ValueError(f"{paxmin_path.name}: {int((row < 0).sum())} minutes have no PAXDAY record")

            sample_offset = chunk["PAXSSNMP"].to_numpy().astype(np.int64) - day_first_sample[row]
            if (sample_offset % SAMPLES_PER_MINUTE != 0).any():
                raise ValueError(f"{paxmin_path.name}: minute starts are not whole minutes after the day start")
            column = day_start_minute[row] + sample_offset // SAMPLES_PER_MINUTE
            if column.min() < 0 or column.max() >= MINUTES_PER_DAY:
                raise ValueError(f"{paxmin_path.name}: clock minute outside 0..1439 ({column.min()}..{column.max()})")

            for name in VARIABLES:
                matrices[name][row, column] = pd.to_numeric(chunk[name]).to_numpy()  # PAXPREDM is text
            minutes_read += len(chunk)
            print(f"{paxmin_path.name}: {minutes_read:,} minutes placed", flush=True)

    cells_filled = int(np.count_nonzero(~np.isnan(matrices["PAXPREDM"])))
    if cells_filled != minutes_read:
        raise ValueError(f"{paxmin_path.name}: {minutes_read - cells_filled} minutes landed on an occupied cell")
    return days, matrices


def write_matrix(days: pd.DataFrame, values: np.ndarray, name: str, out_dir: Path) -> Path:
    """Write one variable as SEQN, PAXDAYM, PAXDAYWM, min_0001..min_1440, a CSV compressed with xz."""
    frame = pd.DataFrame(values, columns=[f"min_{minute:04d}" for minute in range(1, MINUTES_PER_DAY + 1)])
    frame.insert(0, "PAXDAYWM", days["PAXDAYWM"].to_numpy())
    frame.insert(0, "PAXDAYM", days["PAXDAYM"].to_numpy())
    frame.insert(0, "SEQN", days["SEQN"].to_numpy())
    path = out_dir / f"nhanes_1440_{name}.csv.xz"
    frame.to_csv(path, index=False, float_format="%.6g", compression="xz")
    return path


def build_minute_matrices(raw_dir: Path, out_dir: Path) -> None:
    """Convert both cycles and write one minute matrix per variable to out_dir.

    min_0001 is clock minute 00:00-00:01; cells outside the recording are empty. Values are
    as released: PAXPREDM 1 wake, 2 sleep, 3 non-wear, 4 unknown; PAXMTSM is MIMS (-0.01
    when it could not be computed); PAXQFM counts quality flags (0 is a clean minute).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cycle_days, cycle_matrices = [], []
    for cycle in CYCLES:
        days, matrices = build_cycle(raw_dir / f"PAXMIN_{cycle}.xpt", raw_dir / f"PAXDAY_{cycle}.xpt")
        cycle_days.append(days)
        cycle_matrices.append(matrices)

    days = pd.concat(cycle_days, ignore_index=True)
    for name in VARIABLES:
        values = np.concatenate([matrices[name] for matrices in cycle_matrices])
        path = write_matrix(days, values, name, out_dir)
        print(f"wrote {path} ({len(days):,} participant-days)", flush=True)


# ---------------------------------------------------------------------------------------
# 2. Load the data and select the cohort
# ---------------------------------------------------------------------------------------


@dataclass
class MinuteData:
    """All recorded participant-days, one row per day, sorted by SEQN and day.

    keys: SEQN, PAXDAYM (recording day 1-9), PAXDAYWM (1 Sunday ... 7 Saturday)
    mims: (n_days, 1440) float32 MIMS by clock minute, NaN outside the recording
    wear: (n_days, 1440) int8 PAXPREDM code, 0 outside the recording
    clean: (n_days, 1440) bool, no quality flag and a computed MIMS value
    """

    keys: pd.DataFrame
    mims: np.ndarray
    wear: np.ndarray
    clean: np.ndarray


def read_minute_matrix(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read one minute matrix; returns the keys and the (n_days, 1440) float32 values."""
    frame = pd.read_csv(path, dtype={f"min_{minute:04d}": np.float32 for minute in range(1, MINUTES_PER_DAY + 1)})
    return frame[["SEQN", "PAXDAYM", "PAXDAYWM"]].astype(np.int64), frame.iloc[:, 3:].to_numpy(np.float32)


def load_minute_data(processed_dir: Path) -> MinuteData:
    """Load MIMS, wear status and quality flags and check that their rows agree."""
    keys, mims = read_minute_matrix(processed_dir / "nhanes_1440_PAXMTSM.csv.xz")
    wear_keys, wear = read_minute_matrix(processed_dir / "nhanes_1440_PAXPREDM.csv.xz")
    flag_keys, flags = read_minute_matrix(processed_dir / "nhanes_1440_PAXQFM.csv.xz")
    if not (keys.equals(wear_keys) and keys.equals(flag_keys)):
        raise ValueError("the three minute matrices do not have the same participant-days in the same order")
    clean = (flags == 0) & (mims >= 0)  # MIMS is -0.01 where it could not be computed; NaN compares False
    return MinuteData(keys, mims, np.nan_to_num(wear).astype(np.int8), clean)


def load_participants(raw_dir: Path) -> pd.DataFrame:
    """Return one row per participant (index SEQN): cycle, age, female, BMI, non-dominant wrist."""
    frames = []
    for cycle in CYCLES:
        demo = pd.read_sas(raw_dir / f"DEMO_{cycle}.xpt", format="xport", encoding="latin-1")
        body = pd.read_sas(raw_dir / f"BMX_{cycle}.xpt", format="xport", encoding="latin-1")
        device = pd.read_sas(raw_dir / f"PAXHD_{cycle}.xpt", format="xport", encoding="latin-1")
        frame = demo[["SEQN", "RIDAGEYR", "RIAGENDR"]].merge(body[["SEQN", "BMXBMI"]], on="SEQN", how="left")
        frame = frame.merge(device[["SEQN", "PAXHAND"]], on="SEQN", how="left")
        frame["cycle"] = f"{CYCLES[cycle]}-{int(CYCLES[cycle]) % 100 + 1:02d}"
        frames.append(frame)
    people = pd.concat(frames, ignore_index=True)
    people = pd.DataFrame(
        {
            "SEQN": people["SEQN"].astype(np.int64),
            "cycle": people["cycle"],
            "age": people["RIDAGEYR"].round(),  # read_sas turns stored zeros into 5e-79
            "female": people["RIAGENDR"].round() == 2,
            "bmi": people["BMXBMI"],
            # PAXHAND is text: "1" non-dominant wrist, "2" dominant, "9" unknown, "" no device data
            "nondominant": pd.to_numeric(people["PAXHAND"].replace("", np.nan)) == 1,
        }
    )
    return people.set_index("SEQN")


@dataclass
class Cohort:
    """The analysed participant-days, sorted by SEQN and recording day.

    keys: SEQN, PAXDAYM, PAXDAYWM, weekend, cycle (one row per valid day)
    y: (n_days, 1440) float32 log(1 + MIMS), NaN where the minute is not usable
    starts: (n_people + 1,) row where each participant starts; the last entry is n_days
    """

    keys: pd.DataFrame
    y: np.ndarray
    starts: np.ndarray

    @property
    def weekend(self) -> np.ndarray:
        return self.keys["weekend"].to_numpy()

    @property
    def n_people(self) -> int:
        return len(self.starts) - 1


def participant_starts(seqn: np.ndarray) -> np.ndarray:
    """Start row of each participant in rows sorted by SEQN, with the row count appended."""
    first = np.flatnonzero(np.r_[True, seqn[1:] != seqn[:-1]])
    return np.r_[first, len(seqn)]


def select_cohort(data: MinuteData, people: pd.DataFrame, settings: Settings) -> tuple[Cohort, dict[str, int]]:
    """Apply the inclusion rules and return the cohort and the sample-flow counts.

    A valid day is a full recording day (days 2-8) with at least settings.min_wake_minutes
    of clean wake wear; a valid participant is an adult with the device on the non-dominant
    wrist and at least settings.min_days valid days. A minute is usable when it is clean
    and classed as wake wear, or as sleep wear when settings.keep_sleep is true.
    """
    seqn = data.keys["SEQN"].to_numpy()
    info = people.reindex(seqn)
    wake_minutes = ((data.wear == WAKE) & data.clean).sum(axis=1)
    flow = {"pam": len(np.unique(seqn))}
    adult = (info["age"] >= settings.min_age).to_numpy()
    flow["adult"] = len(np.unique(seqn[adult]))
    on_wrist = adult & info["nondominant"].fillna(False).to_numpy(bool)
    flow["nondominant"] = len(np.unique(seqn[on_wrist]))
    full_day = data.keys["PAXDAYM"].between(2, 8).to_numpy()
    valid_day = on_wrist & full_day & (wake_minutes >= settings.min_wake_minutes)
    flow["any_valid_day"] = len(np.unique(seqn[valid_day]))
    valid_days_per_person = pd.Series(valid_day).groupby(seqn).transform("sum").to_numpy()
    keep = valid_day & (valid_days_per_person >= settings.min_days)
    flow["analysed"] = len(np.unique(seqn[keep]))
    flow["days"] = int(keep.sum())

    usable = data.clean[keep] & ((data.wear[keep] == WAKE) | (settings.keep_sleep & (data.wear[keep] == SLEEP)))
    y = np.log1p(np.maximum(data.mims[keep], 0))
    y[~usable] = np.nan
    keys = data.keys.loc[keep].reset_index(drop=True)
    keys["weekend"] = keys["PAXDAYWM"].isin([1, 7])  # 1 Sunday, 7 Saturday
    keys["cycle"] = info.loc[keep, "cycle"].to_numpy()
    return Cohort(keys, y, participant_starts(keys["SEQN"].to_numpy())), flow


def characteristics(cohort: Cohort, people: pd.DataFrame) -> pd.DataFrame:
    """Participant characteristics of the cohort, overall and by survey cycle."""
    per_person = cohort.keys.groupby("SEQN").agg(days=("PAXDAYM", "size"), weekend_days=("weekend", "sum"))
    table = people.loc[per_person.index].join(per_person)
    rows = {}
    for name, group in [("All", table), *table.groupby("cycle")]:
        rows[name] = {
            "participants": len(group),
            "age, mean (SD)": f"{group['age'].mean():.1f} ({group['age'].std():.1f})",
            "female, %": f"{100 * group['female'].mean():.1f}",
            "BMI, mean (SD)": f"{group['bmi'].mean():.1f} ({group['bmi'].std():.1f})",
            "BMI missing": int(group["bmi"].isna().sum()),
            "valid days, mean": f"{group['days'].mean():.2f}",
            "7 valid days, %": f"{100 * (group['days'] == 7).mean():.1f}",
            "weekend days, mean": f"{group['weekend_days'].mean():.2f}",
        }
    return pd.DataFrame(rows)


def missing_by_hour(cohort: Cohort) -> pd.Series:
    """Share of minutes of valid days that are not usable, by clock hour."""
    missing = np.isnan(cohort.y).reshape(len(cohort.y), 24, 60).mean(axis=(0, 2))
    return pd.Series(missing, index=pd.RangeIndex(24, name="hour"), name="missing share")


# ---------------------------------------------------------------------------------------
# 3. Shared rhythm, residuals and bins
# ---------------------------------------------------------------------------------------


def rhythm(y: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    """Population mean of Y at each clock minute, (2, 1440): row 0 weekdays, row 1 weekends."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a minute nobody wore stays NaN
        return np.stack([np.nanmean(y[weekend == flag], axis=0) for flag in (False, True)])


@dataclass
class Bins:
    """Residual bin summaries of every participant-day; K = 1440 / width bins.

    mean: (n_days, K) mean residual of the bin, NaN when fewer than half its minutes are usable
    ss: (n_days, K) sum of squared minute deviations from that mean (0 where mean is NaN)
    n: (n_days, K) usable minutes in the bin (0 where mean is NaN)
    """

    width: int
    mean: np.ndarray
    ss: np.ndarray
    n: np.ndarray

    @property
    def omega(self) -> np.ndarray:
        """Share of the usable minutes that falls in each bin, the weights of the variance identity."""
        counts = self.n.sum(axis=0)
        return counts / counts.sum()

    def waking(self) -> np.ndarray:
        """Indices of the bins between 08:00 and 20:00."""
        return np.arange(WAKING_MINUTES[0] // self.width, WAKING_MINUTES[1] // self.width)


@dataclass
class Identity:
    """Minute-weighted variance pieces over the usable minutes of valid bins."""

    total: float
    rhythm: float
    time: float
    residual: float


def bin_residuals(cohort: Cohort, mu: np.ndarray, width: int, chunk: int = 5000) -> tuple[Bins, Identity]:
    """Subtract the rhythm, summarize each bin, and collect the pieces of the variance identity."""
    n_days, n_bins = len(cohort.y), MINUTES_PER_DAY // width
    mean = np.full((n_days, n_bins), np.nan)
    ss = np.zeros((n_days, n_bins))
    count = np.zeros((n_days, n_bins))
    sums = np.zeros(5)  # minutes, sum Y, sum Y^2, sum mu, sum mu^2
    minute_count, minute_mu = np.zeros(MINUTES_PER_DAY), np.zeros(MINUTES_PER_DAY)
    sum_resid2 = 0.0
    for start in range(0, n_days, chunk):
        rows = slice(start, min(start + chunk, n_days))
        y = cohort.y[rows].astype(np.float64)
        mu_day = mu[cohort.weekend[rows].astype(int)]
        resid = (y - mu_day).reshape(-1, n_bins, width)
        usable = ~np.isnan(resid)
        n = usable.sum(axis=2)
        total = np.where(usable, resid, 0).sum(axis=2)
        enough = n >= width // 2
        bin_mean = np.where(enough, total / np.maximum(n, 1), np.nan)
        deviation = np.where(usable, resid - np.nan_to_num(bin_mean)[..., None], 0)
        mean[rows] = bin_mean
        ss[rows] = np.where(enough, (deviation**2).sum(axis=2), 0)
        count[rows] = np.where(enough, n, 0)

        in_bin = (usable & enough[..., None]).reshape(-1, MINUTES_PER_DAY)
        y_in, mu_in = np.where(in_bin, y, 0), np.where(in_bin, mu_day, 0)
        sums += [in_bin.sum(), y_in.sum(), (y_in**2).sum(), mu_in.sum(), (mu_in**2).sum()]
        minute_count += in_bin.sum(axis=0)
        minute_mu += mu_in.sum(axis=0)
        sum_resid2 += (np.where(in_bin, y - mu_day, 0) ** 2).sum()

    minutes, sum_y, sum_y2, sum_mu, sum_mu2 = sums
    grand = sum_y / minutes
    pooled_mu = minute_mu / np.maximum(minute_count, 1)
    identity = Identity(
        total=sum_y2 / minutes - grand**2,
        rhythm=(sum_mu2 - 2 * grand * sum_mu) / minutes + grand**2,
        time=float((minute_count * (pooled_mu - grand) ** 2).sum() / minutes),
        residual=sum_resid2 / minutes,
    )
    return Bins(width, mean, ss, count), identity


def day_means(bins: Bins) -> np.ndarray:
    """Each day's mean of its available residual bin means, (n_days,)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(bins.mean, axis=1)


# ---------------------------------------------------------------------------------------
# 4. Moment estimators of the person and day covariances
# ---------------------------------------------------------------------------------------


@dataclass
class Moments:
    """Each participant's share of the moment estimators, so that each counts once.

    same, diff: (n_people, K, K) the participant's mean of same-day and of different-day
        products r_ij(k) r_ij'(l), 0 where no such pair exists
    same_ok, diff_ok: (n_people, K, K) 1 where the pair exists, else 0
    ss, n: (n_people, K) minute sums of squares and minute counts
    """

    same: np.ndarray
    same_ok: np.ndarray
    diff: np.ndarray
    diff_ok: np.ndarray
    ss: np.ndarray
    n: np.ndarray

    @property
    def n_people(self) -> int:
        return len(self.same)


def participant_moments(bins: Bins, starts: np.ndarray) -> Moments:
    """Same-day and different-day product means of every participant (Di et al. 2009)."""
    n_people, n_bins = len(starts) - 1, bins.mean.shape[1]
    dtype = np.float64 if n_bins <= 48 else np.float32  # 10-minute bins would need 5 GB in float64
    x = np.nan_to_num(bins.mean)
    m = (~np.isnan(bins.mean)).astype(np.float64)
    arrays = [np.zeros((n_people, n_bins, n_bins), dtype) for _ in range(4)]
    same, same_ok, diff, diff_ok = arrays
    for i in range(n_people):
        xi, mi = x[starts[i] : starts[i + 1]], m[starts[i] : starts[i + 1]]
        same_sum, same_count = xi.T @ xi, mi.T @ mi
        total, count = xi.sum(axis=0), mi.sum(axis=0)
        diff_sum, diff_count = np.outer(total, total) - same_sum, np.outer(count, count) - same_count
        same[i] = np.divide(same_sum, same_count, out=np.zeros_like(same_sum), where=same_count > 0)
        diff[i] = np.divide(diff_sum, diff_count, out=np.zeros_like(diff_sum), where=diff_count > 0.5)
        same_ok[i], diff_ok[i] = same_count > 0, diff_count > 0.5
    ss = np.add.reduceat(bins.ss, starts[:-1], axis=0)
    n = np.add.reduceat(bins.n, starts[:-1], axis=0)
    return Moments(same, same_ok, diff, diff_ok, ss, n)


def covariances(moments: Moments, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Person covariance Cb, day covariance Cu and minute variance s2m for many weightings.

    weights: (B, n_people) participant weights (1 = included once; bootstrap counts).
    Returns Cb, Cu of shape (B, K, K) and s2m of shape (B, K); NaN where no data.
    """
    n_bins = moments.same.shape[1]

    def weighted_mean(values: np.ndarray, available: np.ndarray) -> np.ndarray:
        numerator = weights @ values.reshape(len(values), -1)
        denominator = weights @ available.reshape(len(available), -1)
        out = np.full(numerator.shape, np.nan)
        np.divide(numerator, denominator, out=out, where=denominator > 0)
        return out.reshape(-1, n_bins, n_bins)

    weights = np.atleast_2d(weights).astype(moments.same.dtype)
    total = weighted_mean(moments.same, moments.same_ok)
    person = weighted_mean(moments.diff, moments.diff_ok)
    person = (person + person.transpose(0, 2, 1)) / 2
    day = total - person
    s2m = (weights @ moments.ss) / (weights @ moments.n)
    return person.astype(np.float64), day.astype(np.float64), s2m.astype(np.float64)


def eigen(matrix: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leading eigenvalues (negative ones set to 0), eigenvectors (K, q) and variance shares."""
    values, vectors = np.linalg.eigh(matrix)
    values, vectors = np.clip(values[::-1], 0, None), vectors[:, ::-1]
    vectors = vectors * np.where(vectors.sum(axis=0) < 0, -1, 1)  # a fixed sign: positive sum
    return values[:n_components], vectors[:, :n_components], values[:n_components] / values.sum()


def summarize(person: np.ndarray, day: np.ndarray, s2m: np.ndarray, omega: np.ndarray, waking: np.ndarray) -> dict:
    """Every quantity of Parts A and B and of the reliability section from Cb, Cu and s2m.

    Bins without data (NaN) are left out of the level, timing and eigen calculations.
    """
    person_var, day_var = np.diag(person), np.diag(day)
    total = person_var + day_var + s2m
    keep = np.isfinite(person_var) & np.isfinite(day_var) & np.isfinite(s2m)
    sub_person, sub_day = person[np.ix_(keep, keep)], day[np.ix_(keep, keep)]
    n_keep = keep.sum()
    p_level, d_level = sub_person.mean(), sub_day.mean()
    p_timing, d_timing = np.trace(sub_person) / n_keep - p_level, np.trace(sub_day) / n_keep - d_level
    w = omega[keep] / omega[keep].sum()
    out = {
        "person_var_bin": person_var,
        "day_var_bin": day_var,
        "minute_var_bin": s2m,
        "person_share_bin": person_var / total,
        "day_share_bin": day_var / total,
        "minute_share_bin": s2m / total,
        "person_share": float(w @ person_var[keep] / (w @ total[keep])),
        "day_share": float(w @ day_var[keep] / (w @ total[keep])),
        "minute_share": float(w @ s2m[keep] / (w @ total[keep])),
        "model_variance": float(w @ total[keep]),
        "person_share_mean": float(np.nanmean(person_var / total)),
        "day_share_mean": float(np.nanmean(day_var / total)),
        "minute_share_mean": float(np.nanmean(s2m / total)),
        "P_level": p_level,
        "P_timing": p_timing,
        "D_level": d_level,
        "D_timing": d_timing,
        "R1_bin": person_var / (person_var + day_var),
        "R7_bin": person_var / (person_var + day_var / 7),
        "Dstar_bin": 4 * day_var / person_var,
        "H1_mean_R1_waking": float(np.nanmean((person_var / (person_var + day_var))[waking])),
        "R1_level": p_level / (p_level + d_level),
        "R7_level": p_level / (p_level + d_level / 7),
        "R7_timing": p_timing / (p_timing + d_timing / 7),
        "Dstar_level": 4 * d_level / p_level,
        "Dstar_timing": 4 * d_timing / p_timing,
        "level_share_person": p_level / (p_level + p_timing),
        "level_share_day": d_level / (d_level + d_timing),
    }
    waking_keep = np.intersect1d(np.flatnonzero(keep), waking)
    wake_person, wake_day = person[np.ix_(waking_keep, waking_keep)].mean(), day[np.ix_(waking_keep, waking_keep)].mean()
    out["R7_level_waking"] = wake_person / (wake_person + wake_day / 7)
    for name, matrix in (("person", sub_person), ("day", sub_day)):
        values, vectors, shares = eigen(matrix)
        full = np.full((len(keep), vectors.shape[1]), np.nan)
        full[keep] = vectors
        out[f"{name}_eigval"], out[f"{name}_eigvec"], out[f"{name}_eigshare"] = values, full, shares
    return out


@dataclass
class Fit:
    """One run of the model on one cohort: rhythm, bins, moments, estimates and identity."""

    settings: Settings
    mu: np.ndarray
    bins: Bins
    identity: Identity
    moments: Moments
    person: np.ndarray
    day: np.ndarray
    s2m: np.ndarray
    summary: dict = field(repr=False)


def fit_model(cohort: Cohort, settings: Settings) -> Fit:
    """Fit the three-level model to a cohort: rhythm, residual bins, moments, summaries."""
    mu = rhythm(cohort.y, cohort.weekend)
    bins, identity = bin_residuals(cohort, mu, settings.bin_width)
    moments = participant_moments(bins, cohort.starts)
    person, day, s2m = covariances(moments, np.ones(cohort.n_people))
    summary = summarize(person[0], day[0], s2m[0], bins.omega, bins.waking())
    return Fit(settings, mu, bins, identity, moments, person[0], day[0], s2m[0], summary)


def variance_partition(fit: Fit) -> pd.DataFrame:
    """Total variance of Y split into rhythm, person, day and minute parts (variance identity)."""
    s, ident = fit.summary, fit.identity
    model = s["model_variance"]
    parts = {
        "shared rhythm, time of day": ident.time,
        "shared rhythm, weekday or weekend": ident.rhythm - ident.time,
        "person": s["person_share"] * model,
        "day": s["day_share"] * model,
        "minute": s["minute_share"] * model,
    }
    table = pd.DataFrame({"variance": parts})
    table["share of total"] = table["variance"] / ident.total
    table["share without rhythm"] = np.r_[np.nan, np.nan, table["variance"].iloc[2:] / model]
    table.loc["total (observed)"] = [ident.total, 1.0, np.nan]
    table.loc["gap: observed minus parts"] = [ident.total - table["variance"].iloc[:5].sum(), np.nan, np.nan]
    return table


# ---------------------------------------------------------------------------------------
# 5. Bootstrap over participants
# ---------------------------------------------------------------------------------------


def bootstrap_weights(n_people: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_people) counts of how often each participant is drawn in each resample.

    A participant drawn twice enters twice, as two separate people.
    """
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_people, np.full(n_people, 1 / n_people), size=n_boot).astype(np.float64)


def bootstrap_summaries(fit: Fit, weights: np.ndarray, chunk: int = 50) -> dict[str, np.ndarray]:
    """Summaries of every resample, stacked along a first axis of length n_boot.

    Eigenvectors are sign-aligned to the full-sample ones.
    """
    reference = fit.summary
    collected: dict[str, list] = {}
    for start in range(0, len(weights), chunk):
        block = weights[start : start + chunk]
        person, day, s2m = covariances(fit.moments, block)
        minutes = block @ fit.moments.n  # usable minutes per bin in each resample
        for b in range(len(person)):
            summary = summarize(person[b], day[b], s2m[b], minutes[b] / minutes[b].sum(), fit.bins.waking())
            for name in ("person", "day"):
                vectors, ref = summary[f"{name}_eigvec"], reference[f"{name}_eigvec"]
                sign = np.where(np.nansum(vectors * ref, axis=0) < 0, -1, 1)
                summary[f"{name}_eigvec"] = vectors * sign
            for key, value in summary.items():
                collected.setdefault(key, []).append(value)
    return {key: np.asarray(values) for key, values in collected.items()}


def interval(samples: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Percentile interval along the first axis: array of (lower, upper)."""
    tail = 100 * (1 - level) / 2
    return np.nanpercentile(samples, [tail, 100 - tail], axis=0)


# ---------------------------------------------------------------------------------------
# 6. Baselines
# ---------------------------------------------------------------------------------------


def fit_scalar_model(day_mean: np.ndarray, group: np.ndarray, weekend: np.ndarray) -> tuple[float, float]:
    """B1: the course's random-intercept model by REML; returns (sigma_b^2, sigma_u^2)."""
    import statsmodels.formula.api as smf

    frame = pd.DataFrame({"y": day_mean, "group": group, "weekend": weekend.astype(float)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("y ~ weekend", frame, groups=frame["group"]).fit(reml=True)
    return float(fit.cov_re.iloc[0, 0]), float(fit.scale)


_SCALAR_DATA: dict[str, np.ndarray] = {}


def _scalar_init(day_mean: np.ndarray, weekend: np.ndarray, starts: np.ndarray) -> None:
    _SCALAR_DATA.update(day_mean=day_mean, weekend=weekend, starts=starts)


def _scalar_resample(counts: np.ndarray) -> tuple[float, float]:
    """Refit B1 on one resample; a participant drawn twice gets two group IDs."""
    starts = _SCALAR_DATA["starts"]
    drawn = np.repeat(np.arange(len(counts)), counts.astype(int))
    lengths = np.diff(starts)[drawn]
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    rows = np.repeat(starts[drawn], lengths) + offsets
    group = np.repeat(np.arange(len(drawn)), lengths)
    return fit_scalar_model(_SCALAR_DATA["day_mean"][rows], group, _SCALAR_DATA["weekend"][rows])


def bootstrap_scalar_model(day_mean: np.ndarray, weekend: np.ndarray, starts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """B1 refitted on every resample in parallel; returns (n_boot, 2) of sigma_b^2, sigma_u^2."""
    processes = max(1, (os.cpu_count() or 2) - 2)
    with Pool(processes, initializer=_scalar_init, initargs=(day_mean, weekend, starts)) as pool:
        return np.asarray(pool.map(_scalar_resample, list(weights), chunksize=4))


def pooled_fpca(bins: Bins) -> dict:
    """B2: ordinary FPCA of all day curves pooled, ignoring whose day it is."""
    x = np.nan_to_num(bins.mean)
    m = (~np.isnan(bins.mean)).astype(np.float64)
    covariance = (x.T @ x) / (m.T @ m)
    values, vectors, shares = eigen(covariance)
    return {"covariance": covariance, "eigval": values, "eigvec": vectors, "eigshare": shares}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute cosine between two vectors, ignoring NaN entries."""
    keep = np.isfinite(a) & np.isfinite(b)
    return float(abs(a[keep] @ b[keep]) / np.linalg.norm(a[keep]) / np.linalg.norm(b[keep]))


# ---------------------------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------------------------


@dataclass
class SplitHalf:
    """V1: each person's mean of the residual daily means over the first and the second half
    of their valid days, in date order, and the half sizes."""

    first: np.ndarray
    second: np.ndarray
    days_first: np.ndarray
    days_second: np.ndarray


def split_half(daily: np.ndarray, starts: np.ndarray) -> SplitHalf:
    """Split each participant's valid days into a first half (D // 2 days) and the rest."""
    n_people = len(starts) - 1
    first, second = np.empty(n_people), np.empty(n_people)
    days_first, days_second = np.empty(n_people), np.empty(n_people)
    for i in range(n_people):
        values = daily[starts[i] : starts[i + 1]]
        half = len(values) // 2
        first[i], second[i] = values[:half].mean(), values[half:].mean()
        days_first[i], days_second[i] = half, len(values) - half
    return SplitHalf(first, second, days_first, days_second)


def weighted_correlation(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    """Pearson correlation of a and b with participant weights."""
    w = weights / weights.sum()
    a_c, b_c = a - w @ a, b - w @ b
    return float((w @ (a_c * b_c)) / np.sqrt((w @ a_c**2) * (w @ b_c**2)))


def split_half_prediction(p_level: float, d_level: float, halves: SplitHalf, weights: np.ndarray) -> float:
    """The correlation of the two half-means that the model predicts (plan equation 10)."""
    w = weights / weights.sum()
    inv_first, inv_second = w @ (1 / halves.days_first), w @ (1 / halves.days_second)
    return p_level / np.sqrt((p_level + d_level * inv_first) * (p_level + d_level * inv_second))


def implied_r7(rho: float, halves: SplitHalf) -> float:
    """R_7 of the daily mean that an observed split-half correlation rho implies.

    Solves rho = 1 / sqrt((1 + r a1)(1 + r a2)) for r = D_level / P_level, with a1, a2 the
    mean of 1/D over people in each half, then returns 1 / (1 + r / 7).
    """
    a1, a2 = (1 / halves.days_first).mean(), (1 / halves.days_second).mean()
    r = (-(a1 + a2) + np.sqrt((a1 + a2) ** 2 - 4 * a1 * a2 * (1 - 1 / rho**2))) / (2 * a1 * a2)
    return 1 / (1 + r / 7)


@dataclass
class LastDay:
    """V2: each participant's last valid day, held out, and what their other days give.

    y: (n_people, K) residual bin means of the held-out day
    own_mean: (n_people, K) mean of the other days per bin; own_days: days behind it
    level: (n_people,) mean of the other days' daily means; level_days: number of other days
    train: Moments of the other days, from which Cb and Cu are re-estimated
    """

    y: np.ndarray
    own_mean: np.ndarray
    own_days: np.ndarray
    level: np.ndarray
    level_days: np.ndarray
    train: Moments


def last_day_split(bins: Bins, starts: np.ndarray) -> LastDay:
    """Hold out each participant's last valid day and summarize the remaining days."""
    last = starts[1:] - 1
    train_rows = np.ones(len(bins.mean), bool)
    train_rows[last] = False
    train_starts = starts - np.arange(len(starts))
    train_bins = Bins(bins.width, bins.mean[train_rows], bins.ss[train_rows], bins.n[train_rows])
    observed = ~np.isnan(train_bins.mean)
    own_days = np.add.reduceat(observed, train_starts[:-1], axis=0).astype(float)
    own_sum = np.add.reduceat(np.nan_to_num(train_bins.mean), train_starts[:-1], axis=0)
    own_mean = np.divide(own_sum, own_days, out=np.full(own_sum.shape, np.nan), where=own_days > 0)
    level_days = np.diff(train_starts).astype(float)
    level = np.add.reduceat(day_means(train_bins), train_starts[:-1]) / level_days
    return LastDay(bins.mean[last], own_mean, own_days, level, level_days, participant_moments(train_bins, train_starts))


def last_day_errors(person: np.ndarray, day: np.ndarray, held: LastDay, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observed and model-expected mean squared errors of the four predictors, each (4, K).

    Predictors of the held-out residual bin mean: (i) the population mean 0, (ii) the
    person's raw mean, (iii) the course shrinkage w_D(k) times that mean, (iv) the scalar
    model w_L times the person's overall mean. Bins are averaged over the participants
    whose held-out bin and own mean exist.
    """
    cb, cu = np.diag(person), np.diag(day)
    n_bins = len(cb)
    p_level, d_level = person.mean(), day.mean()
    days = np.maximum(held.own_days, 1)
    shrink = cb / (cb + cu / days)
    w_level = (p_level / (p_level + d_level / held.level_days))[:, None]
    predictions = [np.zeros_like(held.y), held.own_mean, shrink * held.own_mean, w_level * held.level[:, None] * np.ones(n_bins)]
    expected = [
        np.broadcast_to(cb + cu, held.y.shape),
        cu * (1 + 1 / days),
        cu * (1 + shrink / days),
        cb + cu - 2 * w_level * person.sum(axis=1) / n_bins + w_level * p_level,
    ]
    usable = ~np.isnan(held.y) & (held.own_days > 0)
    w = weights[:, None] * usable
    observed = np.stack([(w * np.nan_to_num((held.y - p) ** 2)).sum(axis=0) for p in predictions]) / w.sum(axis=0)
    model = np.stack([(w * np.nan_to_num(e)).sum(axis=0) for e in expected]) / w.sum(axis=0)
    return observed, model


def validate(fit: Fit, cohort: Cohort, weights: np.ndarray) -> dict:
    """V1 and V2 (with H3) on the full sample and on every bootstrap resample."""
    daily = day_means(fit.bins)
    halves = split_half(daily, cohort.starts)
    held = last_day_split(fit.bins, cohort.starts)
    ones = np.ones(cohort.n_people)
    s = fit.summary

    def one_run(w: np.ndarray, person: np.ndarray, day: np.ndarray, train_person: np.ndarray, train_day: np.ndarray) -> dict:
        rho_obs = weighted_correlation(halves.first, halves.second, w)
        rho_pred = split_half_prediction(person.mean(), day.mean(), halves, w)
        observed, model = last_day_errors(train_person, train_day, held, w)
        return {
            "rho_obs": rho_obs,
            "rho_pred": rho_pred,
            "rho_gap": rho_obs - rho_pred,
            "mse_obs": observed,
            "mse_pred": model,
            "mse_ratio_sum": observed.sum(axis=1) / model.sum(axis=1),
            "H3_ratio": observed[2].sum() / observed[3].sum(),
        }

    train_person, train_day, _ = covariances(held.train, ones)
    full = one_run(ones, fit.person, fit.day, train_person[0], train_day[0])
    full["R7_implied"] = implied_r7(full["rho_obs"], halves)
    full["R7_level"] = s["R7_level"]
    collected: dict[str, list] = {}
    for start in range(0, len(weights), 50):
        block = weights[start : start + 50]
        person, day, _ = covariances(fit.moments, block)
        t_person, t_day, _ = covariances(held.train, block)
        for b in range(len(block)):
            for key, value in one_run(block[b], person[b], day[b], t_person[b], t_day[b]).items():
                collected.setdefault(key, []).append(value)
    boot = {key: np.asarray(values) for key, values in collected.items()}
    return {"full": full, "boot": boot, "halves": halves, "held": held}


def replication(cohort: Cohort, settings: Settings) -> dict:
    """V3: fit everything separately on each survey cycle and compare."""
    fits = {}
    for cycle in sorted(cohort.keys["cycle"].unique()):
        rows = (cohort.keys["cycle"] == cycle).to_numpy()
        part = Cohort(cohort.keys.loc[rows].reset_index(drop=True), cohort.y[rows], participant_starts(cohort.keys.loc[rows, "SEQN"].to_numpy()))
        fits[cycle] = fit_model(part, settings).summary
    first, second = fits.values()
    out = {f"{level}_share_mean_diff": abs(first[f"{level}_share_mean"] - second[f"{level}_share_mean"]) for level in ("person", "day", "minute")}
    for name in ("person", "day"):
        for q in range(3):
            out[f"{name}_pc{q + 1}_cos"] = cosine(first[f"{name}_eigvec"][:, q], second[f"{name}_eigvec"][:, q])
    return {"fits": fits, "comparison": out}


def weekend_diagnostics(cohort: Cohort, settings: Settings, weights: np.ndarray) -> dict:
    """Post hoc: does the placement of the weekend explain the V1 and V2 failures?

    Uses the participants with all 7 days valid, refitted on their own, so that everyone
    has the same split (3 + 4 days), the same held-out day (day 8) and every lag. Returns
    V2 by the type of the held-out day, V1 by whether both halves hold a weekend day, and
    the mean product of two residual daily means by lag and pair type (weekday-weekday,
    weekday-weekend), with intervals from the participant bootstrap `weights`.
    """
    days = np.diff(cohort.starts)
    seven = days == 7
    rows = np.repeat(seven, days)
    keys = cohort.keys.loc[rows].reset_index(drop=True)
    part = Cohort(keys, cohort.y[rows], participant_starts(keys["SEQN"].to_numpy()))
    fit = fit_model(part, settings)
    n = part.n_people
    weekend = part.weekend.reshape(n, 7)
    last = np.zeros(len(cohort.keys), bool)
    last[cohort.starts[1:] - 1] = True
    out = {
        "people": n,
        "last_day_weekend_share": float(cohort.weekend[last].mean()),
        "other_days_weekend_share": float(cohort.weekend[~last].mean()),
    }

    held = last_day_split(fit.bins, part.starts)
    person, day, _ = covariances(held.train, np.ones(n))
    for flag, name in ((False, "weekday"), (True, "weekend")):
        w = (weekend[:, 6] == flag).astype(float)
        observed, expected = last_day_errors(person[0], day[0], held, w)
        out[f"v2_last_{name}"] = {"people": int(w.sum()), "ratio": observed.sum(axis=1) / expected.sum(axis=1), "H3": observed[2].sum() / observed[3].sum()}

    daily = day_means(fit.bins)
    halves = split_half(daily, part.starts)
    both_halves = weekend[:, :3].any(axis=1) & weekend[:, 3:].any(axis=1)
    s = fit.summary
    for flag, name in ((True, "split"), (False, "together")):
        w = (both_halves == flag).astype(float)
        observed = weighted_correlation(halves.first, halves.second, w)
        predicted = split_half_prediction(s["P_level"], s["D_level"], halves, w)
        out[f"v1_weekend_{name}"] = {"people": int(w.sum()), "observed": observed, "predicted": predicted, "gap": observed - predicted}

    daily = daily.reshape(n, 7)
    lag = np.abs(np.arange(7)[:, None] - np.arange(7)[None, :])
    products = daily[:, :, None] * daily[:, None, :]
    pair_types = {"weekday_weekday": ~weekend[:, :, None] & ~weekend[:, None, :], "weekday_weekend": weekend[:, :, None] != weekend[:, None, :]}
    values, available = np.zeros((n, 2, 6)), np.zeros((n, 2, 6))
    for t, mask in enumerate(pair_types.values()):
        for step in range(1, 7):
            pairs = mask & (lag == step)[None]
            count = pairs.sum(axis=(1, 2))
            values[:, t, step - 1] = (products * pairs).sum(axis=(1, 2)) / np.maximum(count, 1)
            available[:, t, step - 1] = count > 0
    flat_values, flat_available = values.reshape(n, -1), available.reshape(n, -1)
    boot = (weights[:, seven] @ flat_values) / (weights[:, seven] @ flat_available)
    point = flat_values.sum(axis=0) / flat_available.sum(axis=0)
    low, high = interval(boot)
    off_diagonal = lag[None] > 0
    for t, name in enumerate(pair_types):
        cut = slice(6 * t, 6 * t + 6)
        out[f"lag_{name}"] = {"cov": point[cut], "low": low[cut], "high": high[cut]}
    out["lag_all_pairs"] = float(((products * off_diagonal).sum(axis=(1, 2)) / 42).mean())
    return out


# ---------------------------------------------------------------------------------------
# 7b. Extension (post hoc): separate weekday and weekend person effects
# ---------------------------------------------------------------------------------------

PAIR_TYPES = ("same_weekday", "same_weekend", "weekday_weekday", "weekend_weekend", "weekday_weekend")


@dataclass
class TypeMoments:
    """Each participant's mean products of residual bin vectors, by day type.

    Keys of values and available (see PAIR_TYPES): same_weekday and same_weekend use one day
    with itself; weekday_weekday and weekend_weekend use two different days of that type;
    weekday_weekend uses a weekday with a weekend day. Arrays are (n_people, K, K), or
    (n_people, K) when only the diagonal (one bin with itself) is kept.
    """

    values: dict
    available: dict


def type_moments(bins: Bins, starts: np.ndarray, weekend: np.ndarray, diagonal_only: bool = False) -> TypeMoments:
    """Moment pieces of the extended model, in which b_i(k) differs between weekdays and weekends."""
    n_people, n_bins = len(starts) - 1, bins.mean.shape[1]
    shape = (n_people, n_bins) if diagonal_only else (n_people, n_bins, n_bins)
    values = {key: np.zeros(shape, np.float32) for key in PAIR_TYPES}
    available = {key: np.zeros(shape, np.float32) for key in PAIR_TYPES}
    x_all = np.nan_to_num(bins.mean)
    m_all = (~np.isnan(bins.mean)).astype(np.float64)

    def products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a * b).sum(axis=0) if diagonal_only else a.T @ b

    def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b if diagonal_only else np.outer(a, b)

    def store(key: str, i: int, total: np.ndarray, count: np.ndarray) -> None:
        values[key][i] = np.divide(total, count, out=np.zeros_like(total), where=count > 0.5)
        available[key][i] = count > 0.5

    for i in range(n_people):
        rows = slice(starts[i], starts[i + 1])
        x, m, is_weekend = x_all[rows], m_all[rows], weekend[rows]
        parts = {}
        for name, select in (("weekday", ~is_weekend), ("weekend", is_weekend)):
            xs, ms = x[select], m[select]
            same, same_n = products(xs, xs), products(ms, ms)
            parts[name] = (xs.sum(axis=0), ms.sum(axis=0))
            store(f"same_{name}", i, same, same_n)
            total, count = parts[name]
            store(f"{name}_{name}", i, outer(total, total) - same, outer(count, count) - same_n)
        (total_d, count_d), (total_e, count_e) = parts["weekday"], parts["weekend"]
        store("weekday_weekend", i, outer(total_d, total_e), outer(count_d, count_e))
    return TypeMoments(values, available)


def type_covariances(moments: TypeMoments, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted moment estimates of every pair type; arrays (B, K, K) or (B, K), NaN without data."""
    weights = np.atleast_2d(weights).astype(np.float64)
    out = {}
    for key in PAIR_TYPES:
        values, available = moments.values[key], moments.available[key]
        n_people = len(values)
        numerator = weights @ values.reshape(n_people, -1)
        denominator = weights @ available.reshape(n_people, -1)
        estimate = np.full(numerator.shape, np.nan)
        np.divide(numerator, denominator, out=estimate, where=denominator > 0)
        out[key] = estimate.reshape((len(weights),) + values.shape[1:])
    out["day_weekday"] = out["same_weekday"] - out["weekday_weekday"]
    out["day_weekend"] = out["same_weekend"] - out["weekend_weekend"]
    return out


def extension_summary(c_bin: dict[str, np.ndarray], c_day: dict[str, np.ndarray]) -> dict:
    """Quantities of the extended model from one set of estimates.

    c_bin: per-bin (diagonal) covariances, arrays (K,); c_day: the same for residual daily
    means, arrays (1,), which are on the scale that V1 correlates. rho: correlation of a
    person's weekday and weekend effects; R7_week: reliability of a mean of 5 weekdays and
    2 weekend days for the person's typical week, weighted 5/7 and 2/7.
    """
    level = {key: float(c_day[key][0]) for key in ("weekday_weekday", "weekend_weekend", "weekday_weekend", "day_weekday", "day_weekend")}
    p_ww, p_ee, p_we = level["weekday_weekday"], level["weekend_weekend"], level["weekday_weekend"]
    person_week = (25 * p_ww + 4 * p_ee + 20 * p_we) / 49
    noise_week = (5 * level["day_weekday"] + 2 * level["day_weekend"]) / 49
    return {
        **{f"level_{key}": value for key, value in level.items()},
        "rho_level": p_we / np.sqrt(p_ww * p_ee),
        "rho_bin": c_bin["weekday_weekend"] / np.sqrt(c_bin["weekday_weekday"] * c_bin["weekend_weekend"]),
        "R7_week": person_week / (person_week + noise_week),
    }


def typed_last_day_errors(c: dict[str, np.ndarray], held: LastDay, last_weekend: np.ndarray, own: dict[str, np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed and expected squared error of the extended shrinkage predictor, each (K,) per group.

    The held-out residual bin mean of a day of type t is predicted from the person's weekday
    mean and weekend mean with the best linear weights a = S^-1 c, the course shrinkage w_D
    written for two day types. c holds diagonal covariances (K,) from the training days.
    Returns, for each bin (K,), the weighted sums over participants of the observed squared
    error, of the expected squared error, and of the weights.
    """
    c_ww, c_ee, c_we = c["weekday_weekday"], c["weekend_weekend"], c["weekday_weekend"]
    u_w, u_e = c["day_weekday"], c["day_weekend"]
    n_w, n_e = own["weekday_days"], own["weekend_days"]
    s11 = c_ww + u_w / np.maximum(n_w, 1)
    s22 = c_ee + u_e / np.maximum(n_e, 1)
    target_w = np.where(last_weekend[:, None], c_we, c_ww)
    target_e = np.where(last_weekend[:, None], c_ee, c_we)
    target_var = np.where(last_weekend[:, None], c_ee + u_e, c_ww + u_w)
    both = n_e > 0
    det = s11 * s22 - c_we**2
    a_w = np.where(both, (s22 * target_w - c_we * target_e) / det, target_w / s11)
    a_e = np.where(both, (s11 * target_e - c_we * target_w) / det, 0.0)
    prediction = a_w * np.nan_to_num(own["weekday_mean"]) + a_e * np.nan_to_num(own["weekend_mean"])
    expected = target_var - a_w * target_w - a_e * target_e
    usable = ~np.isnan(held.y) & (n_w > 0)
    w = weights[:, None] * usable
    observed = (w * np.nan_to_num((held.y - prediction) ** 2)).sum(axis=0)
    return observed, (w * expected).sum(axis=0), w.sum(axis=0)


def resample(estimates: dict[str, np.ndarray], b: int) -> dict[str, np.ndarray]:
    """The b-th resample of every array in a dict of stacked estimates."""
    return {key: value[b] for key, value in estimates.items()}


def weekend_extension(fit: Fit, cohort: Cohort, weights: np.ndarray, chunk: int = 50) -> dict:
    """Post hoc: refit with separate weekday and weekend person effects and rerun V1 and V2.

    Returns the full-sample results and their bootstrap samples (same `weights` as elsewhere).
    """
    weekend = cohort.weekend
    daily = day_means(fit.bins)
    day_bins = Bins(fit.bins.width, daily[:, None], np.zeros((len(daily), 1)), np.ones((len(daily), 1)))
    bin_moments = type_moments(fit.bins, cohort.starts, weekend, diagonal_only=True)
    day_moments = type_moments(day_bins, cohort.starts, weekend, diagonal_only=True)
    pooled_day = participant_moments(day_bins, cohort.starts)
    held = last_day_split(fit.bins, cohort.starts)
    last = cohort.starts[1:] - 1
    last_weekend = weekend[last]
    train_rows = np.ones(len(weekend), bool)
    train_rows[last] = False
    train_starts = cohort.starts - np.arange(len(cohort.starts))
    train_bins = Bins(fit.bins.width, fit.bins.mean[train_rows], fit.bins.ss[train_rows], fit.bins.n[train_rows])
    train_weekend = weekend[train_rows]
    train_moments = type_moments(train_bins, train_starts, train_weekend, diagonal_only=True)
    own = {}
    for name, select in (("weekday", ~train_weekend), ("weekend", train_weekend)):
        observed = ~np.isnan(train_bins.mean) & select[:, None]
        days = np.add.reduceat(observed, train_starts[:-1], axis=0).astype(float)
        total = np.add.reduceat(np.where(observed, train_bins.mean, 0), train_starts[:-1], axis=0)
        own[f"{name}_days"], own[f"{name}_mean"] = days, np.divide(total, days, out=np.full(total.shape, np.nan), where=days > 0)

    # V1 with day types: each half's composition of weekdays and weekend days
    halves = split_half(daily, cohort.starts)
    counts = np.zeros((cohort.n_people, 2, 2))  # half, (weekday, weekend)
    for i in range(cohort.n_people):
        flags = weekend[cohort.starts[i] : cohort.starts[i + 1]]
        half = len(flags) // 2
        counts[i, 0] = [(~flags[:half]).sum(), flags[:half].sum()]
        counts[i, 1] = [(~flags[half:]).sum(), flags[half:].sum()]

    def v1_prediction(level: dict, w: np.ndarray) -> float:
        p_ww, p_ee, p_we = level["level_weekday_weekday"], level["level_weekend_weekend"], level["level_weekday_weekend"]
        d_w, d_e = level["level_day_weekday"], level["level_day_weekend"]
        (w1, e1), (w2, e2) = counts[:, 0].T, counts[:, 1].T
        n1, n2 = w1 + e1, w2 + e2
        var1 = (w1**2 * p_ww + e1**2 * p_ee + 2 * w1 * e1 * p_we + w1 * d_w + e1 * d_e) / n1**2
        var2 = (w2**2 * p_ww + e2**2 * p_ee + 2 * w2 * e2 * p_we + w2 * d_w + e2 * d_e) / n2**2
        cov = (w1 * w2 * p_ww + e1 * e2 * p_ee + (w1 * e2 + e1 * w2) * p_we) / (n1 * n2)
        share = w / w.sum()
        return float((share @ cov) / np.sqrt((share @ var1) * (share @ var2)))

    def one_run(c_bin: dict, c_day: dict, c_train: dict, old_person: np.ndarray, old_day: np.ndarray, w: np.ndarray) -> dict:
        summary = extension_summary(c_bin, c_day)
        result = {**summary, "v1_observed": weighted_correlation(halves.first, halves.second, w), "v1_predicted": v1_prediction(summary, w)}
        result["v1_gap"] = result["v1_observed"] - result["v1_predicted"]
        for name, group in (("weekday", ~last_weekend), ("weekend", last_weekend), ("all", np.ones(len(last_weekend), bool))):
            observed, expected, total = typed_last_day_errors(c_train, held, last_weekend, own, w * group)
            old_observed, old_expected = last_day_errors(old_person, old_day, held, w * group)
            result[f"v2_ratio_{name}"] = observed.sum() / expected.sum()
            result[f"v2_ratio_iii_{name}"] = old_observed[2].sum() / old_expected[2].sum()
            result[f"error_vs_iii_{name}"] = (observed / total).sum() / old_observed[2].sum()
        return result

    ones = np.ones(cohort.n_people)
    old_person, old_day, _ = covariances(held.train, ones)
    full = one_run(*(resample(type_covariances(mom, ones), 0) for mom in (bin_moments, day_moments, train_moments)), old_person[0], old_day[0], ones)
    full["people_last_weekend"] = int(last_weekend.sum())
    person_day, day_day, _ = covariances(pooled_day, ones)  # daily-mean scale, all day pairs pooled
    same = {"level_weekday_weekday": person_day[0, 0, 0], "level_weekend_weekend": person_day[0, 0, 0], "level_weekday_weekend": person_day[0, 0, 0],
            "level_day_weekday": day_day[0, 0, 0], "level_day_weekend": day_day[0, 0, 0]}
    full["v1_predicted_no_interaction"] = v1_prediction(same, ones)
    full["v1_gap_no_interaction"] = full["v1_observed"] - full["v1_predicted_no_interaction"]
    collected: dict[str, list] = {}
    for start in range(0, len(weights), chunk):
        block = weights[start : start + chunk]
        c_bin, c_day, c_train = (type_covariances(mom, block) for mom in (bin_moments, day_moments, train_moments))
        o_person, o_day, _ = covariances(held.train, block)
        for b in range(len(block)):
            result = one_run(resample(c_bin, b), resample(c_day, b), resample(c_train, b), o_person[b], o_day[b], block[b])
            for key, value in result.items():
                collected.setdefault(key, []).append(value)
    return {"full": full, "boot": {key: np.asarray(values) for key, values in collected.items()}}


# ---------------------------------------------------------------------------------------
# 8. Sensitivity analyses
# ---------------------------------------------------------------------------------------


def sensitivity_row(fit: Fit, n_people: int) -> dict:
    """The quantities compared across sensitivity analyses."""
    s = fit.summary
    return {
        "participants": n_people,
        "days": len(fit.bins.mean),
        "person share": s["person_share"],
        "day share": s["day_share"],
        "minute share": s["minute_share"],
        "H1: mean R1, 08-20": s["H1_mean_R1_waking"],
        "R7 daily mean (24 h)": s["R7_level"],
        "R7 mean of 08-20": s["R7_level_waking"],
        "D* daily mean": s["Dstar_level"],
        "level share of person variance": s["level_share_person"],
    }


# ---------------------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------------------

COLORS = {"person": "#1f5fa8", "day": "#e07b00", "minute": "#9a9a9a", "rhythm": "#4c9a52"}


def set_style() -> None:
    """One plot style for all figures: 8 pt text, no top or right spines."""
    import matplotlib

    matplotlib.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def bin_hours(n_bins: int) -> np.ndarray:
    """Clock hour at the middle of each bin."""
    return (np.arange(n_bins) + 0.5) * 24 / n_bins


def hour_axis(ax, step: int = 4) -> None:
    """Format an x axis of clock hours 0-24 with a tick every `step` hours."""
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, step))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, step)])


def save_figure(figure, path: Path) -> None:
    """Save a figure as PDF (for LaTeX) and PNG (for slides and GitHub)."""
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=200)


def bin_means_of(y: np.ndarray, width: int = 30) -> np.ndarray:
    """Bin means of Y (not residuals) of a few days, NaN with fewer than half the minutes."""
    blocks = y.reshape(len(y), -1, width)
    n = (~np.isnan(blocks)).sum(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(n >= width // 2, np.nanmean(blocks, axis=2), np.nan)


def figure_data(cohort: Cohort, fit: Fit, missing: pd.Series, path: Path) -> None:
    """Figure 1: the three levels in one participant, the shared rhythm and missing minutes."""
    import matplotlib.pyplot as plt

    days_per_person = np.diff(cohort.starts)
    person = int(np.flatnonzero(days_per_person == 7)[0])
    rows = slice(cohort.starts[person], cohort.starts[person + 1])
    y_person = cohort.y[rows]
    means = bin_means_of(y_person)
    population = bin_means_of(fit.mu[:1])[0]
    minutes = np.arange(MINUTES_PER_DAY) / 60
    hours = bin_hours(48)

    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axes[0]
    ax.plot(minutes, y_person[0], color=COLORS["minute"], lw=0.4, label="minute values")
    ax.step(np.r_[hours - 0.25, 24], np.r_[means[0], means[0][-1]], where="post", color=COLORS["person"], lw=1.2, label="30-min bin means")
    hour_axis(ax, step=6)
    ax.set_ylabel("log(1 + MIMS)")
    ax.set_title("a  One day of one participant", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    for day in means:
        ax.plot(hours, day, color=COLORS["day"], lw=0.6, alpha=0.7)
    ax.plot(hours, np.nanmean(means, axis=0), color=COLORS["person"], lw=1.6, label="this person's mean")
    ax.plot(hours, population, color="black", lw=1, ls="--", label="all participants")
    hour_axis(ax, step=6)
    ax.set_title("b  Seven days of the same participant", loc="left")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.plot(minutes, fit.mu[0], color=COLORS["rhythm"], lw=1, label="weekdays")
    ax.plot(minutes, fit.mu[1], color=COLORS["rhythm"], lw=1, ls=":", label="weekends")
    hour_axis(ax, step=6)
    ax.set_ylabel("mean log(1 + MIMS)")
    twin = ax.twinx()
    twin.bar(missing.index + 0.5, 100 * missing.to_numpy(), width=0.9, color="black", alpha=0.15, label="missing minutes")
    twin.set_ylabel("missing minutes (%)")
    twin.spines["right"].set_visible(True)
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_title("c  Shared rhythm and missing data", loc="left")
    ax.legend(loc="upper left")
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def figure_shares(fit: Fit, boot: dict, path: Path) -> None:
    """Figure 2: person, day and minute variance and shares over the 24 hours."""
    import matplotlib.pyplot as plt

    s = fit.summary
    hours = bin_hours(len(fit.s2m))
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    stack = [s["person_var_bin"], s["day_var_bin"], s["minute_var_bin"]]
    ax.stackplot(hours, *stack, colors=[COLORS["person"], COLORS["day"], COLORS["minute"]], labels=["person", "day", "minute"], alpha=0.85)
    hour_axis(ax)
    ax.set_ylabel("variance of log(1 + MIMS)")
    ax.set_title("a  Variance components by time of day", loc="left")
    ax.legend(loc="upper left")
    ax = axes[1]
    for level in ("person", "day", "minute"):
        low, high = interval(boot[f"{level}_share_bin"])
        ax.fill_between(hours, low, high, color=COLORS[level], alpha=0.25, lw=0)
        ax.plot(hours, s[f"{level}_share_bin"], color=COLORS[level], lw=1.3, label=level)
    ax.axvspan(WAKING_MINUTES[0] / 60, WAKING_MINUTES[1] / 60, color="black", alpha=0.04, lw=0)
    hour_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of the variance")
    ax.set_title("b  Shares with 95% bootstrap bands", loc="left")
    ax.legend(loc="upper right", ncol=3)
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def figure_shapes(fit: Fit, path: Path) -> None:
    """Figure 3: leading person and day shapes, drawn as mean +- 2 sqrt(lambda) phi."""
    import matplotlib.pyplot as plt

    s = fit.summary
    population = bin_means_of(fit.mu[:1])[0]
    hours = bin_hours(len(population))
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for row, name in enumerate(("person", "day")):
        for q in range(3):
            ax = axes[row, q]
            step = 2 * np.sqrt(s[f"{name}_eigval"][q]) * s[f"{name}_eigvec"][:, q]
            ax.plot(hours, population, color="black", lw=0.8)
            ax.plot(hours, population + step, color=COLORS[name], lw=1.2, label="+")
            ax.plot(hours, population - step, color=COLORS[name], lw=1.2, ls="--", label="-")
            share = 100 * s[f"{name}_eigshare"][q]
            ax.set_title(f"{name} PC{q + 1} ({share:.0f}% of {name} variance)", loc="left")
            hour_axis(ax, step=6)
        axes[row, 0].set_ylabel("log(1 + MIMS)")
    axes[0, 0].legend(["population mean", "mean + 2 sd", "mean - 2 sd"], loc="upper left")
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def figure_reliability(fit: Fit, boot: dict, validation: dict, path: Path) -> None:
    """Figure 4: reliability by time of day and against the number of days."""
    import matplotlib.pyplot as plt

    s = fit.summary
    hours = bin_hours(len(fit.s2m))
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    for key, label, style in (("R1_bin", "1 day", "--"), ("R7_bin", "7 days", "-")):
        low, high = interval(boot[key])
        ax.fill_between(hours, low, high, color=COLORS["person"], alpha=0.2, lw=0)
        ax.plot(hours, s[key], color=COLORS["person"], ls=style, lw=1.2, label=f"average of {label}")
    ax.axhline(0.8, color="black", lw=0.6, ls=":")
    ax.axvspan(WAKING_MINUTES[0] / 60, WAKING_MINUTES[1] / 60, color="black", alpha=0.04, lw=0)
    hour_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("reliability of a half-hour mean")
    ax.set_title("a  Reliability by time of day", loc="left")
    ax.legend(loc="lower right")

    ax = axes[1]
    days = np.arange(1, 15)
    for part, color in (("level", COLORS["person"]), ("timing", COLORS["day"])):
        p, d = boot[f"P_{part}"][:, None], boot[f"D_{part}"][:, None]
        curves = p / (p + d / days)
        low, high = interval(curves)
        ax.fill_between(days, low, high, color=color, alpha=0.25, lw=0)
        point = s[f"P_{part}"] / (s[f"P_{part}"] + s[f"D_{part}"] / days)
        label = "daily mean (level)" if part == "level" else "daily shape (timing)"
        ax.plot(days, point, color=color, lw=1.3, label=label)
    full = validation["full"]
    ax.plot([7], [full["R7_implied"]], marker="o", color="black", ms=4, ls="none", label="V1: first vs second half")
    ax.axhline(0.8, color="black", lw=0.6, ls=":")
    ax.set_xlabel("number of monitoring days D")
    ax.set_ylabel("reliability $R_D$")
    ax.set_ylim(0, 1)
    ax.set_title("b  Reliability against number of days", loc="left")
    ax.legend(loc="lower right")
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def figure_validation(validation: dict, replication_result: dict, weekend_diag: dict, path: Path) -> None:
    """Figure 5: V2 error ratios by bin, V3 shares by cycle, and the post-hoc pair covariances."""
    import matplotlib.pyplot as plt

    full = validation["full"]
    hours = bin_hours(full["mse_obs"].shape[1])
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    colors = ["black", COLORS["minute"], COLORS["person"], COLORS["day"]]
    for p, (name, color) in enumerate(zip(PREDICTORS, colors)):
        ax.plot(hours, full["mse_obs"][p] / full["mse_pred"][p], color=color, lw=1, label=name)
    ax.axhspan(0.95, 1.05, color="black", alpha=0.06, lw=0)
    ax.axhline(1, color="black", lw=0.5)
    hour_axis(ax, step=6)
    ax.set_ylabel("observed / expected squared error")
    ax.set_title("a  V2: each person's last day", loc="left")
    ax.legend(loc="lower right", fontsize=5.5)
    ax = axes[1]
    for (cycle, summary), style in zip(replication_result["fits"].items(), ("-", "--")):
        for level in ("person", "day", "minute"):
            label = level if style == "-" else None
            ax.plot(bin_hours(len(summary["minute_var_bin"])), summary[f"{level}_share_bin"], color=COLORS[level], ls=style, lw=1, label=label)
    hour_axis(ax, step=6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of the variance")
    ax.set_title("b  V3: 2011-12 (solid), 2013-14 (dashed)", loc="left")
    ax.legend(loc="upper left", ncol=3, fontsize=6)
    ax = axes[2]
    steps = np.arange(1, 7)
    for name, color, label, shift in (("weekday_weekday", COLORS["person"], "two weekdays", -0.08), ("weekday_weekend", COLORS["day"], "weekday and weekend day", 0.08)):
        lag = weekend_diag[f"lag_{name}"]
        error = np.abs(np.vstack([lag["low"], lag["high"]]) - lag["cov"])
        ax.errorbar(steps + shift, lag["cov"], yerr=error, color=color, marker="o", ms=3, lw=1, capsize=2, label=label)
    ax.axhline(weekend_diag["lag_all_pairs"], color="black", lw=0.8, ls="--", label="model: one value")
    ax.set_xlabel("days between the two days")
    ax.set_ylabel("covariance of daily means")
    ax.set_title("c  Post hoc: 7-day participants", loc="left")
    ax.legend(loc="lower left", fontsize=6)
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def figure_extension(extension: dict, path: Path, slide: bool = False) -> None:
    """Figure 6: weekday-weekend correlation of person effects by time of day, and V2 by day type.

    slide=True draws panel a alone with 18 pt text, for the defense slides.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    full, boot = extension["full"], extension["boot"]
    rho = full["rho_bin"]
    hours = bin_hours(len(rho))
    low, high = interval(boot["rho_bin"])
    style = {"font.size": 18, "axes.labelsize": 18, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18, "lines.linewidth": 3} if slide else {}
    with matplotlib.rc_context(style):
        figure, axes = plt.subplots(1, 1 if slide else 2, figsize=(10, 5.4) if slide else (7.2, 2.6))
        ax = axes if slide else axes[0]
        ax.fill_between(hours, low, high, color=COLORS["person"], alpha=0.25, lw=0)
        ax.plot(hours, rho, color=COLORS["person"], lw=3 if slide else 1.3, label="weekday-weekend correlation")
        ax.axhline(1, color="black", lw=0.8, ls="--", label="no person-specific weekend effect")
        hour_axis(ax, step=6)
        ax.set_ylim(0.4, 1.05)
        ax.set_ylabel("correlation of person effects")
        ax.legend(loc="lower right")
        if slide:
            figure.tight_layout()
            figure.savefig(path.with_suffix(".png"), dpi=200)
            plt.close(figure)
            return
        ax.set_title("a  A person's weekdays and weekends", loc="left")
        ax = axes[1]
        groups = (("weekday", "weekday last day"), ("weekend", "weekend last day"))
        for g, (name, label) in enumerate(groups):
            for s, (key, model, color) in enumerate((("v2_ratio_iii", "one person effect", COLORS["minute"]), ("v2_ratio", "weekday and weekend effects", COLORS["person"]))):
                value = full[f"{key}_{name}"]
                lo, hi = interval(boot[f"{key}_{name}"])
                ax.bar(g + (s - 0.5) * 0.38, value, width=0.36, color=color, yerr=[[value - lo], [hi - value]], capsize=2, label=model if g == 0 else None)
        ax.axhspan(0.95, 1.05, color="black", alpha=0.06, lw=0)
        ax.axhline(1, color="black", lw=0.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([label for _, label in groups])
        ax.set_ylim(0.9, max(1.3, ax.get_ylim()[1]))
        ax.set_ylabel("observed / expected error")
        ax.set_title("b  V2 for the shrunken personal mean", loc="left")
        ax.legend(loc="upper left", fontsize=6)
        figure.tight_layout()
        save_figure(figure, path)
        plt.close(figure)


def figure_slides(cohort: Cohort, fit: Fit, boot: dict, validation: dict, missing: pd.Series, out_dir: Path) -> None:
    """Single-panel versions of the main figures with 18 pt text, for the defense slides."""
    import matplotlib
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    s = fit.summary
    hours = bin_hours(len(fit.s2m))
    with matplotlib.rc_context({"font.size": 18, "axes.labelsize": 18, "axes.titlesize": 18, "legend.fontsize": 18, "xtick.labelsize": 18, "ytick.labelsize": 18, "lines.linewidth": 3}):

        def new() -> tuple:
            return plt.subplots(figsize=(10, 5.4))

        def done(figure, name: str) -> None:
            figure.tight_layout()
            figure.savefig(out_dir / f"{name}.png", dpi=200)
            plt.close(figure)

        days_per_person = np.diff(cohort.starts)
        person = int(np.flatnonzero(days_per_person == 7)[0])
        means = bin_means_of(cohort.y[cohort.starts[person] : cohort.starts[person + 1]])
        figure, ax = new()
        for day in means:
            ax.plot(hours, day, color=COLORS["day"], lw=1.2, alpha=0.6)
        ax.plot(hours, np.nanmean(means, axis=0), color=COLORS["person"], label="one person's mean")
        ax.plot(hours, bin_means_of(fit.mu[:1])[0], color="black", ls="--", label="all participants")
        hour_axis(ax)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_ylabel("log(1 + MIMS)")
        ax.legend(loc="upper left")
        done(figure, "slide_one_person")

        figure, ax = new()
        for level in ("person", "day", "minute"):
            low, high = interval(boot[f"{level}_share_bin"])
            ax.fill_between(hours, low, high, color=COLORS[level], alpha=0.3, lw=0)
            ax.plot(hours, s[f"{level}_share_bin"], color=COLORS[level], label=level)
        hour_axis(ax)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("share of variance")
        ax.legend(loc="upper center", ncol=3)
        done(figure, "slide_shares")

        figure, ax = new()
        population = bin_means_of(fit.mu[:1])[0]
        step = 2 * np.sqrt(s["person_eigval"][0]) * s["person_eigvec"][:, 0]
        ax.plot(hours, population, color="black", lw=2, label="population mean")
        ax.plot(hours, population + step, color=COLORS["person"], label="+2 SD of person PC1")
        ax.plot(hours, population - step, color=COLORS["person"], ls="--", label="-2 SD of person PC1")
        hour_axis(ax)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_ylabel("log(1 + MIMS)")
        ax.legend(loc="upper left")
        done(figure, "slide_person_pc1")

        figure, ax = new()
        days = np.arange(1, 15)
        for part, color, label in (("level", COLORS["person"], "daily mean (level)"), ("timing", COLORS["day"], "daily shape (timing)")):
            p, d = boot[f"P_{part}"][:, None], boot[f"D_{part}"][:, None]
            low, high = interval(p / (p + d / days))
            ax.fill_between(days, low, high, color=color, alpha=0.3, lw=0)
            ax.plot(days, s[f"P_{part}"] / (s[f"P_{part}"] + s[f"D_{part}"] / days), color=color, label=label)
        ax.axhline(0.8, color="black", lw=1.5, ls=":")
        ax.axvline(7, color="black", lw=1, alpha=0.3)
        ax.set_xlabel("number of monitoring days")
        ax.set_ylabel("reliability")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right")
        done(figure, "slide_reliability")

        figure, ax = new()
        full = validation["full"]
        observed, expected = full["mse_obs"].mean(axis=1), full["mse_pred"].mean(axis=1)
        labels = ["population\nmean", "raw own\nmean", "shrunken own\nmean (timing)", "scalar model\n(level only)"]
        x = np.arange(4)
        ax.bar(x - 0.2, observed, width=0.4, color=COLORS["person"], label="observed")
        ax.bar(x + 0.2, expected, width=0.4, color=COLORS["minute"], label="expected by the model")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("mean squared error, last day")
        ax.legend(loc="upper right")
        done(figure, "slide_last_day")

        figure, ax = new()
        ax.bar(missing.index + 0.5, 100 * missing.to_numpy(), width=0.85, color=COLORS["minute"])
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_ylabel("unusable minutes (%)")
        done(figure, "slide_missing")


# ---------------------------------------------------------------------------------------
# 10. Output helpers
# ---------------------------------------------------------------------------------------


def to_jsonable(value):
    """Convert numpy values in nested dicts and lists to plain Python for json.dump."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_numbers(numbers: dict[str, str], path: Path) -> None:
    """Write quoted numbers as LaTeX macros, e.g. {"nPeople": "8,123"} -> \\newcommand{\\nPeople}{8,123}."""
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    path.write_text("% Written by notebooks/m8_mims.ipynb; do not edit by hand.\n" + "\n".join(lines) + "\n")


def report_numbers(results: dict) -> dict[str, str]:
    """Format the numbers quoted in the report and slides, from results.json, as macro values."""
    est, per_bin, flow = results["estimates"], results["per_bin"], results["flow"]
    traits = results["characteristics"]["All"]
    numbers: dict[str, str] = {}

    def put(name: str, value: float, digits: int = 2, scale: float = 1) -> None:
        numbers[name] = f"{scale * value:,.{digits}f}"

    def put_estimate(name: str, key: str, digits: int = 2, scale: float = 1) -> None:
        put(name, est[key]["estimate"], digits, scale)
        put(name + "Lo", est[key]["low"], digits, scale)
        put(name + "Hi", est[key]["high"], digits, scale)

    for name, key in (("nPam", "pam"), ("nAdult", "adult"), ("nNondom", "nondominant"), ("nAnyValid", "any_valid_day"), ("nPeople", "analysed"), ("nDays", "days")):
        numbers[name] = f"{flow[key]:,}"
    numbers["nPeopleG"] = f"{results['characteristics']['2011-12']['participants']:,}"
    numbers["nPeopleH"] = f"{results['characteristics']['2013-14']['participants']:,}"
    numbers["ageMeanSD"] = traits["age, mean (SD)"]
    numbers["femalePct"] = traits["female, %"]
    numbers["bmiMeanSD"] = traits["BMI, mean (SD)"]
    numbers["daysMean"] = traits["valid days, mean"]
    numbers["sevenPct"] = traits["7 valid days, %"]

    variance, share_total = results["partition"]["variance"], results["partition"]["share of total"]
    put("vTotal", variance["total (observed)"], 3)
    put("rhythmPct", share_total["shared rhythm, time of day"] + share_total["shared rhythm, weekday or weekend"], 0, 100)
    put("weekendPct", share_total["shared rhythm, weekday or weekend"], 1, 100)
    for level in ("person", "day", "minute"):
        put(f"{level}PctTotal", share_total[level], 0, 100)
        put_estimate(f"{level}Pct", f"{level}_share", 1, 100)
    put("gapPct", abs(variance["gap: observed minus parts"]) / variance["total (observed)"], 2, 100)

    shares = np.asarray(per_bin["person_share_bin"], dtype=float)
    width = 1440 // len(shares)
    for name, k in (("Max", int(np.nanargmax(shares))), ("Min", int(np.nanargmin(shares)))):
        put(f"personShare{name}", shares[k], 0, 100)
        numbers[f"personShare{name}Time"] = f"{k * width // 60:02d}:{k * width % 60:02d}"
    waking = np.arange(WAKING_MINUTES[0] // width, WAKING_MINUTES[1] // width)
    r1_bin = np.asarray(per_bin["R1_bin"], dtype=float)
    for name, k in (("Max", int(np.nanargmax(r1_bin[waking]))), ("Min", int(np.nanargmin(r1_bin[waking])))):
        put(f"RoneBin{name}", r1_bin[waking][k])
        minute = int(waking[k]) * width
        numbers[f"RoneBin{name}Time"] = f"{minute // 60:02d}:{minute % 60:02d}"
    r7_bin = np.asarray(per_bin["R7_bin"], dtype=float)[waking]
    put("RsevenBinMin", np.nanmin(r7_bin))
    put("RsevenBinMax", np.nanmax(r7_bin))
    numbers["RsevenBinPass"] = str(int((r7_bin >= 0.8).sum()))
    numbers["nWaking"] = str(len(waking))

    put_estimate("Hone", "H1_mean_R1_waking", 3)
    put_estimate("Rseven", "R7_level", 3)
    put_estimate("RoneLevel", "R1_level")
    put_estimate("RsevenTiming", "R7_timing")
    put_estimate("DstarLevel", "Dstar_level", 1)
    put_estimate("DstarTiming", "Dstar_timing", 1)
    put_estimate("levelPerson", "level_share_person", 0, 100)
    put_estimate("levelDay", "level_share_day", 0, 100)
    for key in ("P_level", "P_timing", "D_level", "D_timing"):
        put_estimate(key.replace("_", ""), key, 3)
    eig = results["eigen"]
    for name in ("person", "day"):
        for q, word in enumerate(("One", "Two", "Three")):
            put(f"{name}PC{word}", eig[f"{name}_eigshare"][q], 0, 100)

    b1 = results["baseline_b1"]
    put("bOneSigmaB", b1["sigma_b2"], 3)
    put("bOneSigmaU", b1["sigma_u2"], 3)
    put("bOneRseven", b1["R7"])
    for name, key in (("bOneRatioB", "B1 sigma_b^2 / P_level"), ("bOneRatioU", "B1 sigma_u^2 / D_level")):
        put(name, b1[key]["estimate"])
        put(name + "Lo", b1[key]["low"])
        put(name + "Hi", b1[key]["high"])
    b2 = results["baseline_b2"]
    put("bTwoShare", b2["pooled PC1 share"], 0, 100)
    put("bTwoCosPerson", b2["cos(pooled PC1, person PC1)"])
    put("bTwoCosDay", b2["cos(pooled PC1, day PC1)"])
    put("traceShare", b2["person share of trace"], 0, 100)

    v1, checks = results["v1"], results["validation"]
    put("rhoObs", v1["rho_obs"], 3)
    put("rhoPred", v1["rho_pred"], 3)
    gap = checks["V1: observed minus predicted split-half correlation"]
    put("rhoGap", gap["estimate"], 3)
    put("rhoGapLo", gap["low"], 3)
    put("rhoGapHi", gap["high"], 3)
    put("RsevenImplied", v1["R7_implied"])
    for word, name in zip(("Pop", "Raw", "Shrink", "Scalar"), PREDICTORS):
        row = checks[f"V2: {name}, observed / expected error"]
        put(f"vTwo{word}", row["estimate"])
        put(f"vTwo{word}Lo", row["low"])
        put(f"vTwo{word}Hi", row["high"])
    h3 = results["hypotheses"]["H3: MSE (iii) / MSE (iv), last day"]
    put("Hthree", h3["estimate"], 3)
    put("HthreeLo", h3["low"], 3)
    put("HthreeHi", h3["high"], 3)
    put("HthreeGain", 1 - h3["estimate"], 0, 100)
    rep = results["replication"]
    for level in ("person", "day", "minute"):
        put(f"vThree{level.capitalize()}", rep[f"{level}_share_mean_diff"], 3)
    put("vThreeCosPerson", rep["person_pc1_cos"], 3)
    put("vThreeCosDay", rep["day_pc1_cos"], 3)

    wk = results["weekend"]
    put("lastWeekendPct", wk["last_day_weekend_share"], 0, 100)
    put("otherWeekendPct", wk["other_days_weekend_share"], 0, 100)
    numbers["nSeven"] = f"{wk['people']:,}"
    for tag, key in (("Wd", "v2_last_weekday"), ("We", "v2_last_weekend")):
        numbers[f"vTwo{tag}N"] = f"{wk[key]['people']:,}"
        for word, ratio in zip(("Pop", "Raw", "Shrink", "Scalar"), wk[key]["ratio"]):
            put(f"vTwo{tag}{word}", ratio)
        put(f"Hthree{tag}", wk[key]["H3"], 3)
    for tag, key in (("Split", "v1_weekend_split"), ("Together", "v1_weekend_together")):
        numbers[f"vOne{tag}N"] = f"{wk[key]['people']:,}"
        put(f"vOne{tag}Gap", wk[key]["gap"], 3)
    for tag, key in (("WW", "lag_weekday_weekday"), ("WE", "lag_weekday_weekend")):
        lag = wk[key]
        for word, index in (("One", 0), ("Six", 5)):
            put(f"lag{tag}{word}", lag["cov"][index], 3)
            put(f"lag{tag}{word}Lo", lag["low"][index], 3)
            put(f"lag{tag}{word}Hi", lag["high"][index], 3)
    put("lagWWDrop", 1 - wk["lag_weekday_weekday"]["cov"][5] / wk["lag_weekday_weekday"]["cov"][0], 0, 100)
    put("lagAllPairs", wk["lag_all_pairs"], 3)

    ext = results["extension"]
    for name, key in (("Rho", "rho_level"), ("RsevenWeek", "R7_week")):
        put(f"ext{name}", ext[key]["estimate"], 2 if name == "Rho" else 3)
        put(f"ext{name}Lo", ext[key]["low"], 2 if name == "Rho" else 3)
        put(f"ext{name}Hi", ext[key]["high"], 2 if name == "Rho" else 3)
    rho_bin = np.asarray(ext["rho_bin"], dtype=float)
    k = int(np.nanargmin(rho_bin))
    put("extRhoMin", rho_bin[k])
    minute = k * (1440 // len(rho_bin))
    numbers["extRhoMinTime"] = f"{minute // 60:02d}:{minute % 60:02d}"
    put("extRhoEvening", float(np.nanmean(rho_bin[(20 * 60) // (1440 // len(rho_bin)):])))
    for tag in ("weekday", "weekend", "all"):
        word = tag.capitalize()
        put(f"extVTwo{word}", ext[f"v2_ratio_{tag}"]["estimate"])
        put(f"extVTwoOld{word}", ext[f"v2_ratio_iii_{tag}"]["estimate"])
        put(f"extGain{word}", 1 - ext[f"error_vs_iii_{tag}"]["estimate"], 1, 100)
    put("extVOneGap", ext["v1_gap"]["estimate"], 3)
    put("extVOneGapLo", ext["v1_gap"]["low"], 3)
    put("extVOneGapHi", ext["v1_gap"]["high"], 3)
    put("extVOneGapSame", ext["v1_gap_no_interaction"]["estimate"], 3)

    rows = {"main analysis": "Main", "S1: waking minutes only": "SOne", "S3: at least 3 valid days": "SThreeDays",
            "S3: 8 h of wake wear per day": "SThreeHours", "S2: 10-minute bins": "STwoTen", "S2: 60-minute bins": "STwoSixty"}
    columns = {"person share": ("Person", 0, 100), "day share": ("Day", 0, 100), "minute share": ("Minute", 0, 100),
               "H1: mean R1, 08-20": ("Hone", 2, 1), "R7 daily mean (24 h)": ("Rseven", 2, 1), "R7 mean of 08-20": ("RsevenWake", 2, 1),
               "D* daily mean": ("Dstar", 1, 1), "level share of person variance": ("Level", 0, 100)}
    for row_name, prefix in rows.items():
        row = results["sensitivity"][row_name]
        numbers[f"sens{prefix}N"] = f"{int(row['participants']):,}"
        numbers[f"sens{prefix}Days"] = f"{int(row['days']):,}"
        for column, (suffix, digits, scale) in columns.items():
            put(f"sens{prefix}{suffix}", row[column], digits, scale)
    return numbers


def save_json(value, path: Path) -> None:
    """Write a nested result to a JSON file."""
    path.write_text(json.dumps(to_jsonable(value), indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "download":
        download_cdc(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "build":
        build_minute_matrices(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == "fetch":
        fetch_data(Path(sys.argv[2]))
    else:
        raise SystemExit("usage: python -I code/m8_mims.py fetch DATA_DIR | download RAW_DIR | build RAW_DIR PROCESSED_DIR")
