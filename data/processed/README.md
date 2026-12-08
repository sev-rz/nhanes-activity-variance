# Processed data (not committed)

Three minute matrices built from `data/raw/` by

```bash
uv run python -I code/m8_mims.py build data/raw data/processed     # about 40 minutes
```

or downloaded ready-made from the GitHub release of this repository (276 MB):

```bash
uv run python -I code/m8_mims.py fetch data/processed
```

Each file has one row per participant-day (130,186 rows, 14,693 participants) with `SEQN`, `PAXDAYM` (recording day 1-9), `PAXDAYWM` (1 Sunday to 7 Saturday) and `min_0001` to `min_1440` by clock minute (`min_0001` is 00:00-00:01). Cells outside the recording are empty.

| File | Values |
|---|---|
| `nhanes_1440_PAXMTSM.csv.xz` | MIMS; -0.01 where NHANES could not compute it |
| `nhanes_1440_PAXPREDM.csv.xz` | Wear status: 1 wake, 2 sleep, 3 non-wear, 4 unknown |
| `nhanes_1440_PAXQFM.csv.xz` | Number of quality flags (0 is a clean minute) |

The build was checked against the CDC daily file `PAXDAY` on every participant-day: identical keys, wear-status counts equal to `PAXWWMD`, `PAXSWMD`, `PAXNWMD`, `PAXUMD`, and MIMS sums equal to `PAXMTSD`. SHA-256:

```
a9bb8dc44cc43493ae812d2e87f73966861a54f60450118cbaca52113aa465b9  nhanes_1440_PAXMTSM.csv.xz
993f9664f7f36e3ff0ee0f240d47555f21f8cb8d5dff71694004a76c5224504d  nhanes_1440_PAXPREDM.csv.xz
77d9fd1a11a9eba676110d5bc4e0b506880c14736271291ab0fb177e2683890c  nhanes_1440_PAXQFM.csv.xz
```
