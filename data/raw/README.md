# Raw data (not committed)

The ten CDC files of NHANES 2011-2012 (suffix G) and 2013-2014 (suffix H), 17.5 GB in total. Download them with

```bash
uv run python -I code/m8_mims.py download data/raw
```

| File | Content | Source |
|---|---|---|
| `PAXMIN_G.xpt`, `PAXMIN_H.xpt` | Physical activity monitor, one row per minute: MIMS (`PAXMTSM`), predicted wear status (`PAXPREDM`), quality flags (`PAXQFM`) | `https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/` |
| `PAXDAY_*.xpt` | Daily summaries and the clock start of each day | `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{2011,2013}/DataFiles/` |
| `PAXHD_*.xpt` | Device header, including the wrist (`PAXHAND`) | same |
| `DEMO_*.xpt` | Age, sex, survey cycle | same |
| `BMX_*.xpt` | Body mass index | same |

NHANES data are public domain (U.S. National Center for Health Statistics). SHA-256 of the files used for the report, downloaded on 2026-12-07:

```
4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3  BMX_G.xpt
fd5e9fc6e6aab0a4aee6e699f51497bbc9b62101f7f43aee924c473e38fd9442  BMX_H.xpt
eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d  DEMO_G.xpt
f8f0cbb3085a323d4cde22349b164878fea1e64dbc404e65b5815c7816b547d7  DEMO_H.xpt
2c2ffafe0896de13658233576661eaf6addc81109aee2b28b2018b940e752079  PAXDAY_G.xpt
a2938ac350d077091207de706c848461e282984747c83c1f07070f9a04a849f6  PAXDAY_H.xpt
3b439c38e389c41245202301a33f14dd0942803449202f9c2514d10cb27390be  PAXHD_G.xpt
4a2d7b6a2f0b038ceaaf718bbb65ffeea62a31d1543b2b657458bc6b5127f7f9  PAXHD_H.xpt
756324e202660e2c028f9f99a83e498333ac36b0364d3e0f5601b54daef213ee  PAXMIN_G.xpt
4b1aec371ebfca456ff2d386bc21444ddcb9ac06fdc8f13c3ed8589413d053bd  PAXMIN_H.xpt
```
