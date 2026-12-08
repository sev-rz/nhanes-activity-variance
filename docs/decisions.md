# Decision log

Every choice that changes a result, with its date and reason. The full account, with figures and the experiments behind each choice, is the report guide `reports/pdf/M8_report_guide.pdf`.

## Question and scope

- 2026-12-07: topic M8 of the course guide (participant, day and within-day variation), on NHANES 2011-2014 wrist accelerometry, in Python. The course guide (section 4.3) gives the model `Y_ijt = f(X_ij, t) + b_i + u_ij + e_ijt` and the ICC, so the project extends that model instead of introducing a new one.
- 2026-12-07: week 5 methods (random effects, FPCA, multilevel FPCA) are the method base, at the student's request.
- 2026-12-08: scenario A+B chosen over A alone and A+C (scores 8.4, 7.7 and 7.7 out of 10 with "easy to defend" weighted 1.5 times; plan section 13). A is the time-of-day decomposition; B reads the same two covariance matrices for the level-timing split and the shapes, so it adds results without a second model.

## Data

- 2026-12-07: the instructor's step-count file (`nhanes_1440_adeptsteps.csv.xz`) is truncated (an `EOFError` after 101,407 rows) and has no wear flags. Steps are also zero in 82.6% of waking minutes (in 132 participants), which leaves no within-day variation to decompose. MIMS from the CDC minute files is zero in 2.9% of waking minutes. Decision: use MIMS.
- 2026-12-07: CDC `PAXMIN_G` and `PAXMIN_H` were converted to one row per participant-day and clock minute and checked against `PAXDAY` on all 130,186 participant-days (keys, wear counts, MIMS sums).
- 2026-12-08: outcome `Y = log(1 + MIMS)`, because MIMS is right-skewed and the log makes person and day effects closer to additive.
- 2026-12-08 (D1): adults aged 20+, because the question is about adults and children have a different daily structure.
- 2026-12-08: device on the non-dominant wrist only (the NHANES protocol); 108 adults with the device on the dominant or an unknown wrist are excluded.
- 2026-12-08: a valid day is a full recording day (days 2-8) with at least 10 hours of usable wake wear; a participant needs at least 4 valid days. These are the rules of paper 1 and of the instructor's own papers. S3 relaxes both.
- 2026-12-08 (D3): sleep minutes are kept, so the curves cover 24 hours. S1 removes them.
- 2026-12-08: a minute is missing when the CDC classes it as non-wear or unknown, when it carries a quality flag, or when MIMS could not be computed.

## Model and estimation

- 2026-12-08 (D2): 30-minute bins (48 per day). The bin gives the minute level its repeated measurements; 30 minutes is the instructor's recommended smoothing window (`nhanes_end_pa/code.R`) and the bin of paper 2. A bin mean needs at least half of its minutes. S2 repeats the analysis with 10- and 60-minute bins.
- 2026-12-08: covariances by the method of moments of Di et al. (2009, week 5 slides), averaged within each participant first, so that each participant counts once. Pooling all products would weight people by their number of days; in a review simulation it was biased (ratio 0.893).
- 2026-12-08: minute variance `sum SS / sum n` (divisor n, not n - 1), so that the variance identity adds up exactly; the n - 1 version broke it by 1.47% in the review simulation.
- 2026-12-08: no REML fit of the full 48-bin model, because moment estimators and REML mixed in one table do not add up; REML is used only for the scalar baseline B1.

## Hypotheses (fixed before any variance component was estimated)

- H1: one day is a poor measure of a person's usual half-hour activity in waking hours (upper 95% limit of the mean R1 over 08:00-20:00 below 0.5).
- H2: seven days are enough for a person's daily mean (lower 95% limit of R7 at least 0.8).
- H3: knowing a person's timing pattern predicts their last day better than knowing only their level (upper 95% limit of MSE(iii) / MSE(iv) below 1).
- Dropped after review: a morning-against-afternoon difference in the person share (it mostly measures wake time, and with about 8,000 people any difference is significant); a rule on the order of FPCA components (the order can swap between bootstrap samples).

## Validation and uncertainty

- V1 compares the first half of each person's days with the second half in date order, because a random split has the model's prediction as its expected value and cannot fail.
- V2 holds out each person's last valid day, not a random day, for the same reason. Its 5% rule is on the error summed over bins: applied to each of 48 bins it failed by chance in up to 67% of simulations where the model was true.
- V3 has a rule for person PC1 only; PC2 failed by chance in 20-30% of simulations when its eigenvalue was close to PC3's.
- B1 is fitted to each day's mean of the residual bin means, not to raw daily means: on real wear patterns, raw means inflated the day variance by 22.3% because non-wear is more common at night.
- Intervals: 1,000 bootstrap resamples of participants, the same resamples for every quantity (seed 20261208). The bootstrap ignores the NHANES sampling design, so the intervals describe the analysed sample.

## Execution

- 2026-12-08: the student approved the plan and asked to run the recommended decisions D1-D6 without waiting for the instructor's reply (D7). The plan summary should still go to the instructor.
- 2026-12-08: everything runs on a laptop (Apple M5, 10 cores, 16 GB); no cluster or GPU. One REML fit takes about 2 s, so the 1,000 B1 refits run in parallel on 8 processes.
- 2026-12-08: the processed minute matrices (276 MB) are attached to the GitHub release, because they exceed GitHub's 100 MB file limit; `code/m8_mims.py fetch` downloads and checks them.

## After the analysis

- 2026-12-08: V1 and V2 failed their pre-set rules. A first post-hoc explanation (serial dependence between days, with a 7-day reliability of 0.77 for what persists six days apart) was wrong. An independent code review found no code error, but it showed that the 0.77 mixed people with 4-7 valid days, whose variance components differ by up to a factor of two (0.82 within the 7-day people). It also showed that the failures follow the weekend. The post-hoc diagnostic was replaced by `weekend_diagnostics`, which uses only the participants with 7 valid days and splits V2 by the type of the held-out day and V1 by the placement of the weekend. The report states the failures and this explanation as post hoc.
- 2026-12-08: the bootstrap now recomputes the minute weights of the variance identity in each resample (the review noted that fixed weights make the intervals of the shares slightly too narrow).
- 2026-12-08: the slides could not be rendered on this laptop (no PowerPoint or LibreOffice; Keynote did not respond to automation), so `reports/slides/M8_slides.pptx` was not checked visually.
- 2026-12-08: the student approved a post-hoc extension with separate weekday and weekend person effects (`type_moments`, `weekend_extension`). Before use it was checked on simulated data with a known weekday-weekend correlation of 0.6: the estimate was 0.58-0.59 and V1/V2 were on target, while the one-effect model failed V1 as in the real data. Daily-level quantities of the extension are computed from residual daily means, the scale that V1 correlates. Result: correlation 0.88 (0.61 in the early morning); weekend last-day error ratio 1.26 -> 1.06; typical-week reliability 0.913; V1 and V2 still miss their rules because of serial dependence.
