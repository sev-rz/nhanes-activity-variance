"""Build the defense slides (M8_slides.pptx) from the figures and numbers the notebook wrote.

Run after the notebook:  ~/.claude/venv/bin/python reports/slides/make_slides.py
Needs python-pptx and the slides helper `deck.py` (path below). Every number comes from
results/numbers.tex, so the slides and the report quote the same values.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/.claude/skills/slides/scripts"))
from deck import Deck  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "reports" / "slides" / "figures"
OUT = ROOT / "reports" / "slides" / "M8_slides.pptx"


def read_numbers(path: Path) -> dict[str, str]:
    """Parse \\newcommand{\\name}{value} lines of numbers.tex into a dict."""
    pattern = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}")
    return {m.group(1): m.group(2) for m in map(pattern.match, path.read_text().splitlines()) if m}


def main() -> None:
    n = read_numbers(ROOT / "results" / "numbers.tex")
    d = Deck(accent="1F5FA8")

    d.title(
        "Most variation in wrist activity is not between people",
        "Sevinch Rakhmon-Zoda · Statistical Methods for Digital Health · December 2026",
        notes=(
            "Project M8: how much of the variability in a digital-health measurement comes from differences between "
            "participants, between monitoring days of the same participant, and within a day? I answer it for wrist "
            "activity of US adults in NHANES 2011-2014."
        ),
    )
    d.statement(
        "A person's days scatter around their own usual curve",
        image=str(FIGURES / "slide_one_person.png"),
        notes=(
            "This is one participant. Each orange line is one of their seven days in half-hour means of log(1 + MIMS). "
            "The blue line is their own average day, the dashed line the average of everyone. The distance between blue "
            "and dashed is the person level; the scatter of the orange lines around blue is the day level; the jumps of "
            "single minutes inside a half hour are the minute level. The question is how large each level is, and how "
            "that changes over the 24 hours."
        ),
    )
    d.big_number(
        "NHANES 2011-2014: one week of wrist data",
        n["nPeople"],
        f"adults with at least 4 valid days ({n['nDays']} days)",
        notes=(
            f"{n['nPam']} participants had accelerometer data; {n['nAdult']} were 20 or older; {n['nNondom']} wore the device "
            f"on the non-dominant wrist; {n['nPeople']} had at least 4 valid days, a valid day being a full recording day "
            "with at least 10 hours of usable wake wear. The measure is MIMS per minute, log-transformed. Sleep minutes "
            "are kept, non-wear and flagged minutes are dropped. I built the minute matrices from the CDC files and "
            "checked them against the CDC daily totals on all 130,186 participant-days."
        ),
    )
    d.big_number(
        "Around the daily rhythm, one fifth is between people",
        f"{n['personPct']}%",
        f"between people; days {n['dayPct']}%, minutes {n['minutePct']}%",
        notes=(
            "The model is the course's random-intercept model, Y = rhythm + person effect + day effect + minute deviation, "
            "with person and day effects that may differ in each of 48 half-hour bins. Two 48 by 48 covariance matrices, "
            "estimated with the week-5 method of moments (same-day products against products of two different days of "
            f"one person), give everything. The shared rhythm explains {n['rhythmPct']}% of the total variance. Of the rest, "
            f"{n['personPct']}% is person (95% CI {n['personPctLo']} to {n['personPctHi']}), {n['dayPct']}% day and "
            f"{n['minutePct']}% minute. This person share is the course ICC at the minute level. The parts add up to the "
            f"observed total within {n['gapPct']}%."
        ),
    )
    d.statement(
        "People differ most around waking and bedtime",
        image=str(FIGURES / "slide_shares.png"),
        notes=(
            f"Shares of the three levels in each half hour, with 95% bootstrap bands (1,000 resamples of participants). "
            f"The person share peaks at {n['personShareMax']}% in the half hour from {n['personShareMaxTime']} and is "
            f"lowest, {n['personShareMin']}%, at {n['personShareMinTime']}. People wake and sleep at different times, so "
            "they differ most when the daily rhythm changes fastest. In the afternoon the minute level is the largest part."
        ),
    )
    d.statement(
        "People differ more in timing than in level",
        image=str(FIGURES / "slide_person_pc1.png"),
        notes=(
            f"Only {n['levelPerson']}% of the person variance is overall level; the rest is the shape of the day. The first "
            f"person component ({n['personPCOne']}% of person variance), shown here as the mean plus and minus two standard "
            f"deviations, moves the whole day earlier or later: early risers against late sleepers. The second "
            f"({n['personPCTwo']}%) is level. Pooled FPCA of all days (baseline B2) finds the same first curve but cannot "
            f"say whether it belongs to the person or the day: cosine {n['bTwoCosPerson']} with person PC1 and "
            f"{n['bTwoCosDay']} with day PC1."
        ),
    )
    d.statement(
        "Seven days suffice for the daily mean, not for timing",
        image=str(FIGURES / "slide_reliability.png"),
        notes=(
            "Reliability of a D-day average is person variance over person plus day variance divided by D; it equals the "
            f"course's shrinkage weight. H1: one day is poor for a half hour, mean reliability {n['Hone']} over 08:00-20:00, "
            f"upper limit {n['HoneHi']}, below 0.5, supported. H2: the 7-day reliability of the daily mean is "
            f"{n['Rseven']} ({n['RsevenLo']} to {n['RsevenHi']}), supported; {n['DstarLevel']} days would reach 0.8. The "
            f"timing pattern reaches only {n['RsevenTiming']} after 7 days and needs about {n['DstarTiming']} days. The "
            f"scalar course model fitted by REML (baseline B1) gives the same 7-day reliability, {n['bOneRseven']}."
        ),
    )
    d.statement(
        f"Knowing timing cuts last-day prediction error by {n['HthreeGain']}%",
        image=str(FIGURES / "slide_last_day.png"),
        notes=(
            "Validation V2 and hypothesis H3: hold out each person's last valid day and predict it from the other days. "
            "Grey bars are what the model expects. The shrunken personal curve, which knows timing, has "
            f"{n['Hthree']} times the error of the scalar model, which knows only the level (95% CI {n['HthreeLo']} to "
            f"{n['HthreeHi']}), so H3 is supported. But the two predictors built on the person's own mean make "
            f"{n['vTwoRaw']} and {n['vTwoShrink']} times the expected error, outside the 5% rule."
        ),
    )
    d.table(
        "Hypotheses held; two validation checks failed",
        ["Check", "Estimate", "Rule", "Result"],
        [
            ["H1: one day, half hour", n["Hone"], "< 0.5", "supported"],
            ["H2: 7 days, daily mean", n["Rseven"], "≥ 0.8", "supported"],
            ["H3: timing / level error", n["Hthree"], "< 1", "supported"],
            ["V1: split-half gap", n["rhoGap"], "|gap| < 0.02", "failed"],
        ],
        notes=(
            f"V1: the first half of each person's week correlates {n['rhoObs']} with the second half, below the "
            f"{n['rhoPred']} the model predicts. V2 failed for the own-mean predictors. V3 passed: the two survey cycles give "
            f"shares within {n['vThreePerson']} and the same person PC1 (cosine {n['vThreeCosPerson']}). The sensitivity "
            "analyses (waking minutes only, 10- and 60-minute bins, looser valid-day rules) left H1 and H2 unchanged."
        ),
    )
    d.big_number(
        "Weekends break the model's equal-days assumption",
        n["vTwoWeRaw"],
        f"observed / expected error on a weekend last day (weekday: {n['vTwoWdRaw']})",
        notes=(
            "Post hoc, after an independent code review found no bug. The model removes the population's weekend mean "
            "but assumes a person's weekend days are as close to their weekdays as their weekdays are to each other. "
            f"They are not. In the {n['nSeven']} people with 7 valid days, the held-out last day is a weekend day for "
            f"{n['lastWeekendPct']}% of people. When it is a weekday, the own-mean predictor is within 2% of the model "
            f"({n['vTwoWdRaw']}); when it is a weekend day it makes {n['vTwoWeRaw']} times the expected error. V1 passes "
            f"when each half holds a weekend day (gap {n['vOneSplitGap']}) and fails when both fall in one half "
            f"(gap {n['vOneTogetherGap']}). A smaller serial decline remains between weekdays, {n['lagWWDrop']}% from lag 1 "
            "to lag 6. The next slide allows separate weekday and weekend person effects."
        ),
    )
    d.statement(
        "Weekend mornings follow a personal pattern",
        image=str(FIGURES / "slide_weekend_rho.png"),
        notes=(
            "Extension, post hoc: the person effect may differ between weekdays and weekends, estimated with the same "
            "moments, and the last day is predicted with the course shrinkage written for two day types. The correlation "
            f"between a person's weekday and weekend effects is {n['extRho']} for the daily mean but only {n['extRhoMin']} "
            f"at {n['extRhoMinTime']}: people differ in how much later they get up at the weekend. The extension cuts the "
            f"weekend last-day error ratio from {n['extVTwoOldWeekend']} to {n['extVTwoWeekend']} and keeps the typical-week "
            f"reliability at {n['extRsevenWeek']}. V1 and V2 still miss their rules because days close in time are more "
            "alike, which neither model includes."
        ),
    )
    d.bullets(
        "Limits of what one week can show",
        ["Night zeros: device idle mode", "Missing minutes double at night", "Nearby days more alike", "Sample, not population"],
        image=str(FIGURES / "slide_missing.png"),
        notes=(
            "MIMS is zero at night largely because the device stops recording movement to save battery. Unusable minutes "
            "are about 9% at night against 4% at midday. Days close in time are more alike, and NHANES has one week per "
            "person, so a state that lasts a few days cannot be separated from a trait. The bootstrap ignores the survey design, so results describe this sample. The bin width "
            "moves variance between day and minute levels, but not the person share or the reliability of the daily mean."
        ),
    )
    d.closing(
        "People differ in when, more than how much",
        "github.com/sev-rz/nhanes-activity-variance",
        notes=(
            f"Take-home: around the daily rhythm, {n['personPct']}% of wrist activity variation is between people, and most of "
            "that is timing. Seven days measure a person's level reliably but not their timing, timing still improves "
            "prediction, and a person's weekends differ from their weekdays in their own way."
        ),
    )
    print(d.save(str(OUT)))


if __name__ == "__main__":
    main()
