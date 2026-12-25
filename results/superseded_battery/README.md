# Superseded: round-2 runs made on battery power

These runs (2026-12-24 23:57 to 2026-12-25 00:57 PKT) were made while the laptop
ran on battery. It drained to about 1% and hibernated at 00:57 in the middle of
an open-loop run. Round 3 of the repeats showed machine-wide stalls (all
processes dropping CPU at once, thousands of upstream timeouts) that we could
not explain from the data and that may come from the low battery.

All of round 2 was rerun on AC power with a guard that refuses to start a run
on battery. The numbers in README.md and docs/STUDY.md come from the AC runs.
These files are kept as they were for transparency; do not quote them.
Raw per-request files of these runs were deleted to keep the repository small; summaries and report.json remain.
