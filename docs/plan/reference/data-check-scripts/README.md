# Data check (Dec 15 2026)
Rerun from this folder:
    python3 -I scripts/parse_blocks.py raw out      # raw/ holds read-only copies of the 31 V2 workbooks
    python3 -I scripts/count_rules.py out/cells.csv # counts under each rule -> out/counts.txt
    python3 -I scripts/compare_copies.py out/cells.csv
    python3 -I scripts/captopril_matrix.py out/cells.csv
    python3 -I scripts/continuity.py out/cells.csv
    python3 -I scripts/captopril_test.py out/cells.csv
    python3 -I scripts/tiers.py
    python3 -I scripts/station_zero_share.py
A cell = one station row in one month block (every block lists 47 stations), counted whatever it holds.
    python3 -I scripts/surge.py
- scripts/appendix_window.py: Appendix A and Ch3 figures under the chosen rule (out/appendix_window.txt)
- scripts/label_rules.py, label_rules_persistence.py: compare demand-level labeling rules (Dec 17) -> out/label_rules*.txt
- scripts/demand_levels.py: demand levels under the ratio rule Yash chose Dec 17 (surge > 1.5 x, below usual < 0.7 x the median (rounded Dec 17; was 0.67) of the previous 12 months, needs 6 supplied months); every Ch3 label figure -> out/demand_levels.txt
