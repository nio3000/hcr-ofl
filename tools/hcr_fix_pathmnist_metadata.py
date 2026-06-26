from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXES = [
    (
        ROOT / "outputs/hcr_main_protocol_pathmnist_labelskew.csv",
        ROOT / "outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv",
    ),
    (
        ROOT / "outputs/hcr_main_protocol_pathmnist_quantityskew.csv",
        ROOT / "outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv",
    ),
]
FIELD = "hcr_residual_reliability_mode"
FROM_VALUE = "oracle_l2_o4_unweighted"
TO_VALUE = "disabled_main_protocol"


def fix_file(src: Path, dst: Path) -> tuple[int, int]:
    with src.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])

    if FIELD not in fields:
        fields.append(FIELD)

    changed = 0
    for row in rows:
        if row.get(FIELD, "") == FROM_VALUE:
            row[FIELD] = TO_VALUE
            changed += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), changed


def main() -> None:
    for src, dst in FIXES:
        total, changed = fix_file(src, dst)
        print(f"{src.name} -> {dst.name}: rows={total}, changed={changed}")


if __name__ == "__main__":
    main()
