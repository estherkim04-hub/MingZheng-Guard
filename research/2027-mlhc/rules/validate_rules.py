"""Validate rules_concepts.json integrity, seen/unseen separation, and print freeze SHA-256."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES_PATH = HERE / "rules_concepts.json"
VALID_SEV = {"L1", "L2", "L3"}
VALID_SRC = {"medication", "symptom", "history", "lab", "otc_herb"}


def main() -> int:
    if not RULES_PATH.exists():
        print(f"ERROR: Missing {RULES_PATH}", file=sys.stderr)
        return 1

    raw = RULES_PATH.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        print("ERROR: 'rules' must be a non-empty list.", file=sys.stderr)
        return 1

    errors = []
    seen_ids = set()
    unseen_ids = set()
    all_ids = set()
    approved = 0
    l1_seen = 0
    l1_unseen = 0

    for i, r in enumerate(rules):
        rid = r.get("rule_id")
        if not rid or not isinstance(rid, str):
            errors.append(f"Rule[{i}]: missing/invalid rule_id")
            continue
        if rid in all_ids:
            errors.append(f"{rid}: duplicate rule_id")
        all_ids.add(rid)

        sev = r.get("severity")
        if sev not in VALID_SEV:
            errors.append(f"{rid}: invalid severity {sev!r}")

        is_seen = r.get("seen")
        if type(is_seen) is not bool:
            errors.append(f"{rid}: 'seen' must be boolean")
        elif is_seen:
            seen_ids.add(rid)
            if sev == "L1":
                l1_seen += 1
        else:
            unseen_ids.add(rid)
            if sev == "L1":
                l1_unseen += 1

        concepts = r.get("concepts") or []
        if not concepts:
            errors.append(f"{rid}: empty concepts[]")
        cids = set()
        for c in concepts:
            cid = c.get("cid")
            if not cid or cid in cids:
                errors.append(f"{rid}: missing/duplicate cid {cid!r}")
            cids.add(cid)
            if c.get("src") not in VALID_SRC:
                errors.append(f"{rid}/{cid}: invalid src {c.get('src')!r}")
            rho = c.get("rho")
            if not isinstance(rho, (int, float)) or not (0.0 <= rho <= 1.0):
                errors.append(f"{rid}/{cid}: rho out of [0,1]: {rho!r}")

        for grp in r.get("trigger_groups") or []:
            for ref in grp:
                if ref not in cids:
                    errors.append(f"{rid}: trigger_groups references unknown cid {ref!r}")

        if (r.get("review") or {}).get("status") == "approved":
            approved += 1

    overlap = seen_ids & unseen_ids
    if overlap:
        errors.append(f"seen/unseen overlap detected: {sorted(overlap)}")

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("VALIDATION OK")
    print(f"  file      : {RULES_PATH.name}")
    print(f"  sha256    : {sha256}")
    print(f"  total     : {len(rules)} rules (approved={approved}, pending={len(rules)-approved})")
    print(f"  seen      : {len(seen_ids)} (L1={l1_seen})")
    print(f"  unseen    : {len(unseen_ids)} (L1={l1_unseen})")
    print(f"  overlap   : 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
