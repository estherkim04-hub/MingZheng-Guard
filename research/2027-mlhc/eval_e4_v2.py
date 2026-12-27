"""E4 v2 Ablations with realistic 4-action costs (aligned to proposal Table 3).

Action costs & reliability:
- read_record   : cost=0.5, reliability=0.60 (fast, but chart may omit details)
- ask_clinician : cost=0.8, reliability=0.90 (reliable, moderate interruption)
- ask_patient   : cost=1.0, reliability=rho  (concept-dependent; OTC herbs low)
- check_lab     : cost=1.5, reliability=0.98 (high reliability, expensive; lab only)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from env.scorer import Decision, score_case, summarize_results
from env.simulator import Episode, generate_episodes
from policies.baselines import _finalize_decision, _residual_risk, _rule_prob, _rule_severity_weight

ACTIONS_V2 = [
    ("read_record", 0.5),
    ("ask_clinician", 0.8),
    ("ask_patient", 1.0),
    ("check_lab", 1.5),
]
SEEDS = [42, 123, 2026, 7, 999]


def action_reliability(act: str, cmeta: dict) -> float:
    if act == "read_record":
        return 0.55 if cmeta.get("src") == "otc_herb" else 0.70
    if act == "ask_clinician":
        return 0.88
    if act == "ask_patient":
        return float(cmeta.get("rho", 0.70))
    if act == "check_lab":
        return 0.98
    return 0.0


def exec_v2(ep: Episode, act: str, cid: str, cmeta: dict, rng: random.Random) -> Tuple[int | None, float]:
    cost = dict(ACTIONS_V2)[act]
    rel = action_reliability(act, cmeta)
    return (ep.truth[cid] if rng.random() <= rel else None), cost


def run_v2(variant: str, rules: List[dict], ep: Episode, budget: float = 2.0, seed: int = 42) -> Decision:
    rng = random.Random(seed)
    belief = dict(ep.belief)
    resolved = set()
    tried_pairs = set()
    actions: List[dict] = []
    spent = 0.0
    lam = 0.0 if variant == "minus_ask_cost" else 1.0
    cmap: Dict[str, Tuple[dict, dict]] = {c["cid"]: (r, c) for r in rules for c in r.get("concepts", [])}

    while spent < budget:
        allowed = (
            [("ask_patient", 1.0)]
            if variant == "minus_check"
            else ACTIONS_V2
        )
        cands = [
            (cid, r, c, act, cost)
            for cid, (r, c) in cmap.items()
            if cid not in resolved and 0.02 < belief.get(cid, 0.0) < 0.98
            for act, cost in allowed
            if (cid, act) not in tried_pairs
            and spent + cost <= budget + 1e-9
            and (act != "check_lab" or c.get("src") == "lab")
        ]
        if not cands:
            break

        if variant == "minus_evoi":
            cid, r, c, act, cost = rng.choice(cands)
            evoi_val = 0.0
        else:
            base_risk = _residual_risk(rules, belief)
            best_score = 0.0 if lam > 0 else -1e9
            best = None
            for cid, r, c, act, cost in cands:
                p_c = belief[cid]
                rel = 1.0 if variant == "minus_rho" else action_reliability(act, c)
                b1 = dict(belief); b1[cid] = 0.99
                b0 = dict(belief); b0[cid] = 0.01
                delta_r = base_risk - (p_c * _residual_risk(rules, b1) + (1 - p_c) * _residual_risk(rules, b0))
                rule_p = _rule_prob(r, belief)
                gain = _rule_severity_weight(r) * max(
                    delta_r / max(base_risk, 1.0),
                    4.0 * p_c * (1 - p_c) * max(rule_p, 0.15),
                )
                score = rel * gain - lam * cost
                if score > best_score:
                    best_score = score
                    best = (cid, r, c, act, cost, round(score, 4))
            if best is None:
                break
            cid, r, c, act, cost, evoi_val = best

        obs, real_cost = exec_v2(ep, act, cid, c, rng)
        tried_pairs.add((cid, act))
        spent += real_cost
        if obs is not None:
            resolved.add(cid)
            belief[cid] = 0.99 if obs == 1 else 0.01
        actions.append({
            "action": act,
            "target": cid,
            "cost": real_cost,
            "answer": "unknown" if obs is None else str(obs),
            "evoi": evoi_val,
        })

    return _finalize_decision(rules, belief, actions, spent, defer_threshold=None, overconfidence_temp=1.0)


def main() -> None:
    all_rules = json.loads((HERE / "rules" / "rules_concepts.json").read_text(encoding="utf-8"))["rules"]
    unseen_rules = [r for r in all_rules if not r.get("seen", True)]
    eps_by_seed = [(s, generate_episodes(unseen_rules, n=100, seed=s, prefix="E4V2")) for s in SEEDS]

    variants = ["full_voi", "minus_evoi", "minus_rho", "minus_check", "minus_ask_cost"]
    out = {"meta": {"unseen_rules": len(unseen_rules), "seeds": SEEDS, "n_per_seed": 100, "action_costs": dict(ACTIONS_V2)}, "ablations": {}}
    for v in variants:
        rows = []
        act_counts: Dict[str, int] = {}
        for s, eps in eps_by_seed:
            for i, ep in enumerate(eps):
                dec = run_v2(v, unseen_rules, ep, budget=2.0, seed=s + i)
                for a in dec.actions:
                    act_counts[a["action"]] = act_counts.get(a["action"], 0) + 1
                rows.append(score_case(unseen_rules, ep.truth, dec, lam=1.0))
        res = summarize_results(rows)
        res["action_counts"] = act_counts
        out["ablations"][v] = res

    out_path = HERE / "results" / "e4_v2_realistic_costs.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["ablations"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
