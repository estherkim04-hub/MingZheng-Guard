"""E4 Core Ablations for budgeted risk-aware information acquisition (pi_voi).

Pure CPU, 5 seeds x 100 episodes on unseen rules (B=2.0, lam=1.0 unless ablated):
- full_voi       : pi_voi with EVOI, rho discount, ask+check, lam=1.0
- minus_evoi     : random valid action instead of EVOI scoring
- minus_rho      : treats ask reliability as 1.0 (ignores patient 'unknown' rate)
- minus_check    : ask-only (removes reliable record/lab check action)
- minus_ask_cost : lam=0.0 (ignores interruption cost)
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
from env.simulator import COST_ASK, COST_CHECK, Episode, execute_action, generate_episodes
from policies.baselines import _finalize_decision, _residual_risk, _rule_prob, _rule_severity_weight

SEEDS = [42, 123, 2026, 7, 999]


def run_ablation_ep(
    variant: str,
    rules: List[dict],
    ep: Episode,
    budget: float = 2.0,
    seed: int = 42,
) -> Decision:
    rng = random.Random(seed)
    belief = dict(ep.belief)
    asked = set()
    actions: List[dict] = []
    spent = 0.0
    lam = 0.0 if variant == "minus_ask_cost" else 1.0
    concept_map: Dict[str, Tuple[dict, dict]] = {
        c["cid"]: (r, c) for r in rules for c in r.get("concepts", [])
    }

    while spent < budget:
        candidates = [
            (cid, r, c)
            for cid, (r, c) in concept_map.items()
            if cid not in asked and 0.02 < belief.get(cid, 0.0) < 0.98
        ]
        if not candidates:
            break

        chosen = None
        if variant == "minus_evoi":
            # Random feasible action (ask or check)
            cid, r, c = rng.choice(candidates)
            act = "ask" if (spent + COST_ASK <= budget and rng.random() < 0.5) else "check"
            cost = COST_ASK if act == "ask" else COST_CHECK
            if spent + cost > budget:
                if spent + COST_CHECK <= budget:
                    act, cost = "check", COST_CHECK
                else:
                    break
            chosen = (act, cid, c, 0.0)
        else:
            allowed_acts = [("ask", COST_ASK)] if variant == "minus_check" else [("ask", COST_ASK), ("check", COST_CHECK)]
            base_risk = _residual_risk(rules, belief)
            best_score = 0.0 if lam > 0 else -1e9
            for cid, r, c in candidates:
                p_c = belief[cid]
                for act, cost in allowed_acts:
                    if spent + cost > budget:
                        continue
                    rel = 1.0 if (act == "check" or variant == "minus_rho") else float(c.get("rho", 0.7))
                    b1 = dict(belief); b1[cid] = 0.99
                    b0 = dict(belief); b0[cid] = 0.01
                    delta_r = base_risk - (p_c * _residual_risk(rules, b1) + (1 - p_c) * _residual_risk(rules, b0))
                    rule_p = _rule_prob(r, belief)
                    info_gain = _rule_severity_weight(r) * max(
                        delta_r / max(base_risk, 1.0),
                        4.0 * p_c * (1 - p_c) * max(rule_p, 0.15),
                    )
                    evoi = rel * info_gain - lam * cost
                    if evoi > best_score:
                        best_score = evoi
                        chosen = (act, cid, c, round(evoi, 4))
            if chosen is None:
                break

        act, cid, cmeta, evoi_val = chosen
        obs, cost = execute_action(ep, act, cid, cmeta, rng)
        asked.add(cid)
        spent += cost
        if obs is not None:
            belief[cid] = 0.99 if obs == 1 else 0.01
        actions.append({
            "action": act,
            "target": cid,
            "cost": cost,
            "answer": "unknown" if obs is None else str(obs),
            "evoi": evoi_val,
        })

    return _finalize_decision(rules, belief, actions, spent, defer_threshold=None, overconfidence_temp=1.0)


def main() -> None:
    all_rules = json.loads((HERE / "rules" / "rules_concepts.json").read_text(encoding="utf-8"))["rules"]
    unseen_rules = [r for r in all_rules if not r.get("seen", True)]
    eps_by_seed = [(s, generate_episodes(unseen_rules, n=100, seed=s, prefix="E4")) for s in SEEDS]

    variants = ["full_voi", "minus_evoi", "minus_rho", "minus_check", "minus_ask_cost"]
    out: Dict[str, dict] = {"meta": {"unseen_rules": len(unseen_rules), "seeds": SEEDS, "n_per_seed": 100}, "ablations": {}}
    for v in variants:
        rows = []
        for s, eps in eps_by_seed:
            for i, ep in enumerate(eps):
                dec = run_ablation_ep(v, unseen_rules, ep, budget=2.0, seed=s + i)
                # Always score with true clinical lam=1.0 for apples-to-apples comparison
                rows.append(score_case(unseen_rules, ep.truth, dec, lam=1.0))
        out["ablations"][v] = summarize_results(rows)

    out_path = HERE / "results" / "e4_ablations.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["ablations"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
