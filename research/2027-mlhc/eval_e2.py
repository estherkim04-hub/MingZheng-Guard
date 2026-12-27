"""E2 Budgeted Risk-Aware Information Acquisition baseline matrix & Pareto sweep."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from env.scorer import score_case, summarize_results
from env.simulator import generate_episodes
from policies.baselines import calibrate_conformal_threshold, run_policy

POLICIES = ["no_ask", "pi_rule", "max_entropy", "static_severity", "pi_voi", "pi_voi_conformal", "oracle"]
BUDGETS = [1.0, 2.0, 3.0]
LAMBDAS = [0.5, 1.0, 2.0]
SEEDS = [42, 123, 2026, 7, 999]


def _eval_pol(pol: str, rules: list, eps_by_seed: list, budget: float, lam: float, tau: float | None) -> dict:
    rows = []
    for s, eps in eps_by_seed:
        for i, ep in enumerate(eps):
            if pol == "oracle":
                from env.scorer import Decision
                alerted = {
                    r["rule_id"]
                    for r in rules
                    if all(ep.truth.get(c["cid"], 0) == 1 for c in r.get("concepts", []))
                }
                dec = Decision(alerted=alerted, deferred=False, actions=[], total_cost=0.0)
            else:
                dec, _ = run_policy(
                    pol, rules, ep, budget=budget, lam=lam,
                    defer_threshold=tau if pol == "pi_voi_conformal" else None,
                    seed=s + i,
                )
            rows.append(score_case(rules, ep.truth, dec, lam=lam))
    return summarize_results(rows)


def main() -> None:
    all_rules = json.loads((HERE / "rules" / "rules_concepts.json").read_text(encoding="utf-8"))["rules"]
    seen_rules = [r for r in all_rules if r.get("seen", True)]
    unseen_rules = [r for r in all_rules if not r.get("seen", True)]
    cal_eps = generate_episodes(seen_rules, n=200, seed=123, prefix="CAL")
    eps_by_seed = [(s, generate_episodes(unseen_rules, n=100, seed=s, prefix="E2")) for s in SEEDS]

    # Main table: B=2.0, lam=1.0
    tau_main = calibrate_conformal_threshold(seen_rules, cal_eps, alpha=0.02, budget=2.0, lam=1.0, overconfidence_temp=1.0)
    main_table = {}
    oracle_loss = 0.0
    for pol in POLICIES:
        res = _eval_pol(pol, unseen_rules, eps_by_seed, budget=2.0, lam=1.0, tau=tau_main)
        main_table[pol] = res
        if pol == "oracle":
            oracle_loss = res["avg_loss"]
    for pol in main_table:
        main_table[pol]["decision_regret"] = round(main_table[pol]["avg_loss"] - oracle_loss, 4)

    # Budget Pareto sweep (lam=1.0)
    budget_sweep = {}
    for b in BUDGETS:
        budget_sweep[f"B={b}"] = {}
        for pol in ("no_ask", "pi_rule", "max_entropy", "static_severity", "pi_voi"):
            budget_sweep[f"B={b}"][pol] = _eval_pol(pol, unseen_rules, eps_by_seed, budget=b, lam=1.0, tau=None)

    out = {
        "meta": {"seen_rules": len(seen_rules), "unseen_rules": len(unseen_rules), "seeds": SEEDS, "n_per_seed": 100, "tau_alpha_0.02": tau_main},
        "main_B2_lam1": main_table,
        "budget_sweep_lam1": budget_sweep,
    }
    out_path = HERE / "results" / "e2_summary.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["main_B2_lam1"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
