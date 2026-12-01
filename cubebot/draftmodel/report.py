"""Comparison tables (markdown) from data/derived/draftmodel/eval.json."""

from __future__ import annotations

MODELS = [("cubecobra", "Cube Cobra"), ("final", "Ours, final (192-dim, 12 epochs)"), ("full", "Ours, 128-dim, 8 epochs (ablation base)"),
          ("no_history", "  same, no history"),
          ("no_offsets", "  same, no card offsets"), ("full_served_at_high_skill", "  same, served as a .64+ drafter")]


def _f(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def table(ev: dict) -> str:
    lines = []
    for set_name, res in ev["sets"].items():
        lines.append(f"### {set_name} test set ({res['picks']:,} picks; {res['picks_baseline_subset']:,} in the "
                     f"baseline's subset; {res['picks_with_card_unknown_to_cubecobra']:,} with a card Cube Cobra doesn't know)")
        lines.append("")
        lines.append("| Model | top1 | top3 | contested top1 | contested top3 | top1 1-5 | top1 6-10 | top1 11+ | "
                     "contested top1, baseline subset | top1, pack has unknown card | top1, human took unknown card |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for key, label in MODELS:
            if key not in res:
                continue
            r = res[key]
            o = r["all"]["overall"]
            bp = r["all"].get("by_pick_in_pack", {})
            bs = r.get("baseline_subset", {})
            u = r.get("pack_has_unknown_card", {})
            uh = r.get("human_took_unknown_card", {})
            lines.append(
                f"| {label} | {_f(o.get('top1'))} | {_f(o.get('top3'))} | {_f(o.get('contested_top1'))} | "
                f"{_f(o.get('contested_top3'))} | {_f(bp.get('1-5', {}).get('top1'))} | {_f(bp.get('6-10', {}).get('top1'))} | "
                f"{_f(bp.get('11+', {}).get('top1'))} | {_f(bs.get('contested_top1'))} | {_f(u.get('top1'))} | {_f(uh.get('top1'))} |")
        lines.append("")
        if "by_skill_bucket" in res.get("full", {}).get("all", {}):
            lines.append("By drafter skill bucket (contested top1, Cube Cobra → ours):")
            lines.append("")
            cc = res["cubecobra"]["all"]["by_skill_bucket"]
            ours = res["full"]["all"]["by_skill_bucket"]
            lines.append("| Skill | picks | Cube Cobra top1 | Ours top1 | Cube Cobra contested | Ours contested |")
            lines.append("|---|---|---|---|---|---|")
            for k in ours:
                lines.append(f"| {k} | {ours[k]['picks']:,} | {_f(cc[k].get('top1'))} | {_f(ours[k].get('top1'))} | "
                             f"{_f(cc[k].get('contested_top1'))} | {_f(ours[k].get('contested_top1'))} |")
            lines.append("")
    return "\n".join(lines)


def merged(ablation_eval: dict, final_eval: dict | None) -> dict:
    """Ablation run (all variants, same size) + the final bigger model as an extra row."""
    if not final_eval:
        return ablation_eval
    out = {"sets": {}}
    for k, res in ablation_eval["sets"].items():
        res = dict(res)
        res["final"] = final_eval["sets"][k]["full"]
        out["sets"][k] = res
    return out
