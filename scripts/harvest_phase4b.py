"""Harvest, evaluate against DECISION_RULES.md, and format Phase 4b results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_DIR / "work" / "colab_phase4b_results"
RESULTS_DATASET_ID = "adamppal/rogii-phase4b-results"

CAND_SIMPLICITY_ORDER = (
    "P4B_2_mcf_k2",
    "P4B_3_c10_rank2r",
    "P4B_4_c4b_dual_rank2r",
    "P4B_5_full_union_rank2r",
)


def evaluate_decision_rules(summary: dict[str, Any], win: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate Phase 4b summary against pre-registered DECISION_RULES.md thresholds."""
    dev280 = summary["cohorts"]["dev280"]
    selected_stage = str((win or {}).get("best_stage") or summary.get("selected_1se_stage") or "")
    if not selected_stage or selected_stage not in dev280:
        selected_stage = next((sk for sk in CAND_SIMPLICITY_ORDER if sk in dev280), "P4B_5_full_union_rank2r")

    stage_info = dev280[selected_stage]
    d4_cmp = stage_info.get("delta_vs_d4")
    d4_pq = float(dev280["P4B_1_d4_ens_ref"]["pq"]) if "P4B_1_d4_ens_ref" in dev280 else 0.0
    if isinstance(d4_cmp, dict):
        delta_vs_d4 = float(d4_cmp.get("delta", float(stage_info["pq"]) - d4_pq))
        se_vs_d4 = float(d4_cmp.get("se", 0.0))
        ci_vs_d4 = [float(x) for x in d4_cmp.get("ci", [delta_vs_d4, delta_vs_d4])]
        p_vs_d4 = float(d4_cmp.get("p", 0.0))
    else:
        delta_vs_d4 = float(stage_info["pq"]) - d4_pq
        se_vs_d4 = 0.0
        ci_vs_d4 = [delta_vs_d4, delta_vs_d4]
        p_vs_d4 = 0.0

    jump_diag = summary.get("jump_window_diagnostics") or {}
    jump_gaps: dict[str, float] = {}
    jump_override_triggered = False
    for sk, jd in jump_diag.items():
        if int(jd.get("n_jump_windows", 0)) > 0:
            gap = float(jd.get("no_jump_win_mean_pq", 0.0)) - float(jd.get("jump_win_mean_pq", 0.0))
            jump_gaps[sk] = gap
            if gap > 0.05:
                jump_override_triggered = True

    submit_gate_passed = (delta_vs_d4 >= 0.0030) and (p_vs_d4 > 0.95)
    if delta_vs_d4 >= 0.0100 and p_vs_d4 > 0.95:
        branch = "Branch A"
        branch_desc = (
            "Phase 4b se stava pateri pipeline (delta >= +0.010 & P > 0.95). "
            "Zbytek casu do freeze (18. 12.) soustredit jen na robustnost (regularizace/kalibrace/reprodukovatelnost), zadny novy backbone."
        )
    elif 0.0030 <= delta_vs_d4 < 0.0100 and p_vs_d4 > 0.95:
        branch = "Branch B"
        branch_desc = (
            "Ponechat Phase 4b a udelat jednu izolovanou neuronovou zmenu: pridat/zostrit count hlavu na v1 "
            "(pro shared_stem_stolen a chimera_or_merged) na neprerusovane GPU."
        )
    else:
        branch = "Branch C"
        branch_desc = (
            "Hlavni pipeline zustava D4 (1x v1 + 1x v2 EMA, 0.7300), Phase 4b jen jako druha diverzitni submise. "
            "Zbytek casu venovat robustnosti a reprodukovatelnosti."
        )

    if jump_override_triggered:
        next_action_summary = (
            f"OVERRIDE: jump_win_mean_pq zaostava o > 0.05 ({jump_gaps}). "
            f"Priorita c. 1 je oprava wrap-around prechodu na CPU (tracker/Reeb) pred dalsim krokem ({branch})."
        )
    else:
        next_action_summary = f"{branch}: {branch_desc}"

    return {
        "selected_stage": selected_stage,
        "selected_pq": float(stage_info["pq"]),
        "d4_pq": d4_pq,
        "delta_vs_d4": delta_vs_d4,
        "se_vs_d4": se_vs_d4,
        "ci_vs_d4": ci_vs_d4,
        "p_vs_d4": p_vs_d4,
        "submit_gate_passed": submit_gate_passed,
        "jump_override_triggered": jump_override_triggered,
        "jump_gaps": jump_gaps,
        "branch": branch,
        "next_action_summary": next_action_summary,
    }


def _format_cohort_table(cohort_name: str, cohort_tag: str, coh: dict[str, Any]) -> list[str]:
    lines = [
        f"### Cohort `{cohort_name}` ({cohort_tag}, `train_curves_b12.csv` / `curve_pq`)",
        "| Stage | Tag | Source & Key | `curve_pq` | SE / 95% CI | `pairs/w` | `missed/w` | `spur/w` | Delta vs `D4` (`P`) |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for sk, st in coh.items():
        ci = st.get("ci", [0.0, 0.0])
        d4 = st.get("delta_vs_d4")
        d4_str = "ref" if sk == "P4B_1_d4_ens_ref" else (
            f"`{d4['delta']:+.4f}` (`P={d4['p']:.4f}`)" if isinstance(d4, dict) else "-"
        )
        lines.append(
            f"| `{sk}` | `{cohort_tag}` | `train_curves_b12.csv` / `curve_pq` | "
            f"`{st['pq']:.4f}` | `{st.get('se', 0.0):.4f}` `[{ci[0]:.4f}, {ci[1]:.4f}]` | "
            f"`{st['pairs']:.2f}` | `{st['missed']:.2f}` | `{st['spur']:.2f}` | {d4_str} |"
        )
    return lines


def format_experiments_markdown(
    summary: dict[str, Any],
    win: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
    lb_text: str | None,
    decision: dict[str, Any],
) -> str:
    """Format Phase 4b results as markdown ready for EXPERIMENTS.md."""
    repro = summary.get("repro") or {}
    git_commit = str(repro.get("git_commit", "unknown"))[:12]
    lines: list[str] = [
        f"## Phase 4b — `v2` 10-Ch + `v1` `prob2x` Linker/MCF(`k=2`)/2R-Ranker (`git={git_commit}`)",
        "",
        f"- **Selected stage (`1-SE` on `b11` OOF):** `{decision['selected_stage']}` "
        f"| `dev280` `[b12-dev280-nested]`: `{decision['selected_pq']:.4f}` "
        f"| `delta_vs_d4`: `{decision['delta_vs_d4']:+.4f}` (`P={decision['p_vs_d4']:.4f}`)",
        f"- **Decision rule outcome:** `{decision['branch']}` | `submit_gate_passed={decision['submit_gate_passed']}` "
        f"| `jump_override={decision['jump_override_triggered']}`",
        "",
    ]

    b11_stats = summary.get("b11_oof_stats") or {}
    if b11_stats:
        lines.extend([
            "### `b11` OOF `1-SE` Selection (`train_curves_b11.csv` / `curve_pq`)",
            "| Stage | Rank | `b11_oof_pq` | `marg_se` | `diff_to_best` | `paired_se_vs_best` | `within_1se_paired` | Selected |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ])
        for sk in CAND_SIMPLICITY_ORDER:
            if sk not in b11_stats:
                continue
            sb = b11_stats[sk]
            sel = "YES" if sk == decision["selected_stage"] else ""
            lines.append(
                f"| `{sk}` | `{sb['complexity_rank']}` | `{sb['pq']:.4f}` | `{sb['marginal_se']:.4f}` | "
                f"`{sb['diff_to_best']:+.4f}` | `{sb['paired_se_vs_best']:.4f}` | `{sb['within_1se_paired']}` | {sel} |"
            )
        lines.append("")

    cohorts = summary.get("cohorts") or {}
    for coh_name, coh_tag in (
        ("dev280", "[b12-dev280-nested]"),
        ("seen80", "[b12-seen80-nested]"),
        ("fresh200", "[b12-fresh200-nested]"),
    ):
        if coh_name in cohorts:
            lines.extend(_format_cohort_table(coh_name, coh_tag, cohorts[coh_name]))
            lines.append("")

    jump_diag = summary.get("jump_window_diagnostics") or {}
    if jump_diag:
        lines.extend([
            "### Jumping-Lines Window Diagnostic (`dev280` `[b12-dev280-nested]`, `|dx|>=150, |dy|<=35`)",
            "| Stage | `jump_wins` | `jump_win_mean_pq` | `no_jump_wins` | `no_jump_win_mean_pq` | Gap (`no_jump - jump`) | `jump_GT_recall` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sk, jd in jump_diag.items():
            gap = float(jd.get("no_jump_win_mean_pq", 0.0)) - float(jd.get("jump_win_mean_pq", 0.0))
            lines.append(
                f"| `{sk}` | `{jd['n_jump_windows']}` | `{jd['jump_win_mean_pq']:.4f}` | "
                f"`{jd['n_no_jump_windows']}` | `{jd['no_jump_win_mean_pq']:.4f}` | `{gap:+.4f}` | "
                f"`{100.0 * float(jd.get('jump_gt_recall', 0.0)):.1f}%` |"
            )
        lines.append("")

    if manifest:
        lines.append(
            f"- **Submission Manifest:** `sha256={manifest.get('submission_sha256', '-')}`, "
            f"`size={manifest.get('submission_size_mb', 0.0):.1f} MB`, "
            f"`models_pkl_sha256={manifest.get('models_pkl_sha256', '-')}`"
        )
    if lb_text:
        lines.append(f"- **Public LB Response:** `{lb_text.strip()[:300]}`")
    return "\n".join(lines).rstrip() + "\n"


def format_claude_update_markdown(
    summary: dict[str, Any],
    win: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
    lb_text: str | None,
    decision: dict[str, Any],
) -> str:
    """Format concise Czech update report for Claude."""
    lines = [
        "# Update vysledku Phase 4b",
        "",
        "## 1. Vyhodnoceni rozhodovacich pravidel (`DECISION_RULES.md`)",
        f"- **Vybrana stage (`1-SE` na `b11` OOF):** `{decision['selected_stage']}`",
        f"- **`b12-dev280` `[b12-dev280-nested]` (`train_curves_b12.csv` / `curve_pq`):** "
        f"`{decision['selected_pq']:.4f}` vs `D4={decision['d4_pq']:.4f}` -> "
        f"**`delta_vs_d4 = {decision['delta_vs_d4']:+.4f}`** (`P = {decision['p_vs_d4']:.4f}`)",
        f"- **Auto-submit brana (`>= +0.0030 & P > 0.95`):** `{decision['submit_gate_passed']}`",
        f"- **Jump-okna override (`gap > 0.05`):** `{decision['jump_override_triggered']}` (`{decision['jump_gaps']}`)",
        f"- **Dalsi vetev:** **{decision['next_action_summary']}**",
        "",
        format_experiments_markdown(summary, win, manifest, lb_text, decision),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _download_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    kaggle_bin = REPO_DIR / ".venv" / "bin" / "kaggle"
    cmd_bin = str(kaggle_bin) if kaggle_bin.is_file() else "kaggle"
    subprocess.run(
        [cmd_bin, "datasets", "download", "-d", RESULTS_DATASET_ID, "-p", str(results_dir), "--unzip", "--force"],
        check=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Harvest and analyze Phase 4b results from Kaggle/Drive")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--download", action="store_true", help="Download latest adamppal/rogii-phase4b-results first")
    ap.add_argument("--write-claude-md", default=None, help="Optional output path for Czech Claude update markdown")
    ap.add_argument("--write-exp-snippet", default=None, help="Optional output path for EXPERIMENTS.md snippet")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    if args.download:
        _download_results(results_dir)

    crash_p = results_dir / "CRASH_TRACEBACK.txt"
    if crash_p.is_file() and crash_p.read_text(encoding="utf-8", errors="replace").strip():
        print("=== CRASH_TRACEBACK.txt DETECTED ===")
        print(crash_p.read_text(encoding="utf-8", errors="replace")[-2000:])

    summary_p = results_dir / "phase4b_dev280_summary.json"
    if not summary_p.is_file():
        print(f"PENDING: {summary_p} not present yet.")
        tail_p = results_dir / "phase4b_live_tail.txt"
        if tail_p.is_file():
            print("=== phase4b_live_tail.txt ===")
            print(tail_p.read_text(encoding="utf-8", errors="replace"))
        return 2

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    win_p = results_dir / "WINNING_STAGE_SELECTION.json"
    win = json.loads(win_p.read_text(encoding="utf-8")) if win_p.is_file() else None
    manifest_p = results_dir / "SUBMISSION_MANIFEST.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else None
    lb_p = results_dir / "PUBLIC_LB_RESULT.txt"
    lb_text = lb_p.read_text(encoding="utf-8", errors="replace") if lb_p.is_file() else None

    decision = evaluate_decision_rules(summary, win)
    exp_md = format_experiments_markdown(summary, win, manifest, lb_text, decision)
    claude_md = format_claude_update_markdown(summary, win, manifest, lb_text, decision)

    if args.write_exp_snippet:
        out_exp = Path(args.write_exp_snippet)
        out_exp.parent.mkdir(parents=True, exist_ok=True)
        out_exp.write_text(exp_md, encoding="utf-8")
    if args.write_claude_md:
        out_cl = Path(args.write_claude_md)
        out_cl.parent.mkdir(parents=True, exist_ok=True)
        out_cl.write_text(claude_md, encoding="utf-8")

    print(claude_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
