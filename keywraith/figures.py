"""Code-generated figures for the README and the writeup.

Every figure in the paper/README comes from here, so they regenerate exactly
from a seed. Uses a non-interactive matplotlib backend so it runs headless in CI.
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from keywraith.synthetic import KeystrokeStreamGenerator, MachineProfile  # noqa: E402
from keywraith.attacker import AdaptiveAttacker  # noqa: E402

# Colorblind-safe, theme-neutral palette.
C_HUMAN = "#0072B2"
C_BURST = "#D55E00"
C_JITTER = "#E69F00"
C_HUMANIZED = "#CC79A7"
C_DETECTOR = "#009E73"
C_BASELINE = "#999999"


def _save(fig, outdir: str, name: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def roc_pr_figure(eval_result: dict, outdir: str = "figures") -> list[str]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    d = eval_result["detector"]
    b = eval_result["baseline"]

    ax1.plot(d["roc_curve"]["fpr"], d["roc_curve"]["tpr"], color=C_DETECTOR, lw=2.2,
             label=f"Behavioral detector (AUC={d['roc_auc']:.3f})")
    ax1.plot(b["roc_curve"]["fpr"], b["roc_curve"]["tpr"], color=C_BASELINE, lw=2.0,
             ls="--", label=f"Speed-threshold baseline (AUC={b['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls=":")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC: human vs injected")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.plot(d["pr_curve"]["recall"], d["pr_curve"]["precision"], color=C_DETECTOR, lw=2.2,
             label=f"Detector (AP={d['avg_precision']:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall: injected class")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.suptitle("KeyWraith detection quality", fontweight="bold")
    return _save(fig, outdir, "roc_pr")


def iki_distribution_figure(outdir: str = "figures", seed: int = 7) -> list[str]:
    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 1)

    def pooled_iki(sessions):
        return np.concatenate([s.inter_key_intervals() for s in sessions])

    human = pooled_iki([gen.human_session(300) for _ in range(60)])
    burst = pooled_iki([gen.machine_session(300, MachineProfile(mode="burst", device_delay_ms=5.0))
                        for _ in range(60)])
    jitter = pooled_iki([gen.machine_session(300, MachineProfile(mode="jittered", device_delay_ms=12.0, jitter_ms=10.0))
                         for _ in range(60)])
    humanized = pooled_iki([attacker.humanized_session(300, 0.7) for _ in range(60)])

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, 400, 80)
    for data, color, label in [
        (human, C_HUMAN, "Human"),
        (burst, C_BURST, "Injected: burst"),
        (jitter, C_JITTER, "Injected: jittered"),
        (humanized, C_HUMANIZED, "Injected: humanized (level 0.7)"),
    ]:
        ax.hist(np.clip(data, 0, 400), bins=bins, density=True, histtype="step",
                lw=2, color=color, label=label)
    ax.set_xlabel("Inter-key interval (ms)")
    ax.set_ylabel("Density")
    ax.set_title("Why it works: inter-key timing, human vs injection modes")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    return _save(fig, outdir, "iki_distributions")


def evasion_curve_figure(arms: dict, outdir: str = "figures") -> list[str]:
    rows = arms["rows"]
    levels = [r["humanization_level"] for r in rows]
    det = [r["detector_detection_rate"] for r in rows]
    base = [r["baseline_detection_rate"] for r in rows]
    cost = [r["attacker_slowdown_x"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(levels, det, "-o", color=C_DETECTOR, lw=2.2, label="Detector detection rate")
    ax1.plot(levels, base, marker="s", color=C_BASELINE, lw=2.0, ls="--", label="Baseline detection rate")
    ax1.set_xlabel("Attacker humanization level")
    ax1.set_ylabel("Detection rate (recall)")
    ax1.set_ylim(-0.03, 1.03)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(levels, cost, "-^", color=C_BURST, lw=1.8, alpha=0.8, label="Attacker slowdown (x)")
    ax2.set_ylabel("Attacker time cost (x slower than burst)", color=C_BURST)
    ax2.tick_params(axis="y", labelcolor=C_BURST)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=9)
    ax1.set_title("The evasion arms race: detection vs humanization cost")
    return _save(fig, outdir, "evasion_curve")


def adversarial_figure(adv: dict, outdir: str = "figures") -> list[str]:
    levels = adv["levels"]
    std = adv["standard_detection_rate"]
    aware = adv["evasion_aware_detection_rate"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(levels, std, "-o", color=C_BASELINE, lw=2.0,
            label=f"Standard detector (FPR {adv['standard_fpr']:.3f})")
    ax.plot(levels, aware, "-o", color=C_DETECTOR, lw=2.4,
            label=f"Evasion-aware retrain (FPR {adv['evasion_aware_fpr']:.3f})")
    ax.fill_between(levels, std, aware, where=[a >= s for a, s in zip(aware, std)],
                    color=C_DETECTOR, alpha=0.12, label="recovered by retraining")
    ax.set_xlabel("Attacker humanization level")
    ax.set_ylabel("Detection rate (recall)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Winning the next round: evasion-aware retraining")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.25)
    return _save(fig, outdir, "adversarial_retrain")


def per_mode_figure(per_mode: dict, outdir: str = "figures") -> list[str]:
    modes = list(per_mode.keys())
    det_recall = [per_mode[m]["detector"]["recall"] for m in modes]
    base_recall = [per_mode[m]["baseline"]["recall"] for m in modes]

    x = np.arange(len(modes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - w / 2, det_recall, w, color=C_DETECTOR, label="Behavioral detector")
    ax.bar(x + w / 2, base_recall, w, color=C_BASELINE, label="Speed-threshold baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Recall on injected sessions")
    ax.set_ylim(0, 1.05)
    ax.set_title("Detection recall per injection mode")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    for xi, v in zip(x - w / 2, det_recall):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, base_recall):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    return _save(fig, outdir, "per_mode_recall")
