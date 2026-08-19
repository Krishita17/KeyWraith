"""KeyWraith command-line interface.

    python -m keywraith.cli demo                 # end-to-end in one shot
    python -m keywraith.cli generate --out data/sessions.ndjson
    python -m keywraith.cli train    --out models/detector.pkl
    python -m keywraith.cli evaluate --model random_forest
    python -m keywraith.cli arms-race
    python -m keywraith.cli adversarial          # evasion-aware retraining (Tier 3)
    python -m keywraith.cli stream               # real-time windowed detector
    python -m keywraith.cli figures  --outdir figures
    python -m keywraith.cli report   --outdir results
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from keywraith import __version__
from keywraith.synthetic import save_sessions
from keywraith.detector import BehavioralDetector
from keywraith.alert import build_alert, render_alert
from keywraith import experiments as ex
from keywraith import figures as fg


def _write_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def cmd_generate(args) -> int:
    sessions = ex.build_dataset(
        n_human=args.n_human, n_machine=args.n_machine, seed=args.seed
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_sessions(sessions, args.out)
    print(f"[keywraith] wrote {len(sessions)} sessions -> {args.out}")
    return 0


def cmd_train(args) -> int:
    bundle = ex.train(model=args.model, seed=args.seed,
                      n_human=args.n_human, n_machine=args.n_machine)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    bundle.detector.save(args.out)
    metrics = ex.evaluate(bundle)
    print(f"[keywraith] trained {args.model} detector -> {args.out}")
    print(f"           test ROC-AUC = {metrics['detector']['roc_auc']:.4f} "
          f"(baseline {metrics['baseline']['roc_auc']:.4f})")
    return 0


def cmd_evaluate(args) -> int:
    bundle = ex.train(model=args.model, seed=args.seed)
    metrics = ex.evaluate(bundle)
    per_mode = ex.per_mode_metrics(bundle)
    s2r = ex.sim_to_real(bundle)
    out = {"overall": metrics, "per_mode": per_mode, "sim_to_real": s2r}
    if args.out:
        _write_json(out, args.out)
        print(f"[keywraith] metrics -> {args.out}")
    _print_metrics(metrics, per_mode, s2r)
    return 0


def cmd_adversarial(args) -> int:
    adv = ex.adversarial_retrain(model=args.model, seed=args.seed)
    if args.out:
        _write_json(adv, args.out)
        print(f"[keywraith] adversarial-retrain data -> {args.out}")
    fg.adversarial_figure(adv, "figures")
    print("[keywraith] figure -> figures/adversarial_retrain.{png,svg}")
    print("\n level | standard | evasion-aware | recovered")
    print(" " + "-" * 46)
    for lv, s, a in zip(adv["levels"], adv["standard_detection_rate"],
                        adv["evasion_aware_detection_rate"]):
        print(f"  {lv:.2f} |  {s:.3f}   |    {a:.3f}      |  {a - s:+.3f}")
    print(f"\n human FPR: standard={adv['standard_fpr']:.3f} "
          f"evasion-aware={adv['evasion_aware_fpr']:.3f}")
    return 0


def cmd_stream(args) -> int:
    bundle = ex.train(seed=args.seed)
    res = ex.stream_evaluation(bundle, seed=args.seed)
    if args.out:
        _write_json(res, args.out)
    print("[keywraith] real-time sliding-window detector")
    print(f"  window={res['window']} step={res['step']} consecutive={res['consecutive']}")
    print(f"  injection catch rate    : {res['injection_catch_rate']:.3f}")
    print(f"  human false-alarm rate  : {res['human_false_alarm_rate']:.3f}")
    print(f"  median time-to-detection: {res['median_detect_at_keystroke']} keystrokes")
    return 0


def cmd_arms_race(args) -> int:
    bundle = ex.train(seed=args.seed)
    arms = ex.arms_race(bundle, seed=args.seed)
    if args.out:
        _write_json(arms, args.out)
        print(f"[keywraith] arms-race -> {args.out}")
    print("\n humanization | detector | baseline | attacker slowdown")
    print(" " + "-" * 52)
    for r in arms["rows"]:
        print(f"    {r['humanization_level']:.2f}      |  {r['detector_detection_rate']:.3f}  "
              f"|  {r['baseline_detection_rate']:.3f}  |  {r['attacker_slowdown_x']:.1f}x")
    return 0


def cmd_figures(args) -> int:
    bundle = ex.train(seed=args.seed)
    metrics = ex.evaluate(bundle)
    per_mode = ex.per_mode_metrics(bundle)
    arms = ex.arms_race(bundle, seed=args.seed)
    adv = ex.adversarial_retrain(seed=args.seed)
    made = []
    made += fg.roc_pr_figure(metrics, args.outdir)
    made += fg.iki_distribution_figure(args.outdir)
    made += fg.evasion_curve_figure(arms, args.outdir)
    made += fg.per_mode_figure(per_mode, args.outdir)
    made += fg.adversarial_figure(adv, args.outdir)
    print(f"[keywraith] wrote {len(made)} figure files to {args.outdir}/")
    for p in made:
        print("   ", p)
    return 0


def cmd_report(args) -> int:
    """Regenerate every committed result artifact (metrics + figures + table)."""
    os.makedirs(args.outdir, exist_ok=True)
    bundle = ex.train(seed=args.seed)
    metrics = ex.evaluate(bundle)
    per_mode = ex.per_mode_metrics(bundle)
    arms = ex.arms_race(bundle, seed=args.seed)
    s2r = ex.sim_to_real(bundle)
    adv = ex.adversarial_retrain(seed=args.seed)
    stream = ex.stream_evaluation(bundle, seed=args.seed)

    _write_json({"overall": metrics, "per_mode": per_mode, "sim_to_real": s2r,
                 "arms_race": arms, "adversarial_retrain": adv, "stream": stream},
                os.path.join(args.outdir, "metrics.json"))
    _write_results_table(metrics, per_mode, s2r, stream,
                         os.path.join(args.outdir, "results_summary.md"))

    fg.roc_pr_figure(metrics, "figures")
    fg.iki_distribution_figure("figures")
    fg.evasion_curve_figure(arms, "figures")
    fg.per_mode_figure(per_mode, "figures")
    fg.adversarial_figure(adv, "figures")

    bundle.detector.save(os.path.join(args.outdir, "detector.pkl"))
    print(f"[keywraith] full report regenerated -> {args.outdir}/ and figures/")
    return 0


def cmd_demo(args) -> int:
    print(f"KeyWraith v{__version__} -- end-to-end demo\n")
    bundle = ex.train(seed=args.seed)
    metrics = ex.evaluate(bundle)
    print(f"Detector ROC-AUC : {metrics['detector']['roc_auc']:.4f}")
    print(f"Baseline ROC-AUC : {metrics['baseline']['roc_auc']:.4f}")
    print(f"Detector recall  : {metrics['detector']['recall']:.4f} @ FPR "
          f"{metrics['detector']['false_positive_rate']:.4f}\n")

    # Show a live alert on a fresh humanized injection vs a human session.
    from keywraith.synthetic import KeystrokeStreamGenerator
    from keywraith.attacker import AdaptiveAttacker

    gen = KeystrokeStreamGenerator(seed=args.seed + 2)
    atk = AdaptiveAttacker(seed=args.seed + 3)
    injected = atk.humanized_session(220, humanization_level=0.6)
    human = gen.human_session(220)

    for label, sess in [("INJECTED (humanized 0.6)", injected), ("GENUINE HUMAN", human)]:
        print(f"\n--- sample session: {label} ---")
        alert = build_alert(sess, bundle.detector)
        print(render_alert(alert))
    return 0


def _print_metrics(metrics, per_mode, s2r) -> None:
    d = metrics["detector"]
    b = metrics["baseline"]
    print("\n=== Overall (held-out test set) ===")
    print(f"detector : AUC={d['roc_auc']:.4f} AP={d['avg_precision']:.4f} "
          f"P={d['precision']:.3f} R={d['recall']:.3f} FPR={d['false_positive_rate']:.4f}")
    print(f"baseline : AUC={b['roc_auc']:.4f} AP={b['avg_precision']:.4f} "
          f"P={b['precision']:.3f} R={b['recall']:.3f} FPR={b['false_positive_rate']:.4f}")
    print("\n=== Per injection mode (recall) ===")
    for mode, r in per_mode.items():
        print(f"{mode:>10} : detector R={r['detector']['recall']:.3f}  "
              f"baseline R={r['baseline']['recall']:.3f}")
    print("\n=== Sim-to-real proxy ===")
    rp = s2r["real_proxy"]
    print(f"real-proxy: AUC={rp['roc_auc']:.4f} R={rp['recall']:.3f} "
          f"FPR={rp['false_positive_rate']:.4f}")
    print("\n=== Top features ===")
    for name, imp in metrics["global_importances"][:6]:
        print(f"   {name:<22} {imp:.4f}")


def _write_results_table(metrics, per_mode, s2r, stream, path: str) -> None:
    d = metrics["detector"]
    b = metrics["baseline"]
    lines = ["# KeyWraith results summary", "",
             "_Auto-generated by `python -m keywraith.cli report`._", "",
             "## Overall (held-out test set)", "",
             "| Model | ROC-AUC | Avg precision | Precision | Recall | FPR |",
             "|---|---|---|---|---|---|",
             f"| Behavioral detector | {d['roc_auc']:.4f} | {d['avg_precision']:.4f} | "
             f"{d['precision']:.3f} | {d['recall']:.3f} | {d['false_positive_rate']:.4f} |",
             f"| Speed-threshold baseline | {b['roc_auc']:.4f} | {b['avg_precision']:.4f} | "
             f"{b['precision']:.3f} | {b['recall']:.3f} | {b['false_positive_rate']:.4f} |",
             "", "## Per injection mode (recall)", "",
             "| Injection mode | Detector recall | Baseline recall |",
             "|---|---|---|"]
    for mode, r in per_mode.items():
        lines.append(f"| {mode} | {r['detector']['recall']:.3f} | {r['baseline']['recall']:.3f} |")
    rp = s2r["real_proxy"]
    lines += ["", "## Sim-to-real proxy (shifted profile)", "",
              "| Metric | Value |", "|---|---|",
              f"| ROC-AUC | {rp['roc_auc']:.4f} |",
              f"| Recall | {rp['recall']:.3f} |",
              f"| FPR | {rp['false_positive_rate']:.4f} |", ""]
    lines += ["## Real-time sliding-window detector", "",
              "| Metric | Value |", "|---|---|",
              f"| Window / step / debounce | {stream['window']} / {stream['step']} / {stream['consecutive']} |",
              f"| Injection catch rate | {stream['injection_catch_rate']:.3f} |",
              f"| Human false-alarm rate | {stream['human_false_alarm_rate']:.3f} |",
              f"| Median time-to-detection (keystrokes) | {stream['median_detect_at_keystroke']} |", ""]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="keywraith", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"KeyWraith {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="synthesize a labeled dataset")
    g.add_argument("--out", default="data/sessions.ndjson")
    g.add_argument("--n-human", type=int, default=1500)
    g.add_argument("--n-machine", type=int, default=1500)
    g.add_argument("--seed", type=int, default=17)
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train the behavioral detector")
    t.add_argument("--out", default="models/detector.pkl")
    t.add_argument("--model", choices=["random_forest", "gradient_boosting", "logistic"], default="random_forest")
    t.add_argument("--n-human", type=int, default=1500)
    t.add_argument("--n-machine", type=int, default=1500)
    t.add_argument("--seed", type=int, default=17)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate detector vs baseline")
    e.add_argument("--model", choices=["random_forest", "gradient_boosting", "logistic"], default="random_forest")
    e.add_argument("--out", default=None)
    e.add_argument("--seed", type=int, default=17)
    e.set_defaults(func=cmd_evaluate)

    a = sub.add_parser("arms-race", help="run the evasion arms-race sweep")
    a.add_argument("--out", default=None)
    a.add_argument("--seed", type=int, default=17)
    a.set_defaults(func=cmd_arms_race)

    adv = sub.add_parser("adversarial", help="evasion-aware retraining vs standard detector")
    adv.add_argument("--model", choices=["random_forest", "gradient_boosting", "logistic"],
                     default="random_forest")
    adv.add_argument("--out", default=None)
    adv.add_argument("--seed", type=int, default=17)
    adv.set_defaults(func=cmd_adversarial)

    st = sub.add_parser("stream", help="evaluate the real-time windowed detector")
    st.add_argument("--out", default=None)
    st.add_argument("--seed", type=int, default=17)
    st.set_defaults(func=cmd_stream)

    f = sub.add_parser("figures", help="regenerate all figures")
    f.add_argument("--outdir", default="figures")
    f.add_argument("--seed", type=int, default=17)
    f.set_defaults(func=cmd_figures)

    r = sub.add_parser("report", help="regenerate every committed result artifact")
    r.add_argument("--outdir", default="results")
    r.add_argument("--seed", type=int, default=17)
    r.set_defaults(func=cmd_report)

    d = sub.add_parser("demo", help="end-to-end demo with live alerts")
    d.add_argument("--seed", type=int, default=17)
    d.set_defaults(func=cmd_demo)

    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
