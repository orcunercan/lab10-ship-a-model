"""Command line: run the tracked sweep, or save a model as a new version.

python -m stationwatch.cli sweep
python -m stationwatch.cli save --config configs/forest.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from stationwatch.card import write_card
from stationwatch.config import load_config
from stationwatch.registry import save_version
from stationwatch.tracking import RunLog
from stationwatch.train import baseline, final_test_score, prepare, train

CHOOSE_ON = "val_avg_precision"
REPORTS = Path("reports")


def run_sweep(config_path, sweep_path):
    base = load_config(config_path)
    plan = yaml.safe_load(Path(sweep_path).read_text(encoding="utf-8"))
    log = RunLog(base.runs_dir)
    splits = prepare(base)  # one split, shared by every candidate

    # 1. Baseline on the same validation rows
    base_metrics = baseline(base, splits)
    run_id = log.record({"model": "most_common"}, base_metrics, splits["data_id"])
    rows = [{"run_id": run_id, "model": "most_common", **base_metrics}]

    # 2. Every candidate is logged as it is trained, good or bad
    candidates = []
    for overrides in plan["runs"]:
        cfg = load_config(config_path, overrides)
        model, metrics, data_id = train(cfg, splits)
        run_id = log.record(cfg.as_dict(), metrics, data_id)
        rows.append({"run_id": run_id, **overrides, **metrics})
        candidates.append((cfg, model, metrics))
    REPORTS.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results["n_estimators"] = results["n_estimators"].astype("Int64")  # 50, not 50.0
    results.to_csv(REPORTS / "results.csv", index=False)

    # 3. Choose on validation only; on a tie the earlier (simpler) run wins
    ranked = sorted(candidates, key=lambda c: -c[2][CHOOSE_ON])
    chosen_cfg, chosen_model, chosen_metrics = ranked[0]

    # 4. Repeat the top two settings over several seeds (new split each time)
    seed_rows = []
    for rank, (cfg, _, _) in enumerate(ranked[:2], start=1):
        for seed in plan["seeds"]:
            seeded = load_config(config_path, {**_overrides(cfg), "seed": seed})
            _, metrics, data_id = train(seeded)
            log.record(seeded.as_dict(), metrics, data_id, note=f"seed repeat {rank}")
            seed_rows.append(
                {
                    "rank": rank,
                    "settings": _label(cfg),
                    "seed": seed,
                    "data_id": data_id,
                    **metrics,
                }
            )
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(REPORTS / "seeds.csv", index=False)
    spread = seeds.groupby("settings", sort=False)[CHOOSE_ON].agg(
        ["mean", "min", "max"]
    )

    # Candidates within the chosen model's seed range are effectively tied
    chosen_range = (
        spread.loc[_label(chosen_cfg), "max"] - spread.loc[_label(chosen_cfg), "min"]
    )
    tied = [
        _label(cfg)
        for cfg, _, m in ranked[1:]
        if chosen_metrics[CHOOSE_ON] - m[CHOOSE_ON] <= chosen_range
    ]

    # 5. Only now the test rows, once, for the chosen model only
    test_metrics = final_test_score(chosen_model, chosen_cfg, splits)
    final = {
        "chosen": _label(chosen_cfg),
        "chosen_config": chosen_cfg.as_dict(),
        "choose_on": CHOOSE_ON,
        "data_id": splits["data_id"],
        "baseline": base_metrics,
        "validation": chosen_metrics,
        "seed_spread": {
            name: {k: round(float(v), 4) for k, v in row.items()}
            for name, row in spread.iterrows()
        },
        "effectively_tied": tied,
        "test": test_metrics,
    }
    (REPORTS / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return final


def _overrides(cfg):
    keys = ["model", "C"] if cfg.model == "logreg" else ["model", "n_estimators"]
    return {k: getattr(cfg, k) for k in keys}


def _label(cfg):
    if cfg.model == "logreg":
        return f"logreg C={cfg.C}"
    return f"forest {cfg.n_estimators} trees"


def save(config_path):
    cfg = load_config(config_path)
    splits = prepare(cfg)
    model, metrics, data_id = train(cfg, splits)
    extra = {"baseline": baseline(cfg, splits)}
    # Test scores come from the sweep's one look, and only for the chosen model
    final_path = REPORTS / "final.json"
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final["chosen_config"] == cfg.as_dict():
            extra["test_metrics"] = final["test"]
    folder = save_version(model, cfg, metrics, data_id, cfg.registry_dir, extra)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    write_card(meta, folder)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stationwatch")
    parser.add_argument("command", choices=["sweep", "save"])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--sweep", default="configs/sweep.yaml")
    args = parser.parse_args(argv)
    if args.command == "sweep":
        final = run_sweep(args.config, args.sweep)
        print(f"chosen: {final['chosen']}  test: {final['test']}")
    else:
        print(f"saved {save(args.config)}")


if __name__ == "__main__":
    main()
