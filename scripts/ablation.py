"""Feature-set ablation scored ONLY on out-of-fold (dev-family) CV.

Test families are not touched, so choosing a configuration here does not leak
test data. Usage: python scripts/ablation.py   (writes docs/ablation.json)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voxwarden.train import train_side  # noqa: E402

MODES = ["u", "ub", "uc", "ubc", "ubq", "ubcq"]


def one(args):
    mode, side = args
    _, rep = train_side(side, seed=7, feature_mode=mode)
    f = []
    for lab, r in rep.items():
        p, rc = r["oof_precision_at_t_hi"], r["oof_recall_at_t_hi"]
        f.append(1.25 * p * rc / (0.25 * p + rc) if p + rc else 0.0)
    return mode, side, rep, sum(f) / len(f)


if __name__ == "__main__":
    jobs = [(m, s) for m in MODES for s in ("agent", "customer")]
    with ProcessPoolExecutor(max_workers=min(12, len(jobs))) as ex:
        res = list(ex.map(one, jobs))
    table = {}
    for mode, side, rep, f05 in res:
        table.setdefault(mode, {})[side] = {"mean_oof_f05": round(f05, 4), "labels": rep}
    for mode in MODES:
        a, c = table[mode]["agent"]["mean_oof_f05"], table[mode]["customer"]["mean_oof_f05"]
        print(f"{mode:5s} agent={a:.4f} customer={c:.4f} mean={(a + c) / 2:.4f}")
    out = Path(__file__).resolve().parents[1] / "docs" / "ablation.json"
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
