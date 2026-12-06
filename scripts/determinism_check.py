"""Shard-determinism check at scale: report content digest must not depend on shard count.

Usage: python scripts/determinism_check.py [n_calls] [shards...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voxwarden.bench import content_digest  # noqa: E402
from voxwarden.config import Config  # noqa: E402
from voxwarden.runtime import run  # noqa: E402
from voxwarden.synth.calls import GenConfig, generate  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    shards = [int(x) for x in sys.argv[2:]] or [1, 4, 7]
    model = str(Path(__file__).resolve().parents[1] / "models" / "classifier.json")
    events, _, _ = generate(GenConfig(n_calls=n, seed=777))
    digests = {}
    for s in shards:
        r = run(events, Config.load(), model, n_shards=s)
        digests[s] = content_digest(r.latest)
        print(s, digests[s], f"{r.wall_s:.1f}s", flush=True)
    ok = len(set(digests.values())) == 1
    print("DETERMINISTIC" if ok else "MISMATCH", digests)
    sys.exit(0 if ok else 1)
