"""Cross-check all published outputs against protocol, fit logs and the web bundle."""

import hashlib
import json
import math

from export_followup import ROOT, bundle


def check():
    site = json.loads((ROOT / "site/data/followup.json").read_text())
    assert site == bundle()
    p, fx, b = site["primary"], site["fx"], site["b3"]
    expected = {str(i) for i in range(100, 120)}
    assert set(p["seeds"]) == set(fx["seeds"]) == expected
    assert len(p["tune"]) == 18 and p["tune"].keys() == p["classical"].keys()
    assert p["selected"] == min(p["tune"], key=p["tune"].get)
    assert math.isclose(p["saving"][0], p["classical"][p["selected"]] - p["ensemble"])
    assert fx["cases"]["base"]["interval"][0] == fx["cases"]["base"]["saving"]
    assert b["selected"] >= b["entry_available"] >= b["complete"] >= b["tight_count"] > 0
    for k, v in b["paired_vs_ensemble"].items():
        assert math.isclose(v[0], b["lag1_spread"][k]["es"] - b["lag1_spread"]["ensemble"]["es"])
    out = ROOT / "models/cvar"
    logs = [json.loads((out / f"{seed}.json").read_text()) for seed in expected]
    assert len({log["source_hash"] for log in logs}) == 1
    for key, steps in (("wide", 600), ("1990", 250), ("2010", 250)):
        assert all(log[key][-1][0] == steps and all(math.isfinite(l) for _, l in log[key]) for log in logs)
        assert len({hashlib.sha256((out / f"{key}_{i}.pt").read_bytes()).digest() for i in expected}) == 20
    print("Verified 60 fits, 18 references, paired differences and website data.")


if __name__ == "__main__":
    check()
