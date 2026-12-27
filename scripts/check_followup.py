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
    assert b["selected"] >= b["entry_available"] >= b["complete"] > 0
    for k, v in b["paired_vs_ensemble"].items():
        assert math.isclose(
            v[0], b["lag1_spread"][k]["es"] - b["lag1_spread"]["ensemble"]["es"]
        )
    assert b["complete"] + b["cutoff"] == b["entry_available"]
    screen = b["liquidity"]["10"]
    prices = screen["buyback"]
    assert set(prices) == {"ask", "half", "mid"}
    for name in ("scores", "intervals"):
        assert prices["ask"][name] == screen[name]
    check_iv = screen["midpoint_iv"]
    assert set(check_iv["extended"]) == {"5", "10", "20", "40", "60"}
    assert set(check_iv["review"]) == {"5", "10", "40", "60"}
    assert len(check_iv["batches"]) == 20
    assert check_iv["batches"][0] == prices["mid"]["intervals"]["iv"][1:]
    for intervals in (check_iv["batches"], check_iv["review"].values(), check_iv["extended"].values()):
        for lo, hi in intervals:
            assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
    for scenario in prices.values():
        scores = scenario["scores"]
        assert scores.keys() == screen["scores"].keys()
        assert scenario["intervals"].keys() == screen["intervals"].keys()
        for key, (diff, lo, hi) in scenario["intervals"].items():
            assert math.isclose(diff, scores[key] - scores["ensemble"])
            assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
    for key in screen["scores"]:
        assert prices["mid"]["scores"][key] <= prices["half"]["scores"][key] <= prices["ask"]["scores"][key]
    for prefix in ("", "expiry_"):
        for row in b[prefix + "lag1_spread"].values():
            assert math.isclose(sum(row["tail"].values()), row["es"])
        panel = b[prefix + "liquidity"]
        assert panel["all"]["intervals"] == b[prefix + "paired_vs_ensemble"]
        n, dates = b["complete"], b["dates"]
        for cap in ("all", "30", "20", "10"):
            group = panel[cap]
            assert 0 < group["entries"] <= n and 20 <= group["dates"] <= dates
            n, dates = group["entries"], group["dates"]
            assert group["tail"] == math.ceil(0.05 * n)
            assert n == b["liquidity"][cap]["entries"]
            diag = group["expiry_check"]
            omissions = diag["rows"]
            assert 1 < len(omissions) <= diag["strike_expiry_pairs"] <= n
            assert sum(row["removed"] for row in omissions.values()) == n
            for key in group["scores"]:
                assert sum(row["tail_counts"][key] for row in omissions.values()) == group["tail"]
            for date, row in omissions.items():
                assert row["removed"] == b["liquidity"][cap]["expiry_check"]["rows"][date]["removed"]
                assert row["retained_tail"] == math.ceil(0.05 * (n - row["removed"]))
                assert row["scores"].keys() == group["scores"].keys()
                assert all(math.isfinite(v) for v in row["scores"].values())
            assert set(group["intervals"]) == {"delta", "iv", "ww"}
            assert group["blocks"]["20"] == group["intervals"]
            assert set(group["blocks"]) == {"5", "10", "20", "40", "60"}
            for contrasts in group["blocks"].values():
                assert contrasts.keys() == group["intervals"].keys()
                for key, (v, lo, hi) in contrasts.items():
                    assert math.isclose(v, group["scores"][key] - group["scores"]["ensemble"])
                    assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
            assert group["tails"].keys() == group["scores"].keys()
            for key, tail in group["tails"].items():
                assert 0 < tail["dates"] <= min(group["tail"], dates)
                assert set(tail["parts"]) == {"mark", "option", "etf", "funding"}
                assert math.isclose(sum(tail["parts"].values()), group["scores"][key])
                if cap == "all":
                    assert tail["parts"] == b[prefix + "lag1_spread"][key]["tail"]
        blocks = b[prefix + "blocks"]
        assert blocks["20"] == b[prefix + "paired_vs_ensemble"]
        assert set(blocks) == {"5", "10", "20", "40", "60"}
        for row in b[prefix + "lag1_spread"].values():
            assert math.isclose(row["unwind_bp"]["100"], row["es"])
    for m, case in site["matched"].items():
        scores = case["scores"]
        assert math.isclose(
            case["specialization"][0], scores["wide_net"] - scores["special_net"]
        )
        for key in ("wide", "special"):
            assert math.isclose(
                case["savings"][key][0], scores[key + "_band"] - scores[key + "_net"]
            )
        for key in ("ww", "delta"):
            value, low, high = site["ratios"][m][key]
            assert low < value < high
    stress = site["stress"]
    assert stress["paths_per_case"] == 20000 and stress["fits"] == list(range(100, 105))
    rows = stress["rows"]
    assert [r["seed"] for r in rows] == list(range(916000, 916006))
    for r in rows:
        point, low, high = r["saving"]
        assert math.isclose(point, r["wide"] - r["special"])
        assert math.isfinite(low) and math.isfinite(high) and low <= high
        keys = {"projection"} if r["model"] == "merton" else {"rv_delta", "rv_ww"}
        assert set(r["classical"]) == {"ww", "delta"} | keys
        for ref in r["classical"].values():
            saving, lo, hi = ref["saving"]
            assert math.isclose(saving, ref["score"] - r["special"])
            assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
    profiles = site["risk"]
    assert set(profiles) == {"merton", "rbergomi", "gbm", "heston"}
    for market, profile in profiles.items():
        scores = profile["scores"]
        refs = {"ww", "projection"} if market == "merton" else {"ww"}
        assert set(scores) == refs | {"wide", "special"}
        assert set(profile["intervals"]) == refs
        for base, comparisons in profile["intervals"].items():
            assert set(comparisons) == {"wide", "special"}
            for key, metrics in comparisons.items():
                assert set(metrics) == {"mean", "cvar99"}
                for metric, (point, lo, hi) in metrics.items():
                    assert math.isclose(point, scores[base][metric] - scores[key][metric])
                    assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
        for x in scores.values():
            assert all(math.isfinite(v) for v in x.values())
            assert x["cost"] >= 0 and x["sd"] >= 0
            assert x["cvar99"] >= x["cvar95"] >= x["mean"]
        if market in ("gbm", "heston"):
            ref = site["matched"][market]["scores"]
            assert profile["paths"] == 50000
            for kind in ("wide", "special"):
                assert math.isclose(scores[kind]["cvar95"], ref[kind+"_net"], abs_tol=1e-5)
        else:
            ref = next(r for r in rows if r["seed"] == profile["seed"])
            assert ref["model"] == market and profile["paths"] == stress["paths_per_case"]
            for base in refs:
                assert math.isclose(scores[base]["cvar95"], ref["classical"][base]["score"])
            for kind in ("wide","special"):
                assert math.isclose(scores[kind]["cvar95"], ref[kind])
    c = site["challenge"]
    assert stress["projection_params"] == c["params"]
    for size, values in c["groups"].items():
        assert len(values) * int(size) == 40
    for i, value in enumerate(c["groups"]["20"]):
        assert math.isclose(c["adaptive"] - value, c[f"saving_{100 + 20 * i}"][0])
    out = ROOT / "models/cvar"
    logs = [json.loads((out / f"{seed}.json").read_text()) for seed in expected]
    assert len({log["source_hash"] for log in logs}) == 1
    for key, steps in (("wide", 600), ("1990", 250), ("2010", 250)):
        assert all(
            log[key][-1][0] == steps and all(math.isfinite(l) for _, l in log[key])
            for log in logs
        )
        assert (
            len(
                {
                    hashlib.sha256((out / f"{key}_{i}.pt").read_bytes()).digest()
                    for i in expected
                }
            )
            == 20
        )
    print(
        "Verified original fits and replication scores, 18 references, paired differences and website data."
    )


if __name__ == "__main__":
    check()
