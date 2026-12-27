"""Bundle only the public aggregates needed by the site."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle():
    sources = {
        "primary": "cvar_primary",
        "fx": "cvar_fx",
        "state": "seed_state",
        "b3": "traded",
        "challenge": "challenge",
        "matched": "matched",
        "stress": "transfer_stress",
        "risk": "risk_profile",
        "ratios": "tour_ratios",
    }
    return {k: json.loads((ROOT / "results" / f"{v}.json").read_text()) for k, v in sources.items()}


if __name__ == "__main__":
    (ROOT / "site/data/followup.json").write_text(json.dumps(bundle(), indent=2, allow_nan=False) + "\n")
