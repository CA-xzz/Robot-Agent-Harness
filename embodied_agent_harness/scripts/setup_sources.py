"""Fetch pinned external source checkouts without installing their dependencies."""
import argparse
import json
from pathlib import Path
import subprocess

SOURCES = {
    "robocasa": ("https://github.com/robocasa/robocasa.git", "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"),
    "robosuite": ("https://github.com/ARISE-Initiative/robosuite.git", "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"),
    "Isaac-GR00T": ("https://github.com/robocasa-benchmark/Isaac-GR00T.git", "9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10"),
    "openpi-robocasa": ("https://github.com/robocasa-benchmark/openpi.git", "ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--vendor", type=Path, default=Path(__file__).resolve().parents[2] / "vendor")
    args = parser.parse_args()
    args.vendor.mkdir(parents=True, exist_ok=True)
    for name, (url, revision) in SOURCES.items():
        if not args.include_baselines and name not in ("robocasa", "robosuite"):
            continue
        target = args.vendor / name
        if not target.exists():
            subprocess.run(["git", "init", str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "remote", "add", "origin", url], check=True)
            subprocess.run(["git", "-C", str(target), "fetch", "--depth=1", "origin", revision], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"], check=True)
        actual = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise RuntimeError(f"{name}: expected {revision}, found {actual}; existing checkout was left unchanged")
        (target / "source_provenance.json").write_text(json.dumps(
            {"repository": url, "revision": revision}, indent=2) + "\n")
        print(f"{name}: {revision}")


if __name__ == "__main__":
    main()
