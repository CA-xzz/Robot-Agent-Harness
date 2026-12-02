"""Check the Git index for files outside the source-only publication scope."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_DIRS = {
    "vendor", "models", "weights", "checkpoints", "datasets", "downloads",
    "results", "outputs", "runs", "logs", "wandb", "video-previews",
    "source_snapshot", "frozen_package", ".run_sources", "__pycache__", ".cache",
}
ALLOWED_SUFFIXES = {".py", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml"}
ALLOWED_NAMES = {"LICENSE", ".gitignore", ".gitattributes", ".env.example"}
SECRET = re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,})")


def main():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    problems = []
    count = 0
    for name in filter(None, names):
        path = Path(name)
        count += 1
        if (set(path.parts) & BLOCKED_DIRS or any(p.startswith(".venv") for p in path.parts)
                or (path.name not in ALLOWED_NAMES and path.suffix not in ALLOWED_SUFFIXES)
                or (path.name.startswith(".env") and path.name != ".env.example")):
            problems.append(f"{name}: file is outside the source-only scope")
            continue
        # Inspect staged content, including content whose working copy has changed.
        data = subprocess.check_output(["git", "show", f":{name}"], cwd=ROOT)
        if len(data) > 1_000_000 or b"\0" in data:
            problems.append(f"{name}: oversized or binary file")
        if SECRET.search(data):
            problems.append(f"{name}: credential pattern detected")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"Checked {count} source and documentation files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
