"""Download the pinned SmolVLA checkpoint and backbone configuration/tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

CHECKPOINT_REPO = "lerobot/smolvla_robocasa"
CHECKPOINT_REVISION = "f7af588d11e30b0069f200792fb285904b74c80b"
BACKBONE_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def download(repo, revision, output, allow_patterns=None):
    path = Path(snapshot_download(repo, revision=revision, local_dir=output,
                                  allow_patterns=allow_patterns, max_workers=4))
    files = {}
    for artifact in sorted(path.rglob("*")):
        if not artifact.is_file() or ".cache" in artifact.parts or artifact.name == "download_manifest.json":
            continue
        digest = hashlib.sha256()
        with artifact.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        files[str(artifact.relative_to(path))] = digest.hexdigest()
    manifest = dict(repo_id=repo, revision=revision, files=files)
    (path / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{repo}@{revision}: {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/smolvla_robocasa"))
    parser.add_argument("--backbone-output", type=Path, default=Path("models/SmolVLM2-500M-Video-Instruct"))
    args = parser.parse_args()
    checkpoint = download(CHECKPOINT_REPO, CHECKPOINT_REVISION, args.output)
    config = json.loads((checkpoint / "config.json").read_text())
    if config["input_features"]["observation.state"]["shape"] != [16] or config["output_features"]["action"]["shape"] != [12]:
        raise ValueError("Checkpoint does not match the RoboCasa observation/action interface")
    download(BACKBONE_REPO, BACKBONE_REVISION, args.backbone_output,
             ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"])


if __name__ == "__main__":
    main()
