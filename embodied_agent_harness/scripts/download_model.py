"""Download the released checkpoint, including official processor statistics."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    repo = "lerobot/smolvla_robocasa"
    info = HfApi().model_info(repo)
    path = snapshot_download(repo, revision=info.sha, local_dir=args.output, max_workers=4)
    config = json.loads((Path(path) / "config.json").read_text())
    assert config["input_features"]["observation.state"]["shape"] == [16]
    assert config["output_features"]["action"]["shape"] == [12]
    manifest = dict(repo_id=repo, revision=info.sha, path=path,
                    files=sorted(x.rfilename for x in info.siblings))
    (Path(path) / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
