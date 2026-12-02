"""Record an archived successful trajectory and compare its final observation."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    episode = args.episode.resolve()
    row = json.loads((episode / "episode.json").read_text())
    if row["success"] is not True:
        raise ValueError("The source episode did not succeed")
    events = [json.loads(line) for line in (episode / "events.jsonl").read_text().splitlines()]
    observations = [x["observation"] for x in events
                    if x["kind"] in ("feedback", "final_observation")]
    if not observations:
        raise ValueError("Source final observation is missing")
    feedback = observations[-1]
    with np.load(episode / "actions.npz") as saved:
        actions = saved["actions"]
    if len(actions) != row["environment_steps"] or feedback["steps"] != len(actions):
        raise ValueError("Source step counts differ")
    snapshot = episode.parent / "initial_snapshot"
    for name in ("state.npz", "scene.xml", "scene.json"):
        if not (snapshot / name).is_file():
            raise FileNotFoundError(snapshot / name)
    manifest = next(root / name for root in episode.parents
                    for name in ("manifest.json", f"manifest_{row['task']}.json")
                    if (root / name).exists())
    settings = json.loads(manifest.read_text())["settings"]
    wrapper = next(root / "source_snapshot/environments/robocasa_env.py" for root in episode.parents
                   if (root / "source_snapshot/environments/robocasa_env.py").is_file())
    digest = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    if digest != settings["implementation"]["environments/robocasa_env.py"]:
        raise ValueError("Archived environment hash differs from manifest")
    spec = importlib.util.spec_from_file_location("replay_environment", wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = settings["config"] if "config" in settings else settings["simulation"]
    args.output.mkdir(parents=True, exist_ok=False)
    env = module.RoboCasaEnvironment(row["task"], row["seed"], split=config["split"],
                                     obj_registries=config["obj_registries"], max_steps=row["horizon"])
    try:
        obs = env.reset(pair_snapshot=snapshot)
        if row["initial_hash"] != env.initial_hash:
            raise ValueError("Initial scene/state hash differs from episode")
        video = args.output / "execution.partial.mp4"
        with imageio.get_writer(str(video), fps=20, codec="libx264", quality=8, macro_block_size=1) as writer:
            writer.append_data(np.concatenate(list(obs["images"].values()), axis=1))
            for action in actions:
                obs = env.step(action)
                writer.append_data(np.concatenate(list(obs["images"].values()), axis=1))
        final = env.summary()
        report = dict(source_episode=str(episode), environment_sha256=digest,
                      initial_hash=env.initial_hash, steps=env.steps,
                      actions_sha256=hashlib.sha256((episode / "actions.npz").read_bytes()).hexdigest(),
                      source_success=feedback["success"], official_final_success=bool(env.env._check_success()),
                      predicates_match=final["predicates"] == feedback["predicates"],
                      max_final_state_difference=float(np.max(np.abs(np.array(final["state"]) - feedback["state"]))),
                      max_object_position_difference=max(float(np.linalg.norm(np.array(obj["position"]) -
                          feedback["objects"][name]["position"])) for name, obj in final["objects"].items()))
        (args.output / "replay.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        if not (report["official_final_success"] and report["source_success"] and report["predicates_match"]):
            raise ValueError("Replay did not reproduce the successful source predicates")
        video.rename(args.output / "execution.mp4")
    finally:
        env.close()


if __name__ == "__main__":
    main()
