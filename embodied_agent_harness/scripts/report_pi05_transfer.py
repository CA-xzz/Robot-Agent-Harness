"""Add bottle-checkpoint transfer evaluations to the verified comparison."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

from .verify_baseline_results import verify
from ..evaluation.evaluate_baseline import summarize


METHOD = 'direct_pi05_bottle_finetuned'
TASKS = ['GetToastedBread', 'PrepareCoffee']


def inference_ast(path):
    tree = ast.parse(path.read_text())
    main = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'main')
    main.body = [x for x in main.body if not (isinstance(x, ast.Assign) and
                 any(isinstance(t, ast.Name) and t.id == 'supported' for t in x.targets))]
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
            node.keywords = [k for k in node.keywords if k.arg != 'posttraining_tasks']
    return ast.dump(tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-report', type=Path, required=True)
    parser.add_argument('--transfer-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.base_report.read_text())
    assert all(v['passed'] for v in report['verification'].values())
    root = args.transfer_run.resolve()
    seeds = list(range(1000, 1010))
    checked = verify(root, TASKS, seeds, METHOD)
    (root/'verification.json').write_text(json.dumps(checked, indent=2)+'\n')
    if not checked['passed']:
        raise ValueError(checked['problems'])
    campaign = json.loads((root/'campaign.json').read_text())
    assignments = [(w['task'], s) for w in campaign['workers'] for s in w['seeds']]
    expected = {(task, seed) for task in TASKS for seed in seeds}
    assert len(assignments) == len(expected) and set(assignments) == expected
    old_root = Path(report['source_runs'][METHOD])
    old_model = json.loads((old_root/'manifest_RecycleBottlesByType.json').read_text())['settings']['model']
    metadata = json.loads((root/'manifest_GetToastedBread.json').read_text())['settings']['model']
    for field in ('revision', 'checkpoint_prefix', 'download_manifest', 'conditioning',
                  'action_horizon', 'n_action_steps', 'denoising_steps', 'max_token_len',
                  'use_quantile_norm', 'inference_dtype', 'conversion_protocol',
                  'source_provenance', 'source_fingerprint', 'runtime'):
        if old_model[field] != metadata[field]:
            raise ValueError(f'Checkpoint or inference setting changed: {field}')
    assert metadata['posttraining_tasks'] == ['RecycleBottlesByType']
    assert inference_ast(old_root/'source_snapshot/baselines/pi05_server.py') == \
           inference_ast(root/'source_snapshot/baselines/pi05_server.py')
    for name in ('pi05_client.py', 'groot_client.py', 'download_groot.py'):
        assert old_model['adapter_fingerprint'][name] == metadata['adapter_fingerprint'][name]
    old_eval = ast.parse((old_root/'source_snapshot/evaluation/evaluate_baseline.py').read_text())
    new_eval = ast.parse((root/'source_snapshot/evaluation/evaluate_baseline.py').read_text())
    for name in ('run_episode', 'stage_pair'):
        node = lambda tree: next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
        assert ast.dump(node(old_eval)) == ast.dump(node(new_eval))
    summarize(root, METHOD)
    rows = json.loads((root/'episodes.json').read_text())
    replays = []
    for row in rows:
        if not row['success']:
            continue
        source = root/row['task']/str(row['seed'])/METHOD
        path = root/'replays'/f"{row['task']}_seed{row['seed']}"/'replay.json'
        replay = json.loads(path.read_text())
        assert Path(replay['source_episode']).resolve() == source.resolve()
        assert all(replay[k] for k in ('source_success', 'official_final_success', 'predicates_match'))
        assert replay['max_final_state_difference'] == 0 and replay['max_object_position_difference'] == 0
        assert replay['actions_sha256'] == hashlib.sha256((source/'actions.npz').read_bytes()).hexdigest()
        replays.append(dict(method=METHOD, task=row['task'], seed=row['seed'],
                            steps=row['environment_steps'], report=str(path), passed=True))
    for task in TASKS:
        group = [r for r in rows if r['task'] == task]
        assert not any(r['method'] == METHOD and r['task'] == task for r in report['results'])
        report['results'].append(dict(version=root.name, source_run=str(root), method=METHOD,
            task=task, episodes=len(group), successes=sum(r['success'] for r in group),
            success_rate=sum(r['success'] for r in group)/len(group),
            episodes_with_vla=sum(r['vla_actions'] > 0 for r in group), vla_skill_calls=0,
            vla_subgoal_successes=0, vla_actions=sum(r['vla_actions'] for r in group),
            environment_steps=sum(r['environment_steps'] for r in group)))
        counts = {}
        for row in group:
            events = [json.loads(line) for line in
                      (root/task/str(row['seed'])/METHOD/'events.jsonl').read_text().splitlines()]
            final = next(e['observation'] for e in events if e['kind'] == 'final_observation')
            for name, value in final['predicates'].items():
                if name == 'task_success' or name.startswith(('inside:', 'started:', 'finished:', 'in:')):
                    count = counts.setdefault(name, dict(observed=0, true=0))
                    count['observed'] += 1
                    count['true'] += bool(value)
        report['terminal_checks'].append(dict(method=METHOD, task=task, predicates=counts))
        report['training_scope'][METHOD][task] = 'Transfer evaluation after bottle-only fine-tuning; no additional training'
    report['verification']['pi05_bottle_transfer'] = checked
    report['success_replays'].extend(replays)
    report['source_runs']['pi05_bottle_transfer'] = str(root)
    report['bottle_transfer_evaluation'] = dict(checkpoint_unchanged=True,
        inference_code_unchanged=True, original_bottle_result_retained=True,
        tasks=TASKS, seeds=seeds, campaign=campaign,
        adapter_change='Allow all three evaluation tasks and record bottle-only posttraining scope',
        evaluator_change='Partition the declared seeds across independent model processes')
    report['prior_report'] = str(args.base_report.resolve())
    report['prior_report_sha256'] = hashlib.sha256(args.base_report.read_bytes()).hexdigest()
    episodes = []
    for name in ('direct_pi05_human300', METHOD, 'pi05_bottle_transfer'):
        episodes.extend(json.loads((Path(report['source_runs'][name])/'episodes.json').read_text()))
    assert len(episodes) == 60 and len({(x['method'], x['task'], x['seed']) for x in episodes}) == 60
    labels = {'direct': 'Direct SmolVLA',
        'direct_groot_n15_posttrained': 'Direct GR00T N1.5 (target-group posttrained)',
        'direct_pi05_human300': 'Direct pi0.5 (official Human300)',
        METHOD: 'Direct pi0.5 (third-party bottle fine-tune)'}
    wide = {}
    for row in report['results']:
        key = (row['method'], row['version'] if row['method'] == 'harness_subagent' else '')
        label = (f"Astra + Harness {row['version'].split('_')[0]}"
                 if row['method'] == 'harness_subagent' else labels[row['method']])
        entry = wide.setdefault(key, {'method': label, **{t: 'not evaluated'
                     for t in ('GetToastedBread', 'PrepareCoffee', 'RecycleBottlesByType')}})
        assert entry[row['task']] == 'not evaluated'
        entry[row['task']] = f"{row['successes']}/{row['episodes']} ({row['success_rate']:.0%})"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'comparison_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    for name, data in [('comparison', report['results']), ('comparison_table', list(wide.values())),
                       ('pi05_episodes', episodes)]:
        with (args.output/(name+'.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader()
            writer.writerows(data)
    print(json.dumps(dict(verification=checked, new_results=report['results'][-2:],
                         new_success_replays=len(replays)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
