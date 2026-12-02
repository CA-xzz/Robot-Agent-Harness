"""Append verified pi0.5 runs to the existing paired comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .verify_baseline_results import verify
from ..evaluation.evaluate_baseline import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-report',type=Path,required=True)
    p.add_argument('--human300-run',type=Path,required=True)
    p.add_argument('--bottle-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    base=json.loads(args.base_report.read_text())
    if not all(x['passed'] for x in base['verification'].values()):
        raise ValueError('Previous comparison is not verified')
    seeds=list(range(1000,1010))
    results=list(base['results'])
    episodes,verification,models=[],dict(base['verification']),{}
    success_replays=[]
    terminal_checks=[]
    runs=[(args.human300_run,'direct_pi05_human300',['GetToastedBread','PrepareCoffee','RecycleBottlesByType']),
          (args.bottle_run,'direct_pi05_bottle_finetuned',['RecycleBottlesByType'])]
    for root,method,tasks in runs:
        report=verify(root,tasks,seeds,method)
        (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        if not report['passed']:raise ValueError(report['problems'])
        summarize(root,method)
        rows=json.loads((root/'episodes.json').read_text())
        for row in rows:
            if not row['success']:continue
            replay_path=root/'replays'/f"{row['task']}_seed{row['seed']}"/'replay.json'
            replay=json.loads(replay_path.read_text())
            source=root/row['task']/str(row['seed'])/method
            if (Path(replay['source_episode']).resolve()!=source.resolve() or
                not all(replay[k] for k in ('source_success','official_final_success','predicates_match')) or
                replay['max_final_state_difference']!=0 or replay['max_object_position_difference']!=0 or
                replay['actions_sha256']!=hashlib.sha256((source/'actions.npz').read_bytes()).hexdigest()):
                raise ValueError(f'Success replay differs: {source}')
            success_replays.append(dict(method=method,task=row['task'],seed=row['seed'],
                steps=row['environment_steps'],report=str(replay_path.resolve()),passed=True))
        verification[method]=report
        episodes.extend(rows)
        metadata=json.loads((root/f'manifest_{tasks[0]}.json').read_text())['settings']['model']
        models[method]={k:metadata[k] for k in ('revision','checkpoint_prefix','conditioning',
            'action_horizon','n_action_steps','denoising_steps','source_provenance')}
        models[method]['repo']=metadata['download_manifest']['repo']
        models[method]['weight_proxy_used']=metadata['download_manifest']['weight_proxy_used']
        models[method]['checkpoint_files_verified']=metadata['checkpoint_files_verified']
        for task in tasks:
            group=[r for r in rows if r['task']==task]
            checks={}
            for row in group:
                events=[json.loads(line) for line in
                    (root/task/str(row['seed'])/method/'events.jsonl').read_text().splitlines()]
                final=next(e['observation'] for e in events if e['kind']=='final_observation')
                for name,value in final['predicates'].items():
                    if name=='task_success' or name.startswith(('inside:','started:','finished:','in:')):
                        entry=checks.setdefault(name,dict(observed=0,true=0))
                        entry['observed']+=1
                        entry['true']+=bool(value)
            terminal_checks.append(dict(method=method,task=task,predicates=checks))
            results.append(dict(version=root.name,method=method,task=task,episodes=len(group),
                successes=sum(r['success'] for r in group),
                success_rate=sum(r['success'] for r in group)/len(group),
                episodes_with_vla=sum(r['vla_actions']>0 for r in group),
                vla_skill_calls=0,vla_subgoal_successes=0,
                vla_actions=sum(r['vla_actions'] for r in group),
                environment_steps=sum(r['environment_steps'] for r in group)))
    report=dict(base)
    report.update(seeds=seeds,paired_initial_scenes=True,
        success_criterion='Unmodified official RoboCasa task predicate',
        prior_report=str(args.base_report.resolve()),
        prior_report_sha256=hashlib.sha256(args.base_report.read_bytes()).hexdigest(),
        results=results,models=models,verification=verification,
        success_replays=success_replays,
        terminal_checks=terminal_checks,
        evaluation_protocol={
            'split':'target','seeds':seeds,'paired_initial_scenes':True,
            'horizon_source':'RoboCasa COMPOSITE_TASK_DATASETS, unchanged from prior comparison',
            'horizons':{'GetToastedBread':3000,'PrepareCoffee':1800,'RecycleBottlesByType':2850},
            'upstream_example_horizon_multiplier':1.5,'this_comparison_horizon_multiplier':1.0,
            'note':'The upstream OpenPI example allows 1.5 times the registry horizon; this run retains the prior comparison budgets.'},
        vla_skill_metrics_scope=base['vla_skill_metrics_scope'],
        training_scope={
            'direct_pi05_human300':{'publisher':'RoboCasa team','training':'Human300 multi-task adaptation',
                'GetToastedBread':'seen in training','PrepareCoffee':'seen in training',
                'RecycleBottlesByType':'unseen task; no target-group posttraining'},
            'direct_pi05_bottle_finetuned':{'publisher':'singhh5050 (third party)',
                'training':'4000 updates on 1344 RecycleBottlesByType episodes, human and synthetic',
                'arm':'action_only, selected before evaluation',
                'evaluation_prompt':'original task instruction; no added subtask caption',
                'GetToastedBread':'not evaluated','PrepareCoffee':'not evaluated'}},
        source_runs={**base['source_runs'],**{method:str(root.resolve()) for root,method,_ in runs}})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'comparison_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    labels={'direct':'Direct SmolVLA',
            'direct_groot_n15_posttrained':'Direct GR00T N1.5 (target-group posttrained)',
            'direct_pi05_human300':'Direct pi0.5 (official Human300)',
            'direct_pi05_bottle_finetuned':'Direct pi0.5 (third-party bottle fine-tune)'}
    wide={}
    for row in results:
        method=row['method']
        label=(f"Astra + Harness {row['version'].split('_')[0]}"
               if method=='harness_subagent' else labels[method])
        entry=wide.setdefault((row['version'],method),{'method':label,
            'GetToastedBread':'not evaluated','PrepareCoffee':'not evaluated',
            'RecycleBottlesByType':'not evaluated'})
        entry[row['task']]=f"{row['successes']}/{row['episodes']} ({row['success_rate']:.0%})"
    for name,rows in [('comparison',results),('comparison_table',list(wide.values())),('pi05_episodes',episodes)]:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (args.output/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    print(json.dumps({'results':results[-4:],'verification':verification},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
