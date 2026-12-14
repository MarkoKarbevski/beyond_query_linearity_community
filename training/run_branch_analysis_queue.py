import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_index(output, jobs, state):
    lines = ['# Query branch distributions', '',
             'Analysis of completed 20k-step checkpoints on the same 16 validation sequences of 1,024 tokens. '
             'Per-token L2 norms and per-sequence Frobenius norms are recorded separately. Inference uses CPU FP32; training is unchanged.', '',
             '**Important:** finished fixed-identity models have s = 1, not a learned scale vector. '
             'Learned-s analyses appear only after those training runs finish. The nonlinear output norm is LayerNorm; RMSNorm is at its input.', '',
             '| Model | Analysis status | Report |', '|---|---|---|']
    for job in jobs:
        name = job['name']
        status = state['jobs'][name]
        link = f'[Plots and measurements]({name}/report.md)' if status == 'complete' else 'Awaiting trained checkpoint'
        lines.append(f'| {name} | {status} | {link} |')
    lines += ['', 'A branch magnitude share above 0.5 means the linear/identity branch has the larger norm. '
              'It does not show which branch improves predictions; that requires interventions or ablations. '
              'The requested ratio is not a fraction of the norm of the combined query.', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def run(args):
    jobs = json.loads(args.jobs.read_text())
    if any(Path(j['name']).name != j['name'] for j in jobs):
        raise ValueError('Job names must be directory names without path separators')
    args.output.mkdir(parents=True, exist_ok=True)
    state = dict(status='running', jobs={j['name']: 'pending' for j in jobs})
    state_path = args.output / 'analysis_queue_status.json'

    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary = state_path.with_suffix('.json.partial')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)
        write_index(args.output, jobs, state)

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '-1'
    env['OMP_NUM_THREADS'] = str(args.threads)
    script = Path(__file__).with_name('inspect_query_branches.py')
    try:
        save()
        waiting_logged = False
        while True:
            for job in jobs:
                name = job['name']
                if state['jobs'][name] == 'complete':
                    continue
                output = args.output / name
                report = output / 'report.md'
                manifest = output / 'analysis.json'
                if report.exists() and manifest.exists():
                    saved = json.loads(manifest.read_text())
                    if saved['checkpoint'] != str(Path(job['checkpoint']).resolve()) or saved['checkpoint_step'] != 20000:
                        raise ValueError('Existing analysis does not match requested checkpoint')
                    state['jobs'][name] = 'complete'
                    save()
                    continue
                if not Path(job['completion_file']).exists():
                    queue = json.loads(Path(job['queue_status']).read_text())
                    if queue['status'] == 'failed':
                        raise RuntimeError(f'Training queue failed for {name}: {queue.get("error")}')
                    continue
                result = json.loads(Path(job['completion_file']).read_text())
                if result['status'] != 'complete' or result['step'] != 20000:
                    raise ValueError('Expected completed 20k training result')
                state['jobs'][name] = 'running'
                state['status'] = 'running'
                save()
                command = [sys.executable, '-u', str(script), '--checkpoint', job['checkpoint'],
                           '--data', str(args.data), '--output', str(output), '--threads', str(args.threads)]
                print('Starting analysis', name, flush=True)
                subprocess.run(command, env=env, cwd=script.resolve().parents[1], check=True)
                state['jobs'][name] = 'complete'
                save()
                waiting_logged = False
            if all(v == 'complete' for v in state['jobs'].values()):
                state['status'] = 'complete'
                save()
                return
            state['status'] = 'waiting_for_trained_checkpoints'
            save()
            if not waiting_logged:
                print('Waiting for trained checkpoints:', [k for k, v in state['jobs'].items() if v != 'complete'], flush=True)
                waiting_logged = True
            time.sleep(30)
    except Exception as error:
        state.update(status='failed', error=str(error))
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
