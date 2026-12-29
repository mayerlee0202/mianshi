#!/usr/bin/env python3
"""Run Phase-2 schema-intervention inference for both E12 models on 4 unseen Structured instructions."""
import json, os, queue, shutil, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'schema_intervention'
LOGS = E / 'logs'
RUNS = ROOT / 'v8/runs/e12_eval'
MODELS = {'paired': ROOT / 'v8/runs/full_e12_paired_s42/checkpoint-432',
          'control': ROOT / 'v8/runs/full_e12_control_s42/checkpoint-432'}


def main():
    mf = json.loads((OUT / 'manifest_freeze.json').read_text())
    tasks = []
    for arm in ('paired', 'control'):
        for key, info in sorted(mf['files'].items()):
            run_name = f'{arm}_schema_{info["original_instruction_id"]}'
            tasks.append({'run_name': run_name, 'arm': arm, 'manifest_key': key,
                          'manifest': str(ROOT / info['path']), 'manifest_sha256': info['sha256'],
                          'adapter': str(MODELS[arm]), 'out_dir': str(RUNS / run_name),
                          'original_instruction_id': info['original_instruction_id']})
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    results = []; lock = threading.Lock()

    def worker(gpu):
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = gpu; env['PYTHONPATH'] = str(ROOT)
        while True:
            try:
                t = q.get_nowait()
            except queue.Empty:
                return
            out = Path(t['out_dir'])
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            log = LOGS / f"{t['run_name']}_stdout.txt"; rc = LOGS / f"{t['run_name']}.rc"
            cmd = [sys.executable, str(ROOT / 'scripts/run_inference.py'), '--manifest', t['manifest'], '--out-dir', str(out),
                   '--experiment', f"e12_{t['run_name']}", '--model', str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'),
                   '--adapter', t['adapter'], '--record-prompt', '--max-new-tokens', '512', '--device', 'cuda:0',
                   '--attn-implementation', 'sdpa']
            t0 = time.time()
            with open(log, 'w', encoding='utf-8') as lf:
                p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc.write_text(str(p.returncode) + '\n')
            with lock:
                results.append({**t, 'gpu': gpu, 'rc': p.returncode, 'elapsed_s': round(time.time() - t0, 2),
                                'log': str(log.relative_to(ROOT))})
                status = {'schema': 'e12_schema_launch_status_v1', 'status': 'running', 'total': len(tasks),
                          'done': len(results), 'results': sorted(results, key=lambda x: x['run_name'])}
                (OUT / 'launch_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
            q.task_done()

    threads = []
    for gpu in ('2', '3'):
        for _ in range(3):
            th = threading.Thread(target=worker, args=(gpu,)); th.start(); threads.append(th)
    for th in threads:
        th.join()
    failed = [r for r in results if r['rc'] != 0]
    status = {'schema': 'e12_schema_launch_status_v1', 'status': 'complete' if not failed else 'failed',
              'total': len(tasks), 'done': len(results), 'failed': failed,
              'results': sorted(results, key=lambda x: x['run_name'])}
    (OUT / 'launch_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': status['status'], 'done': len(results), 'failed': [r['run_name'] for r in failed]}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
