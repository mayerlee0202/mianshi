#!/usr/bin/env python3
"""Run held-out instruction inference for both E12 arms, queued with 3 workers per GPU."""
import json, os, queue, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
EVAL = ROOT / 'v8/reports/e12_eval'
LOGS = EVAL / 'logs'
RUNS = ROOT / 'v8/runs/e12_eval'
MODELS = {'paired': {'adapter': ROOT / 'v8/runs/full_e12_paired_s42/checkpoint-432'},
          'control': {'adapter': ROOT / 'v8/runs/full_e12_control_s42/checkpoint-432'}}


def main():
    freeze = json.loads((EVAL / 'manifest_freeze.json').read_text())
    held = freeze['heldout_manifests']
    tasks = []
    # run structured runs first, then direct
    for mode in ('structured', 'direct'):
        for arm in ('paired', 'control'):
            for h in held:
                if h['mode'] != mode:
                    continue
                iid = h['instruction_id']
                run_name = f'{arm}_heldout_{iid}'
                manifest = ROOT / h['path']
                out_dir = RUNS / run_name
                tasks.append({'run_name': run_name, 'arm': arm, 'mode': mode, 'instruction_id': iid,
                              'manifest': str(manifest), 'manifest_sha256': h['sha256'],
                              'adapter': str(MODELS[arm]['adapter']), 'out_dir': str(out_dir)})
    q = queue.Queue()
    for t in tasks:
        q.put(t)
    results = []
    lock = threading.Lock()
    stop = threading.Event()

    def worker(gpu):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu
        env['PYTHONPATH'] = str(ROOT)
        while not stop.is_set():
            try:
                t = q.get_nowait()
            except queue.Empty:
                return
            out = Path(t['out_dir'])
            if out.exists():
                # fresh run only; remove any stale partial output (never weights from formal train)
                import shutil
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            log_path = LOGS / f"{t['run_name']}_stdout.txt"
            rc_path = LOGS / f"{t['run_name']}.rc"
            cmd = [sys.executable, str(ROOT / 'scripts/run_inference.py'), '--manifest', t['manifest'], '--out-dir', str(out),
                   '--experiment', f"e12_{t['run_name']}", '--model', str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'),
                   '--adapter', t['adapter'], '--record-prompt', '--max-new-tokens', '512', '--device', 'cuda:0',
                   '--attn-implementation', 'sdpa']
            t0 = time.time()
            with open(log_path, 'w', encoding='utf-8') as lf:
                p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc_path.write_text(str(p.returncode) + '\n')
            with lock:
                results.append({**t, 'gpu': gpu, 'rc': p.returncode, 'elapsed_s': round(time.time() - t0, 2),
                                'log': str(log_path.relative_to(ROOT))})
                meta_path = EVAL / 'heldout_launch_status.json'
                meta_path.write_text(json.dumps({'status': 'running' if not q.empty() else 'complete', 'total': len(tasks),
                                                 'done': len(results), 'results': sorted(results, key=lambda x: x['run_name'])},
                                                ensure_ascii=False, indent=2) + '\n')
            q.task_done()

    threads = []
    for gpu in ('2', '3'):
        for _ in range(3):
            th = threading.Thread(target=worker, args=(gpu,), daemon=False)
            th.start(); threads.append(th)
    for th in threads:
        th.join()
    failed = [r for r in results if r['rc'] != 0]
    status = {'schema': 'e12_heldout_launch_status_v1', 'status': 'complete' if not failed else 'failed',
              'total': len(tasks), 'done': len(results), 'failed': failed,
              'results': sorted(results, key=lambda x: x['run_name'])}
    (EVAL / 'heldout_launch_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': status['status'], 'done': len(results), 'failed': [r['run_name'] for r in failed]}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
