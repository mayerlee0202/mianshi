#!/usr/bin/env python3
"""Wait for sufficient GPU memory, then run the four seed-stability formal trainings (fresh base, 432 steps each)."""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi'); REP = ROOT/'v8/reports/e12_stability'; LOGS = REP/'logs'; RUNS = ROOT/'v8/runs'
CONFIG = REP/'seed_config_freeze.json'
POLL = 60
THRESH = {'paired': 27000, 'control': 30000}  # MiB free threshold

def gpu_free():
    out = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader'], text=True)
    d = {}
    for line in out.strip().splitlines():
        idx, used, total = [x.strip() for x in line.split(',')]
        d[int(idx)] = int(total.replace(' MiB','')) - int(used.replace(' MiB',''))
    return d

def main():
    cfg = json.loads(CONFIG.read_text())
    tasks = []
    for name, info in sorted(cfg['configs'].items()):
        tasks.append({'name': name, 'seed': info['seed'], 'arm': info['arm'], 'output_dir': str(ROOT/info['output_dir']),
                      'run_name': Path(info['output_dir']).name, 'attempt': 0, 'status': 'pending'})
    active = {}  # gpu -> task
    results = []
    running = threading.Semaphore(4)

    def write_status():
        data = {'schema': 'e12_seed_training_queue_status_v1', 'status': 'complete' if all(t['status']=='complete' for t in tasks) else 'waiting_or_running',
                'tasks': tasks, 'active_gpus': {str(g): t['run_name'] for g, t in active.items()},
                'results': sorted(results, key=lambda x: x['run_name']), 'poll_seconds': POLL}
        (REP/'seed_training_queue_status.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

    def watch(gpu, task):
        log = LOGS/f"{task['run_name']}_stdout.txt"; rc = LOGS/f"{task['run_name']}.rc"
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = str(gpu); env['PYTHONPATH'] = str(ROOT)
        cmd = [sys.executable, str(ROOT/'v8/scripts/train_e12.py'), '--arm', task['arm'], '--phase', 'full', '--allow-full-training',
               '--seed', str(task['seed']), '--data-seed', str(task['seed']), '--output-dir', task['output_dir']]
        t0 = time.time()
        with open(log, 'w', encoding='utf-8') as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc.write_text(str(p.returncode)+'\n')
        txt = log.read_text(errors='replace')
        oom = ('CUDA out of memory' in txt) or ('OutOfMemoryError' in txt)
        with running:
            active.pop(gpu, None)
            task['attempt'] += 1
            task['gpu'] = gpu; task['rc'] = p.returncode; task['elapsed_s'] = round(time.time()-t0, 2)
            task['log'] = str(log.relative_to(ROOT)); task['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
            if p.returncode == 0:
                task['status'] = 'complete'
            elif oom and task['attempt'] < 2:
                task['status'] = 'pending_retry_after_oom'
            else:
                task['status'] = 'failed'
            results.append({k: task.get(k) for k in ('run_name','arm','seed','gpu','rc','elapsed_s','status','attempt','finished_at')})
            write_status()

    while True:
        free = gpu_free()
        write_status()
        all_done = True
        for t in tasks:
            if t['status'] == 'complete':
                continue
            all_done = False
            if t['status'] in ('pending', 'pending_retry_after_oom') and len(active) < 4:
                # choose GPU with enough free memory and no active training
                candidates = [g for g, fr in free.items() if g not in active and fr >= THRESH[t['arm']]]
                if candidates:
                    g = max(candidates, key=lambda x: free[x])
                    t['status'] = 'running'; active[g] = t
                    th = threading.Thread(target=watch, args=(g, t), daemon=True); th.start()
                    free[g] = 0
        write_status()
        if all_done and not active:
            break
        time.sleep(POLL)
    status = {'schema': 'e12_seed_training_queue_status_v1', 'status': 'complete' if all(t['status']=='complete' for t in tasks) else 'failed',
              'tasks': tasks, 'results': sorted(results, key=lambda x: x['run_name'])}
    (REP/'seed_training_queue_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status': status['status'], 'tasks': [{k:t.get(k) for k in ('run_name','status','rc','elapsed_s')} for t in tasks]}, ensure_ascii=False))
    if status['status'] != 'complete':
        raise SystemExit(1)

if __name__ == '__main__':
    main()
