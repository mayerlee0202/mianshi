#!/usr/bin/env python3
import hashlib, json
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi'); C = ROOT/'v8/configs'; REP = ROOT/'v8/reports/e12_stability'
def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def main():
    REP.mkdir(parents=True, exist_ok=True)
    files = {}
    for seed in (123, 2025):
        for arm, base_name in [('paired', 'e12_paired_s42.json'), ('control', 'e12_control_s42.json')]:
            cfg = json.loads((C / base_name).read_text())
            cfg['seed_stability'] = True
            cfg['status'] = 'SEED_STABILITY_TRAINING_AUTHORIZED_FORMAL'
            cfg['authorization'] = {'formal_training': True, 'scope': f'seed{seed} stability arm only', 'no_weight_upload': True}
            cfg['hyperparameters']['seed'] = seed
            cfg['hyperparameters']['data_seed'] = seed
            cfg['smoke']['authorized'] = False
            cfg['smoke']['note'] = 'Smoke already completed on seed42; seed stability uses fresh base formal training only.'
            cfg['smoke']['command'] = None
            cfg['smoke']['output_dir'] = None
            cfg['formal_plan']['authorized'] = True
            tag = 'paired' if arm == 'paired' else 'control'
            cfg['formal_plan']['output_dir'] = f"v8/runs/full_e12_{tag}_s{seed}"
            cfg['formal_plan']['note'] = f'Fresh base + fresh LoRA, seed{seed}, 2 epochs, 432 optimizer steps, identical frozen E12 data/config as seed42 except seed/data_seed/output_dir.'
            name = f'e12_{tag}_s{seed}.json'
            (C / name).write_text(json.dumps(cfg, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            files[name] = {'sha256': sha(C / name), 'seed': seed, 'arm': tag, 'output_dir': cfg['formal_plan']['output_dir']}
    freeze = {'schema': 'e12_seed_stability_config_freeze_v1', 'status': 'SEED123_2025_CONFIGS_FROZEN',
              'base': {'paired': 'v8/configs/e12_paired_s42.json', 'control': 'v8/configs/e12_control_s42.json',
                       'note': 'Frozen seed42 hyperparameters/data/loss unchanged; only seed, data_seed, output dir, and seed-stability authorization differ.'},
              'configs': files, 'seeds': [123, 2025], 'arms': ['E12_PAIRED', 'E12_CONTROL']}
    (REP / 'seed_config_freeze.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'status': freeze['status'], 'configs': files}, ensure_ascii=False))
if __name__ == '__main__': main()
