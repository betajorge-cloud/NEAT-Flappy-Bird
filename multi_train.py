import os
import subprocess
import sys

"""
Run multiple robust trainings sequentially with different random seeds.
Each run will set environment variables SEED and MODEL_SUFFIX so outputs are
saved as best_net_robust_<suffix>.pickle in models/.

Usage: python multi_train.py [count]
"""

def main():
    count = 5
    if len(sys.argv) > 1:
        try:
            count = int(sys.argv[1])
        except Exception:
            pass

    for i in range(count):
        suffix = f'seed{i+1}'
        env = os.environ.copy()
        env['SEED'] = str(1000 + i)
        env['MODEL_SUFFIX'] = suffix
        print('Starting train_robust run', i+1, 'suffix=', suffix)
        subprocess.run([sys.executable, 'train_robust.py', '50'], env=env, check=True)

if __name__ == '__main__':
    main()
