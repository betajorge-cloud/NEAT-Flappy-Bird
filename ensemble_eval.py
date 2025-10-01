import os
import pickle
import random
from pathlib import Path

"""
Evaluate an ensemble of neat.nn.FeedForwardNetwork models by averaging outputs.
Place multiple network pickles in `models/` with names like best_net_*.pickle

Usage: python ensemble_eval.py [N]
"""

MODELS_DIR = Path(__file__).parent / 'models'


def load_nets():
    nets = []
    if not MODELS_DIR.exists():
        print('No models directory found')
        return nets
    for p in MODELS_DIR.glob('best_net*.pickle'):
        try:
            with open(p, 'rb') as f:
                nets.append(pickle.load(f))
        except Exception as e:
            print('Failed to load', p, e)
    return nets


def run_episode(nets, max_steps=10000):
    # Minimal reproduction of the environment using same inputs
    bird_y = 350
    bird_x = 230
    bird_vel = 0
    pipes = [{'x': 700, 'height': random.randrange(50, 450), 'GAP': 200}]
    score = 0
    steps = 0
    while steps < max_steps:
        steps += 1
        pipe = pipes[0]
        inputs = (bird_y, abs(bird_y - pipe['height']), abs(bird_y - (pipe['height'] + pipe['GAP'])))
        # average ensemble outputs
        outs = [net.activate(inputs)[0] for net in nets]
        avg = sum(outs) / len(outs)
        if avg > 0.5:
            bird_vel = -10.5
        # move bird
        bird_vel += 3 * 1  # simplified physics
        bird_y += bird_vel
        # move pipes
        for p in pipes:
            p['x'] -= 5
        if pipes[0]['x'] + 52 < 0:
            pipes.pop(0)
            pipes.append({'x': 600, 'height': random.randrange(50, 450), 'GAP': 200})
            score += 1
        if bird_y + 28 >= 730 or bird_y < -50:
            return score
    return score


def main():
    import sys
    n = 50
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except Exception:
            pass

    nets = load_nets()
    if not nets:
        print('No networks found in models/')
        return

    scores = []
    for i in range(n):
        s = run_episode(nets)
        scores.append(s)
        print(f'Episode {i+1}/{n}: score={s}')

    print('Mean:', sum(scores)/len(scores))
    print('Max:', max(scores))
    print('Min:', min(scores))


if __name__ == '__main__':
    main()
