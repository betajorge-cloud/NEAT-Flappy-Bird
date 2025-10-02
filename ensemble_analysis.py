import os
import pickle
import random
import csv
from pathlib import Path
import math
import matplotlib.pyplot as plt

MODELS_DIR = Path(__file__).parent / 'models'


def load_nets():
    nets = []
    paths = sorted(MODELS_DIR.glob('best_net_robust*.pickle'))
    for p in paths:
        try:
            with open(p, 'rb') as f:
                nets.append((p.name, pickle.load(f)))
        except Exception as e:
            print('Failed to load', p, e)
    return nets


def make_env():
    # lightweight environment objects
    class Bird:
        def __init__(self, x=230, y=350):
            self.x = x
            self.y = y
            self.vel = 0
            self.tick_count = 0
            self.height = y
            self.img_h = 24

        def jump(self):
            self.vel = -10.5
            self.tick_count = 0
            self.height = self.y

        def move(self):
            self.tick_count += 1
            displacement = self.vel * (self.tick_count) + 0.5 * (3) * (self.tick_count) ** 2
            if displacement >= 16:
                displacement = (displacement / abs(displacement)) * 16
            if displacement < 0:
                displacement -= 2
            self.y = self.y + displacement

    class Pipe:
        def __init__(self, x=700):
            self.x = x
            self.GAP = 200
            self.VEL = 5
            self.set_height()

        def set_height(self):
            self.height = random.randrange(50, 450)
            self.top = self.height
            self.bottom = self.height + self.GAP

        def move(self):
            self.x -= self.VEL

        def collide_simple(self, bird):
            pipe_w = 52
            bird_w = 34
            if bird.x + bird_w > self.x and bird.x < self.x + pipe_w:
                if bird.y < self.top or bird.y + bird.img_h > self.bottom:
                    return True
            return False

    class Base:
        def __init__(self, y=730):
            self.y = y
        def move(self):
            pass

    return Bird, Pipe, Base


def run_episode_policy(nets, weights, policy='avg', max_steps=10000):
    Bird, Pipe, Base = make_env()
    bird = Bird()
    base = Base()
    pipes = [Pipe()]
    score = 0
    steps = 0
    while steps < max_steps:
        steps += 1
        pipe_ind = 0
        if len(pipes) > 1 and bird.x > pipes[0].x + 52:
            pipe_ind = 1

        # prepare inputs
        inputs = (bird.y, abs(bird.y - pipes[pipe_ind].height), abs(bird.y - pipes[pipe_ind].bottom))
        outs = [net.activate(inputs)[0] for (_, net) in nets]

        action = False
        if policy == 'avg':
            if sum(outs) / len(outs) > 0.5:
                action = True
        elif policy == 'vote':
            votes = sum(1 for o in outs if o > 0.5)
            if votes > len(outs)/2:
                action = True
        elif policy == 'weighted':
            s = 0.0
            for (name, _), w, o in zip(nets, weights, outs):
                s += w * o
            if s > 0.5:
                action = True

        if action:
            bird.jump()

        bird.move()
        base.move()

        rem = []
        add_pipe = False
        for pipe in list(pipes):
            pipe.move()
            if pipe.collide_simple(bird):
                return score
            if pipe.x + 52 < 0:
                rem.append(pipe)
            if not getattr(pipe, 'passed', False) and pipe.x < bird.x:
                pipe.passed = True
                add_pipe = True

        if add_pipe:
            score += 1
            pipes.append(Pipe())

        for r in rem:
            try:
                pipes.remove(r)
            except ValueError:
                pass

        if bird.y + bird.img_h - 10 >= 730 or bird.y < -50:
            return score

    return score


def evaluate_individuals(nets, val_episodes=200):
    means = []
    for name, net in nets:
        scores = [run_episode_policy([(name, net)], [1.0], policy='avg') for _ in range(val_episodes)]
        mean = sum(scores)/len(scores)
        means.append((name, mean))
        print(f'Validation mean for {name}: {mean}')
    return means


def main():
    import sys
    N = 5000
    if len(sys.argv) > 1:
        try:
            N = int(sys.argv[1])
        except Exception:
            pass

    nets = load_nets()
    if not nets:
        print('No nets found in models/')
        return

    # validation to compute weights
    val = evaluate_individuals(nets, val_episodes=200)
    names = [n for n, _ in val]
    means = [m for _, m in val]
    total = sum(means) if sum(means) > 0 else 1.0
    weights = [m/total for m in means]
    print('Weights:', list(zip(names, weights)))

    # Run N episodes for each policy and save per-episode scores
    csv_path = Path('ensemble_results.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['episode', 'avg_score', 'vote_score', 'weighted_score'])
        results_avg = []
        results_vote = []
        results_weighted = []
        for i in range(N):
            sa = run_episode_policy(nets, weights, policy='avg')
            sv = run_episode_policy(nets, weights, policy='vote')
            sw = run_episode_policy(nets, weights, policy='weighted')
            writer.writerow([i+1, sa, sv, sw])
            results_avg.append(sa)
            results_vote.append(sv)
            results_weighted.append(sw)
            if (i+1) % 100 == 0:
                print(f'Completed {i+1}/{N}')

    # compute histograms and percentiles
    def save_stats(scores, prefix):
        import numpy as np
        arr = np.array(scores)
        pcts = [np.percentile(arr, q) for q in [0,1,5,10,25,50,75,90,95,99,100]]
        with open(f'{prefix}_percentiles.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['percentile','value'])
            for q, v in zip([0,1,5,10,25,50,75,90,95,99,100], pcts):
                writer.writerow([q, v])
        plt.figure()
        plt.hist(arr, bins=50)
        plt.title(prefix + ' score histogram')
        plt.xlabel('score')
        plt.ylabel('count')
        plt.savefig(prefix + '_hist.png')
        plt.close()

    save_stats(results_avg, 'avg')
    save_stats(results_vote, 'vote')
    save_stats(results_weighted, 'weighted')

    print('Saved CSV to', csv_path)
    print('Saved histograms and percentiles for each method')


if __name__ == '__main__':
    main()
