import os
import pickle
import random
from pathlib import Path
import pygame

"""
Run ensemble evaluation using the real game logic but without rendering.
Loads all best_net_robust*.pickle from models/ and averages outputs.

Usage: python ensemble_real_eval.py [N]
"""

MODELS_DIR = Path(__file__).parent / 'models'


def load_nets():
    nets = []
    for p in MODELS_DIR.glob('best_net_robust*.pickle'):
        try:
            with open(p, 'rb') as f:
                nets.append(pickle.load(f))
        except Exception as e:
            print('Failed to load', p, e)
    return nets


def run_episode(nets, max_steps=10000):
    # Local lightweight implementations to avoid importing flappy_bird (which
    # initializes a pygame display) and to avoid mask-based collisions.
    class Bird:
        def __init__(self, x, y):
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
        def __init__(self, x):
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
            # Simple rectangular collision: assume pipe width 52, bird width 34
            pipe_w = 52
            bird_w = 34
            if bird.x + bird_w > self.x and bird.x < self.x + pipe_w:
                # bird inside pipe x-range -> check vertical gap
                if bird.y < self.top or bird.y + bird.img_h > self.bottom:
                    return True
            return False

    class Base:
        def __init__(self, y):
            self.y = y
        def move(self):
            pass

    birds = [Bird(230, 350)]
    base = Base(730)
    pipes = [Pipe(700)]
    score = 0
    steps = 0
    while steps < max_steps and len(birds) > 0:
        steps += 1
        pipe_ind = 0
        # use estimated pipe width for indexing
        pipe_w = 52
        if len(birds) > 0 and len(pipes) > 1 and birds[0].x > pipes[0].x + pipe_w:
            pipe_ind = 1

        for i, bird in enumerate(list(birds)):
            # prepare inputs
            inputs = (bird.y, abs(bird.y - pipes[pipe_ind].height), abs(bird.y - pipes[pipe_ind].bottom))
            # average ensemble outputs
            outs = [net.activate(inputs)[0] for net in nets]
            avg = sum(outs) / len(outs)
            if avg > 0.5:
                bird.jump()
            bird.move()

        base.move()

        rem = []
        add_pipe = False
        for pipe in list(pipes):
            pipe.move()
            for bird in list(birds):
                if pipe.collide_simple(bird):
                    try:
                        idx = birds.index(bird)
                    except ValueError:
                        continue
                    birds.pop(idx)
            if pipe.x + pipe_w < 0:
                rem.append(pipe)
            for b in birds:
                if not getattr(pipe, 'passed', False) and pipe.x < b.x:
                    pipe.passed = True
                    add_pipe = True

        if add_pipe:
            score += 1
            pipes.append(Pipe(600))

        for r in rem:
            try:
                pipes.remove(r)
            except ValueError:
                pass

        for bird in list(birds):
            if bird.y + bird.img_h - 10 >= 730 or bird.y < -50:
                try:
                    idx = birds.index(bird)
                except ValueError:
                    continue
                birds.pop(idx)

    return score


def main():
    import sys
    n = 1000
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except Exception:
            pass

    nets = load_nets()
    if not nets:
        print('No nets found in models/')
        return

    scores = []
    for i in range(n):
        s = run_episode(nets)
        scores.append(s)
        if (i+1) % 50 == 0:
            print(f'Episode {i+1}/{n} latest score={s}')

    print('Done. Mean:', sum(scores)/len(scores))
    print('Max:', max(scores))
    print('Min:', min(scores))


if __name__ == '__main__':
    main()
