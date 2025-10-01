import pickle
import neat
import os
import random

"""
Headless evaluator for the trained NEAT FeedForwardNetwork stored in best.pickle.
This script simulates N episodes using the same environment logic as flappy_bird, but
without rendering (no pygame). It expects `best.pickle` to be a neat.nn.FeedForwardNetwork
object (as produced by the training script in this repo).

Usage: python use_model.py [N]
"""


class DummyPipe:
    def __init__(self, x):
        self.x = x
        self.GAP = 200
        self.PIPE_TOP = None
        self.PIPE_BOTTOM = None
        self.set_height()

    def set_height(self):
        self.height = random.randrange(50, 450)
        self.top = self.height
        self.bottom = self.height + self.GAP


class DummyBird:
    def __init__(self):
        self.x = 230
        self.y = 350
        self.vel = 0
        self.tick_count = 0
        self.height = self.y

    def jump(self):
        self.vel = -10.5
        self.tick_count = 0
        self.height = self.y

    def move(self):
        self.tick_count += 1
        displacement = self.vel*(self.tick_count) + 0.5*(3)*(self.tick_count)**2
        if displacement >= 16:
            displacement = (displacement/abs(displacement)) * 16
        if displacement < 0:
            displacement -= 2
        self.y = self.y + displacement


def run_episode(net, max_steps=10000):
    bird = DummyBird()
    pipes = [DummyPipe(700)]
    score = 0
    steps = 0
    while steps < max_steps:
        steps += 1
        # choose pipe index
        pipe_ind = 0
        if len(pipes) > 1 and bird.x > pipes[0].x + 52:  # pipe width approx
            pipe_ind = 1

        # prepare inputs similar to training
        inputs = (bird.y, abs(bird.y - pipes[pipe_ind].height), abs(bird.y - pipes[pipe_ind].bottom))
        output = net.activate(inputs)
        if output[0] > 0.5:
            bird.jump()

        bird.move()

        # move pipes
        rem = []
        add_pipe = False
        for pipe in pipes:
            pipe.x -= 5
            # collision simplification: if bird y out of bounds
            if bird.y + 28 >= 730 or bird.y < -50:
                return score
            if pipe.x + 52 < 0:
                rem.append(pipe)
            if not getattr(pipe, 'passed', False) and pipe.x < bird.x:
                pipe.passed = True
                add_pipe = True

        if add_pipe:
            score += 1
            pipes.append(DummyPipe(600))

        for r in rem:
            try:
                pipes.remove(r)
            except ValueError:
                pass

    return score


def load_net(path):
    with open(path, 'rb') as f:
        net = pickle.load(f)
    return net


def main():
    import sys
    n = 10
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except Exception:
            pass

    path = os.path.join(os.path.dirname(__file__), 'best.pickle')
    if not os.path.exists(path):
        print('best.pickle not found in project root')
        return

    net = load_net(path)
    scores = []
    for i in range(n):
        s = run_episode(net)
        scores.append(s)
        print(f'Episode {i+1}/{n}: score={s}')

    print('Summary: N=', n)
    print('Mean score:', sum(scores)/len(scores))
    print('Max score:', max(scores))
    print('Min score:', min(scores))


if __name__ == '__main__':
    main()
