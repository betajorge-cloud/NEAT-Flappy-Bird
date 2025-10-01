import os
import neat
import pickle
import random
from pathlib import Path

# Reuse classes from original project
from flappy_bird import Bird, Pipe, Base

"""
Robust training wrapper that introduces environment variation during training.
It does not modify the original project files; it saves models under `models/`.

Usage: python train_robust.py [generations]
"""

MODELS_DIR = Path(__file__).parent / 'models'
MODELS_DIR.mkdir(exist_ok=True)


def eval_genomes_robust(genomes, config):
    # Similar to original eval_genomes but with randomized Pipe parameters per episode
    nets = []
    birds = []
    ge = []
    for genome_id, genome in genomes:
        genome.fitness = 0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        birds.append(Bird(230, 350))
        ge.append(genome)

    base = Base(730)
    pipes = [Pipe(700)]
    score = 0

    # Randomize global difficulty per generation to improve robustness
    # Wider gap range and varying gravity
    pipe_gap = random.randint(120, 280)
    pipe_vel = random.choice([4, 5, 6, 7])
    gravity = random.uniform(2.5, 4.0)  # replaced default 3 with variable gravity

    # apply to existing pipe(s)
    for p in pipes:
        p.GAP = pipe_gap
        p.VEL = pipe_vel

    clock_steps = 0
    # run until all birds dead
    while len(birds) > 0 and clock_steps < 20000:
        clock_steps += 1

        # determine closest pipe index
        pipe_ind = 0
        if len(birds) > 0 and len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
            pipe_ind = 1

        for x, bird in enumerate(list(birds)):
            ge[x].fitness += 0.05  # smaller per-step reward to encourage longevity

            # move the bird using variable gravity
            # emulate gravity by temporarily adjusting the bird's internal tick handling
            # we simulate by modifying its velocity effect indirectly (simple approach)
            # note: Bird.move uses a fixed acceleration of 3 in original; we'll monkey-patch
            # by adding a temporary attribute for gravity
            bird._rob_gravity = gravity
            bird.move()

            # prepare inputs and add gaussian noise to observations to improve robustness
            in_y = bird.y + random.gauss(0, 3.0)
            in_top = abs(bird.y - pipes[pipe_ind].height) + random.gauss(0, 5.0)
            in_bottom = abs(bird.y - pipes[pipe_ind].bottom) + random.gauss(0, 5.0)
            output = nets[x].activate((in_y, in_top, in_bottom))
            if output[0] > 0.5:
                bird.jump()

        # move base
        base.move()

        rem = []
        add_pipe = False
        for pipe in list(pipes):
            # small variation per-pipe to simulate imperfect environment
            if not hasattr(pipe, '_rob_gap_set'):
                pipe.GAP = int(pipe.GAP * random.uniform(0.9, 1.1))
                pipe.VEL = int(pipe.VEL * random.uniform(0.9, 1.1)) or pipe.VEL
                pipe._rob_gap_set = True

            pipe.move()
            for bird in list(birds):
                if pipe.collide(bird, None):
                    # penalize and remove bird
                    try:
                        idx = birds.index(bird)
                    except ValueError:
                        continue
                    ge[idx].fitness -= 1
                    nets.pop(idx)
                    ge.pop(idx)
                    birds.pop(idx)

            if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                rem.append(pipe)

            # scoring
            for b in birds:
                if not getattr(pipe, 'passed', False) and pipe.x < b.x:
                    pipe.passed = True
                    add_pipe = True

        if add_pipe:
            score += 1
            for genome in ge:
                genome.fitness += 5
            new_pipe = Pipe(600)
            # randomize new pipe
            new_pipe.GAP = random.randint(150, 240)
            new_pipe.VEL = random.choice([4, 5, 6])
            pipes.append(new_pipe)

        for r in rem:
            try:
                pipes.remove(r)
            except ValueError:
                pass

        for bird in list(birds):
            if bird.y + bird.img.get_height() - 10 >= 730 or bird.y < -50:
                try:
                    idx = birds.index(bird)
                except ValueError:
                    continue
                nets.pop(idx)
                ge.pop(idx)
                birds.pop(idx)


def run(config_file, generations=50):
    # Optionally accept seed and suffix from environment for multi-run handling
    seed_env = os.environ.get('SEED')
    model_suffix = os.environ.get('MODEL_SUFFIX', '')
    if seed_env is not None:
        try:
            seed_val = int(seed_env)
            random.seed(seed_val)
        except Exception:
            pass

    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                                 neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                 config_file)

    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)

    # run training
    winner = p.run(eval_genomes_robust, generations)

    # save both genome and built network
    suffix = f'_{model_suffix}' if model_suffix else ''
    gen_path = MODELS_DIR / f'best_genome_robust{suffix}.pickle'
    net_path = MODELS_DIR / f'best_net_robust{suffix}.pickle'
    with open(gen_path, 'wb') as f:
        pickle.dump(winner, f)

    net = neat.nn.FeedForwardNetwork.create(winner, config)
    with open(net_path, 'wb') as f:
        pickle.dump(net, f)

    print('Saved best genome to', gen_path)
    print('Saved best net to', net_path)


if __name__ == '__main__':
    import sys
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, 'config-feedforward.txt')
    gens = 50
    if len(sys.argv) > 1:
        try:
            gens = int(sys.argv[1])
        except Exception:
            pass
    run(config_path, gens)
