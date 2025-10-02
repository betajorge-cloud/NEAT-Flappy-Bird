import os
import neat
import random
from pathlib import Path
import pygame
from flappy_bird import Bird, Pipe, Base, WIN, draw_window, STAT_FONT

"""
Visual trainer: runs a short robust training loop with rendering so you can watch.
Usage: python visual_train_robust.py [generations]
"""

def eval_genomes_visual(genomes, config):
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

    clock = pygame.time.Clock()
    run = True
    while run and len(birds) > 0:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                pygame.quit()
                return

        pipe_ind = 0
        if len(birds) > 0:
            if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
                pipe_ind = 1

        for x, bird in enumerate(list(birds)):
            ge[x].fitness += 0.1
            bird.move()
            output = nets[x].activate((bird.y, abs(bird.y - pipes[pipe_ind].height), abs(bird.y - pipes[pipe_ind].bottom)))
            if output[0] > 0.5:
                bird.jump()

        base.move()

        rem = []
        add_pipe = False
        for pipe in list(pipes):
            pipe.move()
            for bird in list(birds):
                if pipe.collide(bird, WIN):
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
            for b in birds:
                if not getattr(pipe, 'passed', False) and pipe.x < b.x:
                    pipe.passed = True
                    add_pipe = True

        if add_pipe:
            score += 1
            for genome in ge:
                genome.fitness += 5
            pipes.append(Pipe(600))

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

        draw_window(WIN, birds, pipes, base, score, 1, 0)


def run_visual(config_file, generations=5):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                                 neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                 config_file)

    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)

    # Run for a small number of generations so we can watch
    winner = p.run(eval_genomes_visual, generations)


if __name__ == '__main__':
    import sys
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, 'config-feedforward.txt')
    gens = 5
    if len(sys.argv) > 1:
        try:
            gens = int(sys.argv[1])
        except Exception:
            pass
    run_visual(config_path, gens)
