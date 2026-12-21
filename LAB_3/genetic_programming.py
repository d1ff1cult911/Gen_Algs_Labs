
import numpy as np

from expressions import (
    get_all_paths,
    get_subtree,
    random_tree,
    replace_subtree,
)
from fitness import calculate_fitness


class GeneticProgramming:
    def __init__(
        self,
        x,
        y,
        seed=42,
        population_size=100,
        generations=100,
        max_depth=6,
        tournament_size=5,
        elite_size=2,
        crossover_rate=0.8,
        mutation_rate=0.2,
    ):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.rng = np.random.default_rng(seed)

        self.population_size = population_size
        self.generations = generations
        self.max_depth = max_depth
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate

        self.population = []
        self.history = []

    def initialize_population(self):
        self.population = []

        for i in range(self.population_size):
            method = "full" if i % 2 == 0 else "grow"
            depth = int(self.rng.integers(2, self.max_depth + 1))
            self.population.append(
                random_tree(self.rng, depth, method)
            )

    def evaluate_population(self):
        return [
            calculate_fitness(individual, self.x, self.y)
            for individual in self.population
        ]

    def tournament_selection(self, fitness_values):
        indices = self.rng.integers(
            0,
            self.population_size,
            size=self.tournament_size,
        )
        best_index = min(indices, key=lambda i: fitness_values[i])
        return self.population[best_index].clone()

    def crossover(self, parent1, parent2):
        paths1 = get_all_paths(parent1)
        paths2 = get_all_paths(parent2)

        path1 = paths1[int(self.rng.integers(len(paths1)))]
        path2 = paths2[int(self.rng.integers(len(paths2)))]

        subtree1 = get_subtree(parent1, path1)
        subtree2 = get_subtree(parent2, path2)

        child1 = replace_subtree(parent1, path1, subtree2)
        child2 = replace_subtree(parent2, path2, subtree1)

        if child1.depth() <= self.max_depth:
            parent1 = child1

        if child2.depth() <= self.max_depth:
            parent2 = child2

        return parent1, parent2

    def mutate(self, individual):
        paths = get_all_paths(individual)
        path = paths[int(self.rng.integers(len(paths)))]

        remaining_depth = self.max_depth - len(path)
        if remaining_depth < 1:
            return individual

        new_subtree = random_tree(
            self.rng,
            max_depth=min(remaining_depth, 3),
            method="grow",
        )

        mutated = replace_subtree(
            individual,
            path,
            new_subtree,
        )

        if mutated.depth() <= self.max_depth:
            return mutated

        return individual

    def run(self):
        self.initialize_population()
        self.history = []

        for generation in range(self.generations):
            fitness_values = self.evaluate_population()

            sorted_indices = np.argsort(fitness_values)
            best_index = int(sorted_indices[0])
            best_fitness = float(fitness_values[best_index])

            self.history.append(best_fitness)

            new_population = [
                self.population[int(index)].clone()
                for index in sorted_indices[:self.elite_size]
            ]

            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(fitness_values)
                parent2 = self.tournament_selection(fitness_values)

                if self.rng.random() < self.crossover_rate:
                    child1, child2 = self.crossover(parent1, parent2)
                else:
                    child1, child2 = parent1, parent2

                if self.rng.random() < self.mutation_rate:
                    child1 = self.mutate(child1)

                if self.rng.random() < self.mutation_rate:
                    child2 = self.mutate(child2)

                new_population.append(child1)

                if len(new_population) < self.population_size:
                    new_population.append(child2)

            self.population = new_population

        fitness_values = self.evaluate_population()
        best_index = int(np.argmin(fitness_values))
        best_individual = self.population[best_index].clone()

        self.history.append(float(fitness_values[best_index]))

        return best_individual, self.history
