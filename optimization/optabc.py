import random

class OptABC:
    def __init__(self, population_size=20, iterations=30):
        self.population_size = population_size
        self.iterations = iterations

    def initialize_population(self):
        population = []

        for _ in range(self.population_size):
            candidate = {
                'learning_rate': random.uniform(1e-5, 1e-3),
                'dropout': random.uniform(0.2, 0.6),
                'batch_size': random.choice([8, 16, 32])
            }

            population.append(candidate)

        return population

    def optimize(self):
        population = self.initialize_population()

        best_candidate = population[0]

        return best_candidate