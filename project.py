# Ferramenta de Evolução de Redes Neurais para testar aparecimento de modularidade
# Faculdade de Ciências da Universidade de Lisboa
# Cadeira: Vida Artificial
# autor: João Tomás Lourenço Correia, FC59797

import numpy as np
import os
import matplotlib.pyplot as plt
import networkx as nx

# Configurações Iniciais
POP_SIZE = int(input("Population size: "))
GENERATIONS = int(input("Number of generations: "))
INPUT_NEURONS = 2
HIDDEN_NEURONS = int(input("Number of neurons in the hidden layer: "))
OUTPUT_NEURONS = 2
MUTATION_RATE = 0.01
ELITISM = 0.2

# Guardar os resultados
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# A tarefa usada é de aproximação de vetores
# Como entrada na rede neural damos um vetor x de dimensão 2 com valores entre -1 e 1
# A saída desejada é o mesmo vetor x
class DistanceTask:
    def __init__(self, dim=INPUT_NEURONS, variable=False):
        self.dim = dim
        self.variable = variable
        self.target = self.sample()

    # Gera novo vetor
    def sample(self):
        return np.random.uniform(-1, 1, size=self.dim)

    # Calcula o fitness
    def evaluate(self, network):
        if self.variable:
            self.target = self.sample()
        x = self.target
        y = network.forward(x)
        return -float(np.linalg.norm(y - x))

# Genoma é usado para representar a topologia da rede neural
# Cada genoma tem 3 matrizes binárias que indicam as conexões entre camadas
# in_hidden: conexões entre neurónio da camada de entrada e camada oculta
# hidden_hidden: conexões entre neurónios da camada oculta
# hidden_out: conexões entre neurónios da camada oculta e camada de saída
# Nessas Matrizes, valor 1 indica a presença de uma conexão, 0 indica a ausência
class Genome:
    def __init__(self, I=INPUT_NEURONS, H=HIDDEN_NEURONS, O=OUTPUT_NEURONS):
        self.I, self.H, self.O = I, H, O
        self.in_hidden = np.random.randint(0, 2, (I, H))
        self.hidden_hidden = np.random.randint(0, 2, (H, H))
        self.hidden_out = np.random.randint(0, 2, (H, O))
        np.fill_diagonal(self.hidden_hidden, 0)

    def copy(self):
        g = Genome(self.I, self.H, self.O)
        g.in_hidden = self.in_hidden.copy()
        g.hidden_hidden = self.hidden_hidden.copy()
        g.hidden_out = self.hidden_out.copy()
        return g

    # Mutação por inverter alguns bits com probabilidade p
    def mutate(self, p=MUTATION_RATE):
        for M in (self.in_hidden, self.hidden_hidden, self.hidden_out):
            mask = np.random.rand(*M.shape) < p
            M[mask] ^= 1

    # Realiza crossover entre dois genomas
    def crossover(self, other):
        child = self.copy()
        for A, B in (
            (child.in_hidden, other.in_hidden),
            (child.hidden_hidden, other.hidden_hidden),
            (child.hidden_out, other.hidden_out),
        ):
            mask = np.random.rand(*A.shape) < 0.5
            A[mask] = B[mask]
        return child

    # Calcula a densidade da rede (neurônios ativos / total de neurônios)
    def density(self):
        active = self.in_hidden.sum() + self.hidden_hidden.sum() + self.hidden_out.sum()
        total = self.in_hidden.size + self.hidden_hidden.size + self.hidden_out.size
        return active / total

# A rede recebe um vetor de entrada e atravessa as camadas conforme as conexões definidas no genoma
# A tangente hiperbólica é usada como função de ativação
class NeuralNetwork:
    def __init__(self, genome):
        self.g = genome

    # Propaga a entrada pela rede conforme as conexões do genoma
    def forward(self, x):
        h = np.zeros(self.g.H)
        y = np.zeros(self.g.O)
        for i in range(self.g.I):
            for j in range(self.g.H):
                if self.g.in_hidden[i,j]: h[j] += x[i]
        for i in range(self.g.H):
            for j in range(self.g.H):
                if self.g.hidden_hidden[i,j]: h[j] += h[i]
        h = np.tanh(h)
        for i in range(self.g.H):
            for j in range(self.g.O):
                if self.g.hidden_out[i,j]: y[j] += h[i]
        return np.tanh(y)

# Um indivíduo é composto por um genoma e a rede neural correspondente
class Individual:
    def __init__(self, I=INPUT_NEURONS, H=HIDDEN_NEURONS, O=OUTPUT_NEURONS):
        self.genome = Genome(I,H,O)
        self.net = NeuralNetwork(self.genome)
        self.fitness = None

    # Avalia o indivíduo na tarefa dada
    def evaluate(self, task, penalize_density=False, beta=0.1):
        f = task.evaluate(self.net)
        if penalize_density: f -= beta*self.genome.density()
        self.fitness = float(f)
        return self.fitness

# Conjunto de indivíduos da mesma geração
class Population:
    def __init__(self, size=POP_SIZE, I=INPUT_NEURONS, H=HIDDEN_NEURONS, O=OUTPUT_NEURONS):
        self.individuals = [Individual(I,H,O) for _ in range(size)]

    # Avalia todos os indivíduos na tarefa dada
    def evaluate(self, task, penalize_density):
        for ind in self.individuals: ind.evaluate(task, penalize_density)

    # Seleciona os melhores indivíduos conforme a taxa de elitismo
    def select_elite(self, ratio=ELITISM):
        k = max(1,int(len(self.individuals)*ratio))
        self.individuals.sort(key=lambda x: x.fitness, reverse=True)
        self.individuals = self.individuals[:k]

    # Reproduz novos indivíduos até atingir o tamanho alvo
    def reproduce(self, target_size, mutation_rate=MUTATION_RATE):
        parents = self.individuals
        new_pop = list(parents)
        while len(new_pop)<target_size:
            p1,p2 = np.random.choice(parents,2,replace=False)
            g = p1.genome.crossover(p2.genome)
            g.mutate(mutation_rate)
            child = Individual(g.I,g.H,g.O)
            child.genome = g
            child.net = NeuralNetwork(g)
            new_pop.append(child)
        self.individuals = new_pop

# Classe que representa o processo evolutivo
class Evolution:
    def __init__(self, pop, task, penalize_density, elitism=ELITISM, mutation_rate=MUTATION_RATE):
        self.pop = pop
        self.task = task
        self.penalize_density = penalize_density
        self.elitism = elitism
        self.mutation_rate = mutation_rate

    # faz avaliação, seleção, reprodução e nova avaliação
    def step(self):
        self.pop.evaluate(self.task,self.penalize_density)
        size = len(self.pop.individuals)
        self.pop.select_elite(self.elitism)
        self.pop.reproduce(size,self.mutation_rate)
        self.pop.evaluate(self.task,self.penalize_density)

# Toda a logica para calcular a modularidade da rede
def compute_modularity(genome):
    communities = {
        **{f"I{i}": 0 for i in range(genome.I)},
        **{f"H{h}": 1 for h in range(genome.H)},
        **{f"O{o}": 2 for o in range(genome.O)},
    }

    G = nx.DiGraph()
    for n in communities:
        G.add_node(n)

    for i in range(genome.I):
        for h in range(genome.H):
            if genome.in_hidden[i, h]:
                G.add_edge(f"I{i}", f"H{h}")

    for h1 in range(genome.H):
        for h2 in range(genome.H):
            if genome.hidden_hidden[h1, h2]:
                G.add_edge(f"H{h1}", f"H{h2}")

    for h in range(genome.H):
        for o in range(genome.O):
            if genome.hidden_out[h, o]:
                G.add_edge(f"H{h}", f"O{o}")

    if G.number_of_edges() == 0:
        return 0.0

    return nx.algorithms.community.quality.modularity(
        G.to_undirected(),
        [
            {n for n, c in communities.items() if c == 0},
            {n for n, c in communities.items() if c == 1},
            {n for n, c in communities.items() if c == 2},
        ],
    )

# Para fazer os gráficos
# todos os dados são guardados de 10 em 10 gerações porque os gráficos ficam com muito ruído quando se plota tudo
def plot_metric(histories, index, ylabel, title, filename, step=10):
    plt.figure()
    for name, hist in histories.items():
        xs = [i for i in range(len(hist)) if i % step == 0]
        ys = [hist[i][index] for i in xs]
        plt.plot(xs, ys, label=name)

    plt.xlabel("Generation")
    plt.ylabel(ylabel)
    plt.yscale("symlog", linthresh=1e-3)
    plt.grid(alpha=0.3)
    plt.legend(frameon=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.close()

# Gráfico com fitness, densidade e modularidade na mesma experiência
def plot_experiment_overview(history, title, filename, step=10):
    plt.figure()
    xs = [i for i in range(len(history)) if i % step == 0]
    fitness = [history[i][0] for i in xs]
    density = [history[i][1] for i in xs]
    modularity = [history[i][2] for i in xs]

    plt.plot(xs, fitness, label="Fitness")
    plt.plot(xs, density, label="Density")
    plt.plot(xs, modularity, label="Modularity")

    plt.xlabel("Generation")
    plt.ylabel("Value")
    plt.yscale("symlog", linthresh=1e-3)
    plt.grid(alpha=0.3)
    plt.legend(frameon=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.close()

# Gráfico modularidade vs densidade
def plot_modularity_vs_density(histories):
    plt.figure()
    for name, hist in histories.items():
        plt.scatter(
            [h[1] for h in hist],
            [h[2] for h in hist],
            s=10,
            alpha=0.6,
            label=name,
        )

    plt.xlabel("Density")
    plt.ylabel("Modularity")
    plt.xscale("symlog", linthresh=1e-3)
    plt.yscale("symlog", linthresh=1e-3)
    plt.grid(alpha=0.3)
    plt.legend(frameon=False)
    plt.title("Modularity vs Density")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig5_modularity_vs_density.png"))
    plt.close()

# Classe para correr uma experiência
class ExperimentRunner:
    def __init__(self,generations, pop_size=POP_SIZE,I=INPUT_NEURONS,H=HIDDEN_NEURONS,O=OUTPUT_NEURONS):
        self.generations = generations
        self.pop_size = pop_size
        self.I = I
        self.H = H
        self.O = O

    # Serve para correr a experiência
    def run(self, variable_problem, penalize_density):
        task = DistanceTask(dim=self.I, variable=variable_problem)
        pop = Population(size=self.pop_size,I=self.I,H=self.H,O=self.O)
        evo = Evolution(pop,task,penalize_density)
        history=[]
        for _ in range(self.generations):
            evo.step()
            best = max(pop.individuals,key=lambda x:x.fitness)
            history.append((best.fitness,best.genome.density(),compute_modularity(best.genome)))
        return history

# Estão a ser feitas na main 4 experiências:
# com problema fixo e sem penalizar densidade (está a ser usado como controlo)
# com problema variável e sem penalizar densidade
# com problema fixo e a penalizar densidade
# com problema variável e a penalizar densidade

# Para cada experiência é guardado para o relatório:
# gráfico do fitness
# gráfico da modularidade
# gráfico da densidade
if __name__=="__main__":
    runner = ExperimentRunner(generations=GENERATIONS,pop_size=POP_SIZE,I=INPUT_NEURONS,H=HIDDEN_NEURONS,O=OUTPUT_NEURONS)

    experiments = {
        "fixed_without_cost": (False, False),
        "variable_without_cost": (True, False),
        "fixed_with_cost": (False, True),
        "variable_with_cost": (True, True),
    }

    histories={}
    for name,(var,cost) in experiments.items():
        hist = runner.run(var,cost)
        histories[name]=hist
        print(name,": fitness, modularity, density on final generation - ",hist[-1])

    plot_metric(histories,0,"Fitness","Evolution of Fitness","fig1_fitness.png")
    plot_metric(histories,1,"Density","Evolution of Density","fig2_density.png")
    plot_metric(histories,2,"Modularity","Evolution of Modularity","fig3_modularity.png")

    plot_experiment_overview(histories["fixed_without_cost"],
                             "Experiment 1: Fixed problem without cost",
                             "fig4_exp1_overview.png")

    plot_experiment_overview(histories["variable_without_cost"],
                             "Experiment 2: Variable problem without cost",
                             "fig4_exp2_overview.png")

    plot_experiment_overview(histories["fixed_with_cost"],
                             "Experiment 3: Fixed problem with density cost",
                             "fig4_exp3_overview.png")

    plot_experiment_overview(histories["variable_with_cost"],
                             "Experiment 4: Variable problem with density cost",
                             "fig4_exp4_overview.png")

    plot_modularity_vs_density(histories)
