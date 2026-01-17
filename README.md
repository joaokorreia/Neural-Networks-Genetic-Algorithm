# Ferramenta de Evolução de Redes Neuronais para o Estudo da Modularidade

Faculdade de Ciências da Universidade de Lisboa  
Unidade Curricular: Vida Artificial  
Autor: João Tomás Lourenço Correia (FC59797)

## Descrição

Este projeto implementa uma ferramenta de evolução de redes neurais artificiais com o objetivo de estudar o aparecimento espontâneo de modularidade estrutural sob diferentes pressões seletivas.

A topologia das redes é evoluída através de um algoritmo genético, onde:
- As conexões neurais são representadas por matrizes binárias (genoma);
- O fitness é definido por uma tarefa de aproximação vetorial;
- A densidade de ligações pode ser penalizada para induzir pressão por redes mais esparsas;
- A modularidade é calculada usando métricas de grafos (NetworkX).

O sistema permite comparar diferentes cenários evolutivos e analisar a relação entre fitness, densidade e modularidade ao longo do tempo.

## Objetivos

- Investigar se a modularidade emerge naturalmente em redes neurais evoluídas
- Avaliar o impacto de:
  - Problemas fixos vs variáveis
  - Penalização da densidade estrutural
- Relacionar desempenho, complexidade estrutural e organização modular

## Tarefa Evolutiva

A tarefa usada é uma tarefa de identidade vetorial:

- Entrada: vetor 2D com valores contínuos em [-1, 1]
- Saída desejada: o mesmo vetor
- Fitness: f = -||y - x||

O vetor de entrada pode ser fixo ou variar a cada avaliação (ambiente variável).

## Representação Genética

Cada indivíduo contém um genoma binário que define a topologia da rede:

- in_hidden – ligações entrada → camada oculta
- hidden_hidden – ligações recorrentes na camada oculta
- hidden_out – ligações camada oculta → saída

Não existem pesos sinápticos, apenas presença ou ausência de conexões.  
A função de ativação usada é a tangente hiperbólica (tanh).

## Processo Evolutivo

- Seleção: elitismo
- Reprodução: crossover uniforme
- Mutação: flip de bits
- Avaliação: fitness com penalização opcional da densidade

Parâmetros principais:
- Mutation rate: 0.01
- Elitism: 0.2

## Experiências

São executadas quatro experiências:

1. Problema fixo, sem penalização de densidade (controlo)
2. Problema variável, sem penalização de densidade
3. Problema fixo, com penalização de densidade
4. Problema variável, com penalização de densidade

Para cada experiência são gerados gráficos de:
- Fitness
- Densidade
- Modularidade
- Modularidade vs Densidade

## Modularidade

A rede é interpretada como um grafo dirigido com três comunidades fixas:
- Camada de entrada
- Camada oculta
- Camada de saída

A modularidade é calculada usando a função:
networkx.algorithms.community.quality.modularity

## Resultados

Os resultados são guardados automaticamente na pasta:

results/

Incluem múltiplos gráficos em formato PNG que ilustram a evolução das métricas ao longo das gerações.

## Dependências

- numpy
- matplotlib
- networkx

Instalação:
pip install numpy matplotlib networkx

## Execução

Executar o ficheiro principal:

python main.py

O programa solicita:
- Tamanho da população
- Número de gerações
- Número de neurónios na camada oculta

## Competências trabalhadas

- Algoritmos Evolutivos
- Vida Artificial
- Redes Neuronais
- Representação Genética de Topologias
- Análise de Grafos e Modularidade
- Programação Científica em Python
- Design Experimental e Visualização de Resultados
