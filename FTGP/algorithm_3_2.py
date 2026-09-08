import random
from deap import tools,creator,base
from operator import attrgetter
from collections import defaultdict
import logging

creator.create("CFitnessMax", base.Fitness, weights=(1.0,))
creator.create("CIndividual", list, fitness=creator.CFitnessMax)


def evalSimple( pop_band, pop_glcm, pop_vis,pop_BTI,toolbox, cxpb, mutpb,elitpb,  ngen , stats):
    logbook1 = tools.Logbook()
    logbook1.header = ['gen', 'nevals','task'] + (stats.fields if stats else [])

#创建一个有pop_band和pop_vis个体的种群
    population = []
    for ind in range(len(pop_band)):
        individual = creator.CIndividual([pop_band[ind], pop_glcm[ind],pop_vis[ind],pop_BTI[ind]])
        population.append(individual)
        print('individual.fitness.weights',individual.fitness.weights)
#计算每个个体的适应度值
    for ind in population:
        acc_total, acc_1, acc_2,acc_3,acc_4 = toolbox.evaluate(ind)  #creator.create()方法中的适应度是给个体创建适应度值，使得适应度值越大的个体越好
        # 而toolbox.evaluate()方法中的适应度才是进行适应度评估的过程
        #evaluate函数是什么？-------是evalTrain
        ind.fitness.values= (acc_total,)
        ind[0].fitness.values = (acc_1,)
        ind[1].fitness.values= (acc_2,)
        ind[2].fitness.values = (acc_3,)
        ind[3].fitness.values = (acc_4,)

    logging.info(len(population))
    hof = tools.HallOfFame(10)
    hof.update(population)
    logbook1 = record_pop(population,  logbook1, stats, gen = 0)
    # for i in population:
        # print(i.fitness.values)
    #迭代过程（复制、交叉、突变）
    for gen in range(1, ngen + 1):
        elitismNum = int(elitpb * len(population))
        population_for_eli = [toolbox.clone(ind) for ind in population]
        offspringE = toolbox.selectElitism(population_for_eli, k=elitismNum)
        #相同数量的两部分种群，分别进行多树交叉变异和单树交叉变异
        half_pop = int(0.5*(len(population)-elitismNum))
        half_pop_random = len(population)-elitismNum-half_pop
        ## use normal multi tree to generate a new poulation
        offspring_multiTree = toolbox.select(population, half_pop)
        offspring_multiTree = varAnd_twotree(toolbox, cxpb, mutpb, pop_main = offspring_multiTree)

        for ind in offspring_multiTree:
            acc_total, acc_1, acc_2,acc_3,acc_4 = toolbox.evaluate(ind)
            ind.fitness.values = (acc_total,)
            ind[0].fitness.values = (acc_1,)
            ind[1].fitness.values = (acc_2,)
            ind[2].fitness.values = (acc_3,)
            ind[3].fitness.values = (acc_4,)


        #use random combination to generate a new population
        band_pop = [ind1[0] for ind1 in population]
        glcm_pop = [ind1[1] for ind1 in population]
        vis_pop = [ind1[2] for ind1 in population]
        BTI_pop = [ind1[3] for ind1 in population]
        # LBP1_pop = [ind1[2] for ind1 in population]
        # color_pop = [ind1[3] for ind1 in population]
        band_pop = varAnd_bandtree(toolbox, cxpb, mutpb, band_pop, half_pop_random)
        glcm_pop = varAnd_glcmtree(toolbox, cxpb, mutpb, glcm_pop, half_pop_random)
        vis_pop = varAnd_vistree(toolbox, cxpb, mutpb, vis_pop, half_pop_random)
        BTI_pop = varAnd_vistree(toolbox, cxpb, mutpb, BTI_pop, half_pop_random)
        # LBP1_pop = varAnd_LBP1tree(toolbox, cxpb, mutpb, LBP1_pop, half_pop_random)
        # color_pop = varAnd_colortree(toolbox, cxpb, mutpb, color_pop, half_pop_random)
        population_random = []
        for ind in range(len(band_pop)):
            individual = creator.CIndividual([band_pop[ind], glcm_pop[ind],vis_pop[ind],BTI_pop[ind]])
            population_random.append(individual)

        for ind in population_random:
            acc_total, acc_1, acc_2,acc_3,acc_4 = toolbox.evaluate(ind)
            ind.fitness.values = (acc_total,)
            ind[0].fitness.values = (acc_1,)
            ind[1].fitness.values = (acc_2,)
            ind[2].fitness.values = (acc_3,)
            ind[3].fitness.values = (acc_4,)


        population= offspring_multiTree+offspringE+population_random

        hof.update(population)
        logbook1 = record_pop(population, logbook1, stats, gen=gen)
    return hof, logbook1

def record_pop(pop, logbook, stats, gen):
    record = stats.compile(pop) if stats else {}
    logbook.record(gen=gen, nevals=len(pop), **record)
    logging.info(logbook.stream)
    return logbook



def pop_compare(ind1, ind2):
    # List all available primitive types in each individual
    types1 = defaultdict(list)
    types2 = defaultdict(list)
    for idx, node in enumerate(ind1[1:],1):
        types1[node.ret].append(idx)
    for idx, node in enumerate(ind2[1:],1):
        types2[node.ret].append(idx)
    return types1==types2

#单树交叉、变异过程
def varAnd_bandtree(toolbox, cxpb, mutpb, pop_main, num):
    offsp = toolbox.clone(pop_main)
    select_inds = toolbox.select(offsp, num)
    offspring = [toolbox.clone(ind) for ind in select_inds]
    new_cxpb = cxpb/(cxpb+mutpb)
    i = 0
    # 根据适应度值对个体进行排序
    offspring.sort(key=lambda ind: ind.fitness.values, reverse=True)
    while i < len(offspring)-1:
        if random.random() < new_cxpb:
            if  (offspring[i] == offspring[i+1]) or pop_compare(offspring[i], offspring[i+1]):
                #print(offspring[i - 1], offspring[i])
                offspring[i], = toolbox.mutate_band(offspring[i])
                offspring[i+1], = toolbox.mutate_band(offspring[i+1])

            else:
                offspring[i], offspring[i+1] = toolbox.mate(offspring[i], offspring[i+1])
            del offspring[i].fitness.values, offspring[i+1].fitness.values
            i = i+2
        else:
            offspring[i], = toolbox.mutate_band(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring

def varAnd_glcmtree(toolbox, cxpb, mutpb, pop_main, num):
    offsp = toolbox.clone(pop_main)
    select_inds = toolbox.select(offsp, num)
    offspring = [toolbox.clone(ind) for ind in select_inds]
    new_cxpb = cxpb/(cxpb+mutpb)
    i = 0
    # 根据适应度值对个体进行排序
    offspring.sort(key=lambda ind: ind.fitness.values, reverse=True)
    while i < len(offspring)-1:
        if random.random() < new_cxpb:
            if  (offspring[i] == offspring[i+1]) or pop_compare(offspring[i], offspring[i+1]):
                #print(offspring[i - 1], offspring[i])
                offspring[i], = toolbox.mutate_glcm(offspring[i])
                offspring[i+1], = toolbox.mutate_glcm(offspring[i+1])
            else:
                offspring[i], offspring[i+1] = toolbox.mate(offspring[i], offspring[i+1])
            del offspring[i].fitness.values, offspring[i+1].fitness.values
            i = i+2
        else:
            offspring[i], = toolbox.mutate_glcm(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring

def varAnd_vistree(toolbox, cxpb, mutpb, pop_main, num):
    offsp = toolbox.clone(pop_main)
    select_inds = toolbox.select(offsp, num)
    offspring = [toolbox.clone(ind) for ind in select_inds]
    new_cxpb = cxpb/(cxpb+mutpb)
    i = 0
    # 根据适应度值对个体进行排序
    offspring.sort(key=lambda ind: ind.fitness.values, reverse=True)
    while i < len(offspring)-1:
        if random.random() < new_cxpb:
            if  (offspring[i] == offspring[i+1]) or pop_compare(offspring[i], offspring[i+1]):
                #print(offspring[i - 1], offspring[i])
                offspring[i], = toolbox.mutate_vis(offspring[i])
                offspring[i+1], = toolbox.mutate_vis(offspring[i+1])

            else:
                offspring[i], offspring[i+1] = toolbox.mate(offspring[i], offspring[i+1])
            del offspring[i].fitness.values, offspring[i+1].fitness.values
            i = i+2
        else:
            offspring[i], = toolbox.mutate_vis(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring

def varAnd_BTItree(toolbox, cxpb, mutpb, pop_main, num):
    offsp = toolbox.clone(pop_main)
    select_inds = toolbox.select(offsp, num)
    offspring = [toolbox.clone(ind) for ind in select_inds]
    new_cxpb = cxpb/(cxpb+mutpb)
    i = 0
    # 根据适应度值对个体进行排序
    offspring.sort(key=lambda ind: ind.fitness.values, reverse=True)
    while i < len(offspring)-1:
        if random.random() < new_cxpb:
            if  (offspring[i] == offspring[i+1]) or pop_compare(offspring[i], offspring[i+1]):
                #print(offspring[i - 1], offspring[i])
                offspring[i], = toolbox.mutate_vis(offspring[i])
                offspring[i+1], = toolbox.mutate_vis(offspring[i+1])

            else:
                offspring[i], offspring[i+1] = toolbox.mate(offspring[i], offspring[i+1])
            del offspring[i].fitness.values, offspring[i+1].fitness.values
            i = i+2
        else:
            offspring[i], = toolbox.mutate_BTI(offspring[i])
            del offspring[i].fitness.values
            i = i + 1
    return offspring


def varAnd_twotree(toolbox, cxpb, mutpb, pop_main):
    offsp = toolbox.clone(pop_main)
    offspring = [toolbox.clone(ind) for ind in offsp]
    new_cxpb = cxpb / (cxpb + mutpb)
    n = len(offspring)

    # 根据适应度值对个体进行排序
    offspring.sort(key=lambda ind: ind.fitness.values, reverse=True)

    # 计算交叉和突变概率的比例
    total_fitness = sum(ind.fitness.values[0] for ind in offspring)

    # 避免除以零的错误
    if total_fitness == 0:
        mutation_ratio = [1.0 / n] * n  # 如果总适应度为零，使用等概率
    else:
        mutation_ratio = [ind.fitness.values[0] / total_fitness for ind in offspring]

    mutation_ratio = mutation_ratio[::-1]

    # 将突变概率作为个体的属性赋值
    for ind, ratio in zip(offspring, mutation_ratio):
        ind.mutation_probability = ratio

    # 创建交叉概率属性
    for ind, ratio in zip(offspring, mutation_ratio):
        ind.crossover_probability = ratio

    # 将顺序再进行随机打乱
    random.shuffle(offspring)

    # 计算交叉概率
    j = 0
    crossover_ratio = []
    while j < n - 1:
        ratio = (2 - (offspring[j].mutation_probability + offspring[j + 1].crossover_probability)) / (2 * (n - 1))
        crossover_ratio.append(ratio)
        j += 2

    # 将 crossover_ratio 中的每个值依次赋给指定的个体
    for k in range(0, len(crossover_ratio)):
        if k > 0:
            offspring[k * 2].crossover_probability = crossover_ratio[k]
            offspring[(k * 2) - 1].crossover_probability = crossover_ratio[k - 1]
        else:
            offspring[k * 2].crossover_probability = crossover_ratio[k]

    # 先排序
    offspring.sort(key=lambda ind: ind.crossover_probability, reverse=True)

    i = 0
    while i < n - 1:
        if hasattr(offspring[i][0], 'arity'):
            print("individual has arity attribute")
        else:
            print("individual does not have arity attribute")

        # 交叉过程
        if random.random() < new_cxpb:
            print(offspring[i].fitness.values, offspring[i + 1].fitness.values)

            if random.random() < offspring[i].crossover_probability:
                # 当随机数小于交叉概率时，若树相同或相似，进行交叉，否则突变
                if (offspring[i][0] == offspring[i + 1][0]) or (pop_compare(offspring[i][0], offspring[i + 1][0])):
                    offspring[i][0], = toolbox.mutate_band(offspring[i][0])
                    offspring[i + 1][0], = toolbox.mutate_band(offspring[i + 1][0])
                else:
                    offspring[i][0], offspring[i + 1][0] = toolbox.mate(offspring[i][0], offspring[i + 1][0])

                if (offspring[i][1] == offspring[i + 1][1]) or (pop_compare(offspring[i][1], offspring[i + 1][1])):
                    offspring[i][1], = toolbox.mutate_glcm(offspring[i][1])
                    offspring[i + 1][1], = toolbox.mutate_glcm(offspring[i + 1][1])
                else:
                    offspring[i][1], offspring[i + 1][1] = toolbox.mate(offspring[i][1], offspring[i + 1][1])

                if (offspring[i][2] == offspring[i + 1][2]) or (pop_compare(offspring[i][2], offspring[i + 1][2])):
                    offspring[i][2], = toolbox.mutate_vis(offspring[i][2])
                    offspring[i + 1][2], = toolbox.mutate_vis(offspring[i + 1][2])
                else:
                    offspring[i][2], offspring[i + 1][2] = toolbox.mate(offspring[i][2], offspring[i + 1][2])

                if (offspring[i][3] == offspring[i + 1][3]) or (pop_compare(offspring[i][3], offspring[i + 1][3])):
                    offspring[i][3], = toolbox.mutate_BTI(offspring[i][3])
                    offspring[i + 1][3], = toolbox.mutate_BTI(offspring[i + 1][3])
                else:
                    offspring[i][3], offspring[i + 1][3] = toolbox.mate(offspring[i][3], offspring[i + 1][3])
            else:
                offspring[i][0], = toolbox.mutate_band(offspring[i][0])
                offspring[i + 1][0], = toolbox.mutate_band(offspring[i + 1][0])
                offspring[i][1], = toolbox.mutate_glcm(offspring[i][1])
                offspring[i + 1][1], = toolbox.mutate_glcm(offspring[i + 1][1])
                offspring[i][2], = toolbox.mutate_vis(offspring[i][2])
                offspring[i + 1][2], = toolbox.mutate_vis(offspring[i + 1][2])
                offspring[i][3], = toolbox.mutate_BTI(offspring[i][3])
                offspring[i + 1][3], = toolbox.mutate_BTI(offspring[i + 1][3])
            del offspring[i].fitness.values, offspring[i + 1].fitness.values
            i += 2
        # 突变过程
        else:
            offspring[i][0], = toolbox.mutate_band(offspring[i][0])
            offspring[i + 1][0], = toolbox.mutate_band(offspring[i + 1][0])
            offspring[i][1], = toolbox.mutate_glcm(offspring[i][1])
            offspring[i + 1][1], = toolbox.mutate_glcm(offspring[i + 1][1])
            offspring[i][2], = toolbox.mutate_vis(offspring[i][2])
            offspring[i + 1][2], = toolbox.mutate_vis(offspring[i + 1][2])
            offspring[i][3], = toolbox.mutate_BTI(offspring[i][3])
            offspring[i + 1][3], = toolbox.mutate_BTI(offspring[i + 1][3])
            del offspring[i].fitness.values, offspring[i + 1].fitness.values
            i += 2
    return offspring