import itertools
import operator
import random
import os
import time
import gp_tree
import sys
# sys.path.append('/nesi/project/nesi00416/PyPackages/lib/python3.6/site-packages')
# only for strongly typed GP
import gp_restrict
import numpy as np
##plot tree and save
from deap import base, creator, gp, tools
import logging
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score
from sklearn import preprocessing  ##
import scoop
from scoop import futures
import saveFile
import pandas as pd
import logging
from sklearn.metrics import confusion_matrix
import algorithm_3_2 as evalGP
import pickle

# randomSeeds=int(sys.argv[1])
randomSeeds = 11
# data_path = '/nesi/nobackup/nesi00416/gpcf/algorithm_all/algorithms/'


al_name = '19hanchuantest'
#parameters:
population=100
generation=50
cxProb = 0.8
mutProb = 0.19
elitismProb = 0.01
initialMaxDepth = 10
initialMinDepth = 2
maxDepth = 10


class_names = ['Brocoli_green_weeds_1', 'Brocoli_green_weeds_2', 'Celery', 'Grapes_untrained','Corn_senesced_green_weeds','Lettuce_romaine_4wk','Lettuce_romaine_5wk', 'Lettuce_romaine_6wk', 'Lettuce_romaine_7wk']
logging.basicConfig(level=logging.INFO, filename=str(randomSeeds) + '_' + al_name + '.log')
logging.info('#############Strat_total_log##############')

data_path = r'D:\4_trees\ratio\9_1\hanchuan_91'
x_train_band = np.load(data_path + '\\xtest_band.npy')
x_test_band = np.load(data_path + '\\xtrain_band.npy')
x_train_glcm = np.load(data_path + '\\xtest_glcm.npy')
x_test_glcm = np.load(data_path + '\\xtrain_glcm.npy')
x_train_vis = np.load(data_path + '\\xtest_vis.npy')
x_test_vis = np.load(data_path + '\\xtrain_vis.npy')
x_train_BTI= np.load(data_path + '\\xtest_BTI.npy')
x_test_BTI= np.load(data_path + '\\xtrain_BTI.npy')
y_train = np.load(data_path + '\\ytest.npy')
y_test = np.load(data_path + '\\ytrain.npy')
print(x_train_band.shape)
print(x_train_glcm.shape)
print(x_train_vis.shape)
print(y_train.shape)
n_class = np.unique(y_train).shape[0]
x_test_all_bands = np.load(data_path + '\\all_band.npy')
x_test_all_glcm = np.load(data_path + '\\all_glcm.npy')
x_test_all_vis = np.load(data_path + '\\all_vis.npy')
x_test_all_BTI = np.load(data_path + '\\all_BTI.npy')
y_test_all_bands = np.load(data_path + '\\all_labels.npy')
y_test_all_glcm = np.load(data_path + '\\all_labels.npy')
y_test_all_vis = np.load(data_path + '\\all_labels.npy')
# logging.info(x_train_band.shape)
# logging.info(x_train_glcm.shape)
# logging.info(x_train_vis.shape)
# logging.info(x_test_band.shape)
# logging.info(x_test_glcm.shape)
# logging.info(x_test_vis.shape)
# logging.info(y_train.shape)
# logging.info(y_test.shape)

def protectedDiv(left, right):
    if right == 0 or left == 0:
        return 0
    else:
        return left / right


def ifAnd(one, two, three):
    x = 0
    if one >= 0:
        x = two
    elif one < 0:
        x = three
    return x


def more_fetures(*args):
    feature = []
    for i in args:
        feature.append(i)
    return np.asarray(feature)


def conct(input1, input2):
    return np.concatenate((input1, input2))


class outdata:
    def __init__(float):
        pass



pset1 = gp_tree.PrimitiveSetTyped("MAIN", itertools.repeat(float,274), outdata, "F")
pset1.addPrimitive(conct, [outdata, outdata], outdata, name='Comb2')
pset1.addPrimitive(more_fetures, [float, float, float], outdata, name='Comb1')
pset1.addPrimitive(more_fetures, [float, float], outdata, name='Comb')
pset1.addPrimitive(operator.add, [float, float], float, name='Add')
pset1.addPrimitive(operator.sub, [float, float], float, name='Sub')
pset1.addPrimitive(operator.mul, [float, float], float, name='Mul')
pset1.addPrimitive(protectedDiv, [float, float], float, name='Protected_Div')
# pset.addPrimitive(operator.neg, [float],float,name='Neg')
# pset.addPrimitive(math.cos, [float],float,name='Cos')
# pset.addPrimitive(math.sin, [float],float,name='Sin')
pset1.addPrimitive(ifAnd, [float, float, float], float, name='IF')
pset1.addEphemeralConstant("rand", lambda: round(random.random(), 2), float)

pset2 = gp_tree.PrimitiveSetTyped("MAIN", itertools.repeat(float, 24), outdata, "F")
pset2.addPrimitive(conct, [outdata, outdata], outdata, name='Comb2')
pset2.addPrimitive(more_fetures, [float, float, float], outdata, name='Comb1')
pset2.addPrimitive(more_fetures, [float, float], outdata, name='Comb')
pset2.addPrimitive(operator.add, [float, float], float, name='Add')
pset2.addPrimitive(operator.sub, [float, float], float, name='Sub')
pset2.addPrimitive(operator.mul, [float, float], float, name='Mul')
pset2.addPrimitive(protectedDiv, [float, float], float, name='Protected_Div')
# pset.addPrimitive(operator.neg, [float],float,name='Neg')
# pset.addPrimitive(math.cos, [float],float,name='Cos')
# pset.addPrimitive(math.sin, [float],float,name='Sin')
pset2.addPrimitive(ifAnd, [float, float, float], float, name='IF')
pset2.addEphemeralConstant("rand", lambda: round(random.random(), 2), float)

pset3 = gp_tree.PrimitiveSetTyped("MAIN", itertools.repeat(float, 17), outdata, "F")
pset3.addPrimitive(conct, [outdata, outdata], outdata, name='Comb2')
pset3.addPrimitive(more_fetures, [float, float, float], outdata, name='Comb1')
pset3.addPrimitive(more_fetures, [float, float], outdata, name='Comb')
pset3.addPrimitive(operator.add, [float, float], float, name='Add')
pset3.addPrimitive(operator.sub, [float, float], float, name='Sub')
pset3.addPrimitive(operator.mul, [float, float], float, name='Mul')
pset3.addPrimitive(protectedDiv, [float, float], float, name='Protected_Div')
# pset.addPrimitive(operator.neg, [float],float,name='Neg')
# pset.addPrimitive(math.cos, [float],float,name='Cos')
# pset.addPrimitive(math.sin, [float],float,name='Sin')
pset3.addPrimitive(ifAnd, [float, float, float], float, name='IF')
pset3.addEphemeralConstant("rand", lambda: round(random.random(), 2), float)

#4.8号 增加一棵树探索三种特征之间的关系
pset4 = gp_tree.PrimitiveSetTyped("MAIN", itertools.repeat(float, 315), outdata, "F")
pset4.addPrimitive(conct, [outdata, outdata], outdata, name='Comb2')
pset4.addPrimitive(more_fetures, [float, float, float], outdata, name='Comb1')
pset4.addPrimitive(more_fetures, [float, float], outdata, name='Comb')
pset4.addPrimitive(operator.add, [float, float], float, name='Add')
pset4.addPrimitive(operator.sub, [float, float], float, name='Sub')
pset4.addPrimitive(operator.mul, [float, float], float, name='Mul')
pset4.addPrimitive(protectedDiv, [float, float], float, name='Protected_Div')
pset4.addPrimitive(ifAnd, [float, float, float], float, name='IF')
pset4.addEphemeralConstant("rand", lambda: round(random.random(), 2), float)

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr1", gp_restrict.genHalfAndHalfMD, pset=pset1, min_=initialMinDepth, max_=initialMaxDepth)
toolbox.register("individual1", tools.initIterate, creator.Individual, toolbox.expr1)
toolbox.register("population1", tools.initRepeat, list, toolbox.individual1)
toolbox.register("compile1", gp.compile, pset=pset1)
# toolbox.register("mapp", futures.map)
toolbox.register("mapp", map)

toolbox.register("expr2", gp_restrict.genHalfAndHalfMD, pset=pset2, min_=initialMinDepth, max_=initialMaxDepth)
toolbox.register("individual2", tools.initIterate, creator.Individual, toolbox.expr2)
toolbox.register("population2", tools.initRepeat, list, toolbox.individual2)
toolbox.register("compile2", gp.compile, pset=pset2)
# toolbox.register("mapp", futures.map)
toolbox.register("mapp", map)

toolbox.register("expr3", gp_restrict.genHalfAndHalfMD, pset=pset3, min_=initialMinDepth, max_=initialMaxDepth)
toolbox.register("individual3", tools.initIterate, creator.Individual, toolbox.expr3)
toolbox.register("population3", tools.initRepeat, list, toolbox.individual3)
toolbox.register("compile3", gp.compile, pset=pset3)
# toolbox.register("mapp", futures.map)
toolbox.register("mapp", map)

toolbox.register("expr4", gp_restrict.genHalfAndHalfMD, pset=pset4, min_=initialMinDepth, max_=initialMaxDepth)
toolbox.register("individual4", tools.initIterate, creator.Individual, toolbox.expr4)
toolbox.register("population4", tools.initRepeat, list, toolbox.individual4)
toolbox.register("compile4", gp.compile, pset=pset4)
# toolbox.register("mapp", futures.map)
toolbox.register("mapp", map)

def evalTrain(individual):
    try:
        func1 = toolbox.compile1(expr=individual[0])     #可以将遗传算法中的个体(即一个表达式-树)编译成可执行的 Python 函数。
        func2 = toolbox.compile2(expr=individual[1])
        func3 = toolbox.compile3(expr=individual[2])
        func4 = toolbox.compile4(expr=individual[3])

        train_tf1 = []
        train_tf2 = []
        train_tf3 = []
        train_tf4 = []
        for i in range(0, len(y_train)):
            train_tf1.append(np.asarray(func1(*x_train_band[i])))
        for i in range(0, len(y_train)):
            train_tf2.append(np.asarray(func2(*x_train_glcm[i])))
        for i in range(0, len(y_train)):
            train_tf3.append(np.asarray(func3(*x_train_vis[i])))
        for i in range(0, len(y_train)):
            train_tf4.append(np.asarray(func4(*x_train_BTI[i])))


        train_tf = np.concatenate((np.asarray(train_tf1), np.asarray(train_tf2), np.asarray(train_tf3), np.asarray(train_tf4)), axis=1)
        min_max_scaler = preprocessing.MinMaxScaler()
        train_norm = min_max_scaler.fit_transform(np.asarray(train_tf))
        classifier =LinearSVC(max_iter=100)
        # acc_total = round(100 * cross_val_score(classifier, train_norm, y_train, cv=5, scoring='balanced_accuracy').mean(), 2)
        # train_1 = min_max_scaler.fit_transform(np.asarray(train_tf1))
        # acc_1 = round(100 * cross_val_score(classifier, train_1, y_train, cv=5, scoring='balanced_accuracy').mean(), 2)
        # train_2 = min_max_scaler.fit_transform(np.asarray(train_tf2))
        # acc_2 = round(100 * cross_val_score(classifier, train_2, y_train, cv=5, scoring='balanced_accuracy').mean(), 2)
        acc_total = round(100 * cross_val_score(classifier, train_norm, y_train, cv=5).mean(), 2)
        train_1 = min_max_scaler.fit_transform(np.asarray(train_tf1))
        acc_1 = round(100 * cross_val_score(classifier, train_1, y_train, cv=5).mean(), 2)
        train_2 = min_max_scaler.fit_transform(np.asarray(train_tf2))
        acc_2 = round(100 * cross_val_score(classifier, train_2, y_train, cv=5).mean(), 2)
        train_3 = min_max_scaler.fit_transform(np.asarray(train_tf3))
        acc_3 = round(100 * cross_val_score(classifier, train_3, y_train, cv=5).mean(), 2)
        train_4 = min_max_scaler.fit_transform(np.asarray(train_tf4))
        acc_4 = round(100 * cross_val_score(classifier, train_4, y_train, cv=5).mean(), 2)

    except:
        acc_total = 0
        acc_1 = 0
        acc_2 = 0
        acc_3 = 0
        acc_4 = 0
    return acc_total,acc_1,acc_2,acc_3,acc_4

# genetic operator
toolbox.register("evaluate", evalTrain)
toolbox.register("select", tools.selTournament, tournsize=5)
toolbox.register("selectElitism", tools.selBest)
toolbox.register("mate", gp.cxOnePoint)  #为什么不是四种交叉
toolbox.register("expr_mut", gp_restrict.genFull, min_=0, max_=2)
toolbox.register("mutate_band", gp.mutUniform, expr=toolbox.expr_mut, pset=pset1)
toolbox.register("mutate_glcm", gp.mutUniform, expr=toolbox.expr_mut, pset=pset2)
toolbox.register("mutate_vis", gp.mutUniform, expr=toolbox.expr_mut, pset=pset3)
toolbox.register("mutate_BTI", gp.mutUniform, expr=toolbox.expr_mut, pset=pset4)

#调整了交叉和突变，限制个体复杂度
# toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=maxDepth))
# toolbox.decorate("mutate_shape", gp.staticLimit(key=operator.attrgetter("height"), max_value=maxDepth))
# toolbox.decorate("mutate_LBP", gp.staticLimit(key=operator.attrgetter("height"), max_value=maxDepth))
# toolbox.decorate("mutate_LBP1", gp.staticLimit(key=operator.attrgetter("height"), max_value=maxDepth))
# toolbox.decorate("mutate_color", gp.staticLimit(key=operator.attrgetter("height"), max_value=maxDepth))

def GPMain(randomSeeds):
    random.seed(randomSeeds)

    pop_band = toolbox.population1(population)
    pop_glcm = toolbox.population2(population)
    pop_vis  = toolbox.population3(population)
    pop_BTI  = toolbox.population4(population)
    #hof = tools.HallOfFame(10)
    #这一步应该不需要
    # hof_tree1 = tools.HallOfFame(1)
    # hof_tree2 = tools.HallOfFame(1)
    log = tools.Logbook()
    stats_fit = tools.Statistics(key=lambda ind: ind.fitness.values[0])
    stats_size_tree1 = tools.Statistics(key=lambda ind: len(ind[0]))
    stats_size_tree2 = tools.Statistics(key=lambda ind: len(ind[1]))
    stats_size_tree3 = tools.Statistics(key=lambda ind: len(ind[2]))
    stats_size_tree4 = tools.Statistics(key=lambda ind: len(ind[3]))
    mstats = tools.MultiStatistics(fitness=stats_fit, stats_size_tree1=stats_size_tree1,stats_size_tree2=stats_size_tree2,stats_size_tree3=stats_size_tree3,stats_size_tree4=stats_size_tree4)
    mstats.register("avg", np.mean)
    mstats.register("std", np.std)
    mstats.register("min", np.min)
    mstats.register("max", np.max)
    log.header = ["gen", "evals"] + mstats.fields

    hof, log = evalGP.evalSimple(pop_band, pop_glcm, pop_vis,pop_BTI,toolbox, cxProb, mutProb, elitismProb, generation, stats=mstats)
    logging.info('best value' + str(hof[0].fitness.values))

    return hof, log

def evalTest(individual, x_train_band, x_train_glcm, x_train_vis,x_train_BTI,y_train,
                                         x_test_band, x_test_glcm, x_test_vis,x_test_BTI,y_test):
    func1 = toolbox.compile1(expr=individual[0])  # 可以将遗传算法中的个体(即一个表达式-树)编译成可执行的 Python 函数。
    func2 = toolbox.compile2(expr=individual[1])
    func3 = toolbox.compile3(expr=individual[2])
    func4 = toolbox.compile4(expr=individual[3])

    train_tf1 = []
    train_tf2 = []
    train_tf3 = []
    train_tf4 = []

    test_tf1 = []
    test_tf2 = []
    test_tf3 = []
    test_tf4 = []

    for i in range(0, len(y_train)):
        train_tf1.append(np.asarray(func1(*x_train_band[i])))
    for i in range(0, len(y_train)):
        train_tf2.append(np.asarray(func2(*x_train_glcm[i])))
    for i in range(0, len(y_train)):
        train_tf3.append(np.asarray(func3(*x_train_vis[i])))
    for i in range(0, len(y_train)):
        train_tf4.append(np.asarray(func4(*x_train_BTI[i])))
    train_tf = np.concatenate((np.asarray(train_tf1), np.asarray(train_tf2),np.asarray(train_tf3),np.asarray(train_tf4)), axis=1)

    for j in range(0, len(y_test)):
        test_tf1.append(np.asarray(func1(*x_test_band[j])))
    for j in range(0, len(y_test)):
        test_tf2.append(np.asarray(func2(*x_test_glcm[j])))
    for j in range(0, len(y_test)):
        test_tf3.append(np.asarray(func3(*x_test_vis[j])))
    for i in range(0, len(y_test)):
        test_tf4.append(np.asarray(func4(*x_test_BTI[j])))
    test_tf = np.concatenate((np.asarray(test_tf1), np.asarray(test_tf2),np.asarray(test_tf3),np.asarray(test_tf4)), axis=1)

    train_tf = np.asarray(train_tf, dtype=float)
    test_tf = np.asarray(test_tf, dtype=float)
    min_max_scaler = preprocessing.MinMaxScaler()
    train_norm = min_max_scaler.fit_transform(np.asarray(train_tf))
    test_norm = min_max_scaler.transform(np.asarray(test_tf))

    classifier = LinearSVC(max_iter=100)
    classifier.fit(train_norm, y_train)  #训练分类器的过程
    accuracy = round(100 * classifier.score(test_norm, y_test), 2)
    y_predict = classifier.predict(test_norm)
    # 5.17修改精度计算过程
    # accuracy = round(100 * classifier.score(y_predict, y_test), 2)
    cm = confusion_matrix(y_predict, y_test)

    y_true = pd.Series(y_test, name="Actual")
    y_pred = pd.Series(y_predict, name="Predicted")
    print(y_pred.shape)
    print(y_test.shape)
    logging.info(cm)
    df_confusion = pd.crosstab(y_true, y_pred)

    return train_tf.shape[1], accuracy,df_confusion

def evalTest1(individual, x_train_band, x_train_glcm, x_train_vis,x_train_BTI,y_train,
                                         x_test_band, x_test_glcm, x_test_vis,x_test_BTI,y_test,max_idx):
    func1 = toolbox.compile1(expr=individual[0])  # 可以将遗传算法中的个体(即一个表达式-树)编译成可执行的 Python 函数。
    func2 = toolbox.compile2(expr=individual[1])
    func3 = toolbox.compile3(expr=individual[2])
    func4 = toolbox.compile4(expr=individual[3])

    train_tf1 = []
    train_tf2 = []
    train_tf3 = []
    train_tf4 = []

    test_tf1 = []
    test_tf2 = []
    test_tf3 = []
    test_tf4 = []

    for i in range(0, len(y_train)):
        train_tf1.append(np.asarray(func1(*x_train_band[i])))
    for i in range(0, len(y_train)):
        train_tf2.append(np.asarray(func2(*x_train_glcm[i])))
    for i in range(0, len(y_train)):
        train_tf3.append(np.asarray(func3(*x_train_vis[i])))
    for i in range(0, len(y_train)):
        train_tf4.append(np.asarray(func4(*x_train_BTI[i])))
    train_tf = np.concatenate((np.asarray(train_tf1), np.asarray(train_tf2), np.asarray(train_tf3),np.asarray(train_tf4)), axis = 1)

    for j in range(0, len(y_test)):
        test_tf1.append(np.asarray(func1(*x_test_band[j])))
    for j in range(0, len(y_test)):
        test_tf2.append(np.asarray(func2(*x_test_glcm[j])))
    for j in range(0, len(y_test)):
        test_tf3.append(np.asarray(func3(*x_test_vis[j])))
    for i in range(0, len(y_test)):
        test_tf4.append(np.asarray(func4(*x_test_BTI[j  ])))
    test_tf = np.concatenate((np.asarray(test_tf1), np.asarray(test_tf2), np.asarray(test_tf3), np.asarray(test_tf4)), axis = 1)

    train_tf = np.asarray(train_tf, dtype=float)
    test_tf = np.asarray(test_tf, dtype=float)
    min_max_scaler = preprocessing.MinMaxScaler()
    train_norm = min_max_scaler.fit_transform(np.asarray(train_tf))
    test_norm = min_max_scaler.transform(np.asarray(test_tf))

    classifier = LinearSVC(max_iter=100)
    classifier.fit(train_norm, y_train)  # 训练分类器的过程
    accuracy = round(100 * classifier.score(test_norm, y_test), 2)
    y_predict = classifier.predict(test_norm)
    # 5.17修改精度计算过程
    # accuracy = round(100 * classifier.score(y_predict, y_test), 2)
    cm = confusion_matrix(y_predict, y_test)

    y_true = pd.Series(y_test, name="Actual")
    y_pred = pd.Series(y_predict, name="Predicted")
    print(y_pred.shape)
    print(y_test.shape)
    logging.info(cm)
    df_confusion = pd.crosstab(y_true, y_pred)
    np.save(str(max_idx) + '_' + al_name + '_y_predict.npy', y_predict)
    return train_tf.shape[1], accuracy,df_confusion

def run_30times(x_train_band,x_train_glcm,x_train_vis,x_train_BTI, x_test_band, x_test_glcm,x_test_vis,x_test_BTI,y_train, y_test, run):
    svm_re = []
    svm_rz = []
    for k in range(run):
        logging.basicConfig(level=logging.INFO, filename=str(k) + '_' + al_name + '.log')
        logging.info('###########' + str(k) + '_' + 'Strat' + '###########')
        logging.info('Algorithm name: GP feature construction or selection ')
        logging.info('population: ' + str(population))
        logging.info('generation: ' + str(generation))
        logging.info('cxProb: ' + str(cxProb))
        logging.info('mutProb: ' + str(mutProb))
        logging.info('elitismProb: ' + str(elitismProb))
        logging.info('initialMinDepth: ' + str(initialMinDepth))
        logging.info('initialMaxDepth: ' + str(initialMaxDepth))
        logging.info('maxDepth: ' + str(maxDepth))
        logging.info('class_names: ' + str(class_names))
        logging.info(x_train_band.shape)
        logging.info(x_train_glcm.shape)
        logging.info(x_train_vis.shape)
        logging.info(x_test_band.shape)
        logging.info(x_test_glcm.shape)
        logging.info(x_test_vis.shape)
        logging.info(x_test_all_bands.shape)
        logging.info(x_test_all_glcm.shape)
        logging.info(x_test_all_vis.shape)
        logging.info(y_train.shape)
        logging.info(y_test.shape)
        logging.info(y_test_all_bands.shape)


        np.random.seed(k)
        random.seed(k)
        beginTime = time.process_time()
        hof, log = GPMain(k)
        endTime = time.process_time()
        trainTime = endTime - beginTime
        num_features, testResults, df_confusion = evalTest(hof[0], x_train_band, x_train_glcm,x_train_vis,x_train_BTI, y_train,
                                                           x_test_band, x_test_glcm,x_test_vis,x_test_BTI, y_test)
        saveFile.saveLog(str(k) + '_' + al_name + '_best_pop.pickle', hof)
        df_confusion.to_csv(str(k) + '_' + al_name + '_cm.csv')
        logging.info(df_confusion)

        testTime = time.process_time() - endTime
        logging.info('test results ' + str(testResults))
        logging.info('Num Features ' + str(num_features))
        saveFile.saveAllResults(k, al_name, hof, log,
                                hof, num_features, trainTime, testTime, testResults)
        logging.info('band:')
        logging.info(hof[0][0])
        logging.info(hof[0][0].fitness.values)
        logging.info('texture:')
        logging.info(hof[0][1])
        logging.info(hof[0][1].fitness.values)
        logging.info('VIs:')
        logging.info(hof[0][2])
        logging.info(hof[0][2].fitness.values)
        logging.info('BTI:')
        logging.info(hof[0][3])
        logging.info(hof[0][3].fitness.values)

        logging.info(hof[0].fitness.values)
        logging.info('train time ' + str(trainTime))
        logging.info('test time ' + str(testTime))
        logging.info('End')

        svm_re.append(testResults)
        svm_rz.append(num_features)
    return svm_re, svm_rz

def analyze_results(accuracy_listSVM,feature_SVM):
    # 计算平均值和方差
    avg = np.mean(accuracy_listSVM)
    std = np.std(accuracy_listSVM)

    # 找到最大值及其索引
    accuracy_max = max(accuracy_listSVM)
    max_idx = accuracy_listSVM.index(accuracy_max)
    num_max = feature_SVM[max_idx]

    return avg, std, accuracy_max, max_idx,num_max

if __name__ == "__main__":
    run =10

    # num_features, testResults, df_confusion = evalTest(hof[0], x_train_band, x_train_glcm, x_train_vis, y_train,
    #                                                    x_test_band, x_test_glcm, x_test_vis, y_test)
    accuracy_listSVM, feature_SVM = run_30times(x_train_band,x_train_glcm,x_train_vis,x_train_BTI, x_test_band, x_test_glcm,x_test_vis,x_test_BTI,y_train, y_test, run)
    avg, std, accuracy_max, max_idx, num_max = analyze_results(accuracy_listSVM, feature_SVM)

    logging.info('#############Result_total_log##############')
    logging.info(f'测试结果集合: {accuracy_listSVM}')
    logging.info(f'特征数量集合: {feature_SVM}')
    logging.info('平均值 ' + str(avg))
    logging.info('标准差 ' + str(std))
    logging.info("平均值与标准差： {:.4f} ± {:.4f}".format(avg, std))
    logging.info('最大值和最大值索引 ' + str(accuracy_max) + '——' + str(max_idx))
    logging.info('最大值对应的特征数量 ' + str(num_max))
    logging.info('End')
    print(f'测试结果集合: {accuracy_listSVM}')
    print(f'特征数量集合: {feature_SVM}')
    print('平均值 ' + str(avg))
    print('标准差 ' + str(std))
    print("平均值与标准差： {:.2f} ± {:.2f}".format(avg, std))
    print('最大值和最大值索引 ' + str(accuracy_max) + '——' + str(max_idx))
    print('最大值对应的特征数量 ' + str(num_max))
    print('End')


    logging.info('#############Best_Result_plot_log##############')
    # 读取保存的最好个体
    max_pop_file = str(max_idx) + '_' + al_name + '_best_pop.pickle'
    with open(max_pop_file, 'rb') as f:
        max_pop = pickle.load(f)

    num_features, testResults, df_confusion = evalTest1(max_pop[0], x_train_band, x_train_glcm, x_train_vis,x_train_BTI,y_train,
                                         x_test_all_bands, x_test_all_glcm, x_test_all_vis,x_test_all_BTI,y_test_all_bands,max_idx)
    df_confusion.to_csv('whole image' + '_' + al_name + '_cm.csv')
    logging.info(df_confusion)

    logging.info('test results ' + str(testResults))
    logging.info('Num Features ' + str(num_features))
    print('test results ' + str(testResults))
    print('Num Features ' + str(num_features))
    logging.info('End')

