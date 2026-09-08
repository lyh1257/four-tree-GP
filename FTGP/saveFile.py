import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.utils.multiclass import unique_labels

def saveResults(fileName,*args,**kwargs):
    f=open(fileName,'w')
    for i in args:
        f.writelines(str(i)+'\n')
    f.close()
    return


def saveLog(fileName,log):
    f=open(fileName,'wb')
    pickle.dump(log,f)
    f.close()
    return

def bestInd(toolbox,population,number):
    bestInd=[]
    best=toolbox.selectElitism(population, k=number)
    for i in best:
        bestInd.append(i)
    return bestInd
        
#改动了def saveAllResults(randomSeeds,dataSetName,best_ind_va,log,hof,num_features,trainTime,testTime,testResults, testResults2013):
def saveAllResults(randomSeeds,dataSetName,best_ind_va,log,hof,num_features,trainTime,testTime,testResults):
    fileName1= str(randomSeeds)+'_' + dataSetName+ '_log.txt'
    saveLog(fileName1, log)
    fileName2=str(randomSeeds)+'_' + dataSetName+ '_results.txt'
    saveResults(fileName2, 'randomSeed', randomSeeds, 'trainTime', trainTime,
                         'trainResults', hof[0].fitness, 'Number of features', num_features,
                         'testTime', testTime, 'testResults', testResults, 'bestInd in training',
                         hof[0], 'Best individual in each run',
                        *best_ind_va[:],'final best fitness',best_ind_va[-1].fitness,
                        'initial fitness', best_ind_va[0].fitness)

    return
    """
def saveResults(directory, fileName, *args, **kwargs):
    # 确保目录存在
    import os
    os.makedirs(directory, exist_ok=True)

    # 拼接完整路径
    fullPath = os.path.join(directory, fileName)

    # 写入文件
    with open(fullPath, 'w') as f:
        for i in args:
            f.write(str(i) + '\n')


def saveLog(directory, fileName, log):
    # 确保目录存在
    import os
    os.makedirs(directory, exist_ok=True)

    # 拼接完整路径
    fullPath = os.path.join(directory, fileName)

    # 保存日志
    with open(fullPath, 'wb') as f:
        pickle.dump(log, f)

def bestInd(toolbox,population,number):
    bestInd=[]
    best=toolbox.selectElitism(population, k=number)
    for i in best:
        bestInd.append(i)
    return bestInd

def saveAllResults(directory, randomSeeds, dataSetName, best_ind_va, log, hof, num_features, trainTime, testTime,
                   testResults):
    # 生成文件名
    logFileName = f'{randomSeeds}_{dataSetName}_log.txt'
    resultsFileName = f'{randomSeeds}_{dataSetName}_results.txt'

    # 保存日志
    saveLog(directory, logFileName, log)

    # 保存结果
    saveResults(directory, resultsFileName, 'randomSeed', randomSeeds, 'trainTime', trainTime,
                'trainResults', hof[0].fitness, 'Number of features', num_features,
                'testTime', testTime, 'testResults', testResults, 'bestInd in training',
                hof[0], 'Best individual in each run',
                *best_ind_va[:], 'final best fitness', best_ind_va[-1].fitness,
                'initial fitness', best_ind_va[0].fitness)
"""