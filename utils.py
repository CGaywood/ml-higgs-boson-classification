# -*- coding: utf-8 -*-
"""
Created on Wed Apr  1 01:44:54 2026

@author: Chester Omtosho-Gaywood
"""

import pandas as pd
import numpy as np
import csv

def save_data(name:str, trainsizes:list, testsizes:list, iterations:list, train_scores:list, test_scores:list, training_times:list, fprs:list, tprs:list, aucs:list):
    
    fpr_data = []
    tpr_data = []
    
    # Create dictionaries of FPR and TPR data
    for i in range(len(trainsizes)):
        
        fpr_data.append(np.concatenate(([trainsizes[i]], fprs[i])))
        tpr_data.append(np.concatenate(([trainsizes[i]], tprs[i])))
    
    print(fpr_data)
    print(len(fpr_data))
    print(tpr_data)
    print(len(tpr_data))
    
    # Create dictionary of data
    data = {'Training sample size': trainsizes,
            'Test sample size': testsizes,
            'Iterations': iterations,
            'Training accuracy': train_scores,
            'Test accuracy': test_scores,
            'Training time': training_times, 
            'AUC': aucs}
    
    # Create dataframe
    df = pd.DataFrame(data)
    
    # Save data to file
    # FPR
    fpr_filename = "data/fpr/" + name + ".csv"
    with open(fpr_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        writer.writerows(fpr_data)
    # TPR
    tpr_filename = "data/tpr/" + name + ".csv"
    with open(tpr_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        writer.writerows(tpr_data)
    # Other data
    df.to_csv("data\\" + name + ".csv")