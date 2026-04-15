# -*- coding: utf-8 -*-
"""
Created on Mon Feb 23 14:25:25 2026

@author: Chester Omotosho-Gaywood
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import csv

from pylorentz import Momentum4

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_curve, auc

from qiskit.circuit.library import zz_feature_map
from qiskit.circuit.library import real_amplitudes
from qiskit.circuit.library import efficient_su2
from qiskit_machine_learning.utils import algorithm_globals
from qiskit_machine_learning.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_machine_learning.algorithms.classifiers import VQC

def standardise(data):
    """Feature normalization using mean and standard deviation. Should give features
    with mean of 0 and variance of 1."""
    
    # Find mean and standard deviation
    mean = np.mean(data, axis=0)
    stddev = np.std(data, axis=0)
    # Apply scaling to data
    new_data = []
    for i in range(np.size(data, axis=1)):
        scaled_values = (data[:, i] - mean[i])/stddev[i]
        new_data.append(scaled_values)
        # Note that the data is now sorted into rows rather than columns
        # We'll need to take the transverse
        
    return np.array(new_data).T

def robust_scale(data):
    
    # Find median and inter-quartile range
    median = np.median(data, axis=0)
    iqr = np.quantile(data, 0.75, axis=0) - np.quantile(data, 0.25, axis=0)
    # Apply scaling to data
    new_data = []
    for i in range(np.size(data, axis=1)):
        scaled_values = (data[:, i] - median[i])/iqr[i]
        new_data.append(scaled_values)
        
    return np.array(new_data).T

def get_io(background_data, signal_data):
    
    # Create input and output data
    # Create output
    # 0 = background, 1 = signal
    # Arrays need to be columns so they can be added to the input
    bkg_out = np.atleast_2d(np.zeros(np.size(background_data, axis=0))).T
    sig_out = np.atleast_2d(np.ones(np.size(signal_data, axis=0))).T
    # Add output to input
    background_data = np.append(background_data, bkg_out, axis=1)
    signal_data = np.append(signal_data, sig_out, axis=1)
    # Combine background and signal data
    full_data = np.concatenate((background_data, signal_data), axis=0)
    # Scramble data
    np.random.shuffle(full_data)
    
    return full_data[:,0:(full_data.shape[1]-1)], full_data[:,(full_data.shape[1]-1)]

objective_func_vals = []
def callback_graph(weights, obj_func_eval):
    
    plt.rcParams["figure.figsize"] = (12, 6)
    objective_func_vals.append(obj_func_eval)
    plt.title("Objective function value against iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Objective function value")
    plt.plot(range(len(objective_func_vals)), objective_func_vals)
    plt.show()
    
def get_mass_distribution(data):
    
    total_masses = []   #invariant masses of two photon systems
    PT1 = []
    PT2 = [] #momenta
    
    for row in data:
        
        p1 = Momentum4.e_eta_phi_pt(float(row["y1_E"]), float(row["y1_eta"]), float(row["y1_phi"]), float(row["y1_pt"]))
        p2 = Momentum4.e_eta_phi_pt(float(row["y2_E"]), float(row["y2_eta"]), float(row["y2_phi"]), float(row["y2_pt"]))
        p_total = p1 + p2
        total_mass = p_total.m
        total_masses.append(total_mass)
        
        PT1.append(float(row["y1_pt"]))
        PT2.append(float(row["y2_pt"]))
        
    return np.array([PT1, PT2, total_masses]).T

def get_ROC_curve(model, test_in, test_out):
    
    predictions = model.predict_proba(test_in)[:,1]
    print(test_out)
    print(predictions)
    fpr, tpr, thresholds = roc_curve(test_out, predictions)
    model_auc = auc(fpr, tpr)
    
    return fpr, tpr, model_auc   

#------------------------------------------------------------------------------

def classical():
    # This includes a quantum model too

    # Load data
    background_data = np.loadtxt("bkg.csv", delimiter=',', skiprows=1)[:500]
    signal_data = np.loadtxt("ggf_signal.csv", delimiter= ',', skiprows=1)[:500]
    
    features = np.concatenate((background_data, signal_data), axis=0)
    bkg_out = np.atleast_2d(np.zeros(np.size(background_data, axis=0))).T
    sig_out = np.atleast_2d(np.ones(np.size(signal_data, axis=0))).T
    labels = np.concatenate((bkg_out, sig_out), axis=0)
    
    # Normalise features
    features = MinMaxScaler().fit_transform(features)
    
    # Set seed
    algorithm_globals.random_seed = 123

    # Split data into train and test data
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        train_size=0.8,
        random_state=algorithm_globals.random_seed
        )
    
    # Fit Classical model to data
    svc = SVC()
    svc.fit(train_features, train_labels)

    # Check performance of classical model
    train_score_c4 = svc.score(train_features, train_labels)
    test_score_c4 = svc.score(test_features, test_labels)

    print("Classical SVC on training dataset: " +str(train_score_c4))
    print("Classical SVC on test dataset: " +str(test_score_c4))
    
    # ZZ feature map
    num_features = train_features.shape[1]
    print(num_features)
    
    feature_map = zz_feature_map(feature_dimension=num_features, reps=1)
    feature_map.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Ansatz
    ansatz = efficient_su2(num_qubits=num_features, reps=3)
    ansatz.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Training
    optimizer = COBYLA(maxiter=150)
    sampler = Sampler()
    
    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback_graph,
        )
    objective_func_vals = []
    
    start = time.time()
    vqc.fit(train_features, train_labels)
    elapsed = time.time() - start
    print("Training time: " + str(round(elapsed)) + " seconds")

    # Evaluation
    train_score = vqc.score(train_features, train_labels)
    test_score = vqc.score(test_features, test_labels)

    print("Quantum VQC on the training dataset: " + str(train_score))
    print("Quantum VQC on the test dataset: " + str(test_score))

def hardtrain(trainsize, testsize, iterations):
    # Make sure trainsize + testsize is less than the total number of events
    # It's something like 50,000 in this cas so shouldn't be a problem
    
    # Load data
    background_data = np.loadtxt("bkg.csv", delimiter=',', skiprows=1)
    signal_data = np.loadtxt("ggf_signal.csv", delimiter= ',', skiprows=1)

    # Feature normalisation
    background_data_norm = standardise(background_data)
    signal_data_norm = standardise(signal_data)

    # Get input and output data
    full_in, full_out = get_io(background_data_norm, signal_data_norm)
    full_in = full_in[:trainsize]
    full_out = full_out[:trainsize].T
    
    # Create test data
    background_test = standardise(background_data)
    signal_test = standardise(signal_data)
    test_in, test_out = get_io(background_test, signal_test) 
    test_in = test_in[trainsize:(trainsize+testsize)]
    test_out = test_out[trainsize:(trainsize+testsize)].T

    # ZZ feature map
    num_features = full_in.shape[1]
    print(num_features)
    
    feature_map = zz_feature_map(feature_dimension=num_features, reps=1)
    feature_map.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Ansatz
    ansatz = efficient_su2(num_qubits=num_features, reps=3)
    ansatz.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Training
    optimizer = COBYLA(maxiter=iterations)
    sampler = Sampler()
    
    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback_graph,
        )
    objective_func_vals = []
    
    # Train and time model
    start = time.time()
    vqc.fit(full_in, full_out)
    elapsed = time.time() - start
    print("Training time: " + str(round(elapsed)) + " seconds")

    # Evaluation
    train_score = vqc.score(full_in, full_out)
    test_score = vqc.score(test_in, test_out)
    
    # ROC Curve
    fpr, tpr, model_auc = get_ROC_curve(vqc, test_in, test_out)
    
    print("Quantum VQC on the training dataset: " + str(train_score))
    print("Quantum VQC on the test dataset: " + str(test_score))
    
    return train_score, test_score, elapsed, fpr, tpr, model_auc
    
def easytrain(trainsize, testsize, iterations):
    # Make sure trainsize + testsize is less than the total number of events
    # It's something like 50,000 in this cas so shouldn't be a problem
    
    # Get background data
    with open("bkg.csv", mode= 'r') as csvfile:
    
        background_data = csv.DictReader(csvfile)
        background_distribution = get_mass_distribution(background_data)
        
    # Get signal data    
    with open("ggf_signal.csv", mode= 'r') as csvfile:
       
        signal_data = csv.DictReader(csvfile)
        signal_distribution = get_mass_distribution(signal_data)
        
    # Normalise data
    background_data_norm = standardise(background_distribution)
    signal_data_norm = standardise(signal_distribution)
    
    print(background_data_norm)
    print(signal_data_norm)
    
    train_in, train_out = get_io(background_data_norm, signal_data_norm)
    test_in, test_out = get_io(background_data_norm, signal_data_norm)
    
    train_in = train_in[:trainsize]
    train_out = train_out[:trainsize]
    test_in = test_in[trainsize:(trainsize+testsize)]
    test_out = test_out[trainsize:(trainsize+testsize)]
    
    # ZZ feature map
    num_features = train_in.shape[1]
    print(num_features)
    
    feature_map = zz_feature_map(feature_dimension=num_features, reps=1)
    feature_map.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Ansatz
    ansatz = efficient_su2(num_qubits=num_features, reps=3)
    ansatz.decompose().draw(output="mpl", style="clifford", fold=20)
    
    # Training
    optimizer = COBYLA(maxiter=iterations)
    sampler = Sampler()
    
    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback_graph,
        )
    objective_func_vals = []
    
    # Train and time model
    start = time.time()
    vqc.fit(train_in, train_out)
    elapsed = time.time() - start
    print("Training time: " + str(round(elapsed)) + " seconds")

    # Evaluation
    train_score = vqc.score(train_in, train_out)
    test_score = vqc.score(test_in, test_out)
    
    # ROC Curve
    fpr, tpr, model_auc = get_ROC_curve(vqc, test_in, test_out)

    print("Quantum VQC on the training dataset: " + str(train_score))
    print("Quantum VQC on the test dataset: " + str(test_score))
    
    return train_score, test_score, elapsed, fpr, tpr, model_auc

def test_plot():
    
    train_score, test_score, elapsed, fpr, tpr, model_auc = hardtrain(250, 500, 100)
    
    print(fpr)
    
    plt.plot([0,1],[0,1], label="random")
    plt.plot(fpr, tpr)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.show()   

def trainsize_data(train_sizes:list, test_size:int, iterations:int, f):     
    
    # Initialise lists
    train_scores = []
    test_scores = []
    timings = []
    fprs = []
    tprs = []
    aucs = []
    
    # Train model for each # of events
    for train_size in train_sizes:
        
        # Get data for current model
        train_score, test_score, elapsed, fpr, tpr, model_auc = f(train_size, test_size, iterations)
        
        # Add data to array
        fprs.append(fpr)
        tprs.append(tpr)
        aucs.append(model_auc)
        train_scores.append(train_score)
        test_scores.append(test_score)
        timings.append(elapsed)

    return train_scores, test_scores, timings, fprs, tprs, aucs

def iterations_data(train_size:int, test_size:int, iterations:list, f): 

    # Initialise lists
    train_scores = []
    test_scores = []
    timings = []
    # Train model for each # of iterations
    for i in iterations:
        train_score, test_score, elapsed = f(train_size, test_size, i)
        train_scores.append(train_score)
        test_scores.append(test_score)
        timings.append(elapsed)

    return train_scores, test_scores, timings      

"""
train_sizes = [250, 500, 750, 1000, 1250, 1500]
iterations = 150
test_size = 500
train_scores, test_scores, timings = trainsize_data(train_sizes, test_size, iterations, easytrain)
print(train_scores)
print(test_scores) 
print(timings)   
save_data("easytrain_by_testsize.csv", train_sizes, test_size, iterations, train_scores, test_scores, timings)

train_sizes = [250, 500, 750, 1000, 1250, 1500]
iterations = 150
test_size = 500
train_scores, test_scores, timings = trainsize_data(train_sizes, test_size, iterations, hardtrain)
print(train_scores)
print(test_scores) 
print(timings)   
save_data("hardtrain_by_testsize.csv", train_sizes, test_size, iterations, train_scores, test_scores, timings)
"""