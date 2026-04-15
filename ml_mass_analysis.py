# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 04:08:39 2026

@author: Chester Omotosho-Gaywood
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import os
os.environ['KERAS_BACKEND'] = 'torch'
import keras
from keras.models import Sequential
from keras.layers import Dense
from sklearn.metrics import roc_curve, auc

#------------------------------------------------------------------------------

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
    
    return full_data[:,0:8], full_data[:,8]

def plot_metrics(metric, metric_label):
    
    plt.plot(metric)
    plt.xlabel('Epoch')
    plt.ylabel(metric_label)
    plt.show()
    
def get_ROC_curve(model, test_in, test_out):
    
    predictions = model.predict(test_in)
    print("# of Predictions:" + str(len(predictions)))
    fpr, tpr, thresholds = roc_curve(test_out, predictions)
    model_auc = auc(fpr, tpr)
    
    return fpr, tpr, model_auc   
    
#------------------------------------------------------------------------------
  
def main(trainsize, testsize, epochs):
    
    # Load data
    background_data = np.loadtxt("bkg.csv", delimiter=',', skiprows=1)
    signal_data = np.loadtxt("ggf_signal.csv", delimiter= ',', skiprows=1)
    
    # Feature normalisation
    background_data_norm = standardise(background_data)
    signal_data_norm = standardise(signal_data)

    # Get input and output data
    full_in, full_out = get_io(background_data_norm, signal_data_norm)
    full_in = full_in[:trainsize]
    full_out = full_out[:trainsize]
    
    # Define model
    model = Sequential()
    model.add(Dense(12, input_shape = (8,), activation='relu'))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
       
    # Create test data
    background_test = standardise(background_data)
    signal_test = standardise(signal_data)
    test_in, test_out = get_io(background_test, signal_test)
    test_in = test_in[trainsize:(trainsize+testsize)]
    test_out = test_out[trainsize:(trainsize+testsize)]
    
    # Compile model
    model.compile(loss='binary_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy', keras.metrics.AUC(name='auc')]
                  )
    
    start = time.time()
    # Fit model to data
    history = model.fit(full_in, full_out,
                        batch_size=10,
                        epochs=epochs,
                        validation_data=(test_in,test_out),
                        validation_freq=10
                        )
    elapsed = time.time() - start
    
    # Plot metrics
    plot_metrics(history.history['accuracy'], 'Accuracy')
    plot_metrics(history.history['auc'], 'AUC')
    plot_metrics(history.history['loss'], 'Loss')
    plot_metrics(history.history['val_accuracy'], 'val_accuracy')
    plot_metrics(history.history['val_auc'], 'val_auc')
    plot_metrics(history.history['val_loss'], 'val_loss')

    # Evaluate Model
    loss, accuracy, *other_metrics = model.evaluate(test_in, test_out)
    train_loss, train_accuracy, *other_metrics = model.evaluate(full_in, full_out)
    print('Loss: ' + str(loss))
    print('Accuracy: ' + str(accuracy*100))
    print(other_metrics)

    loss, accuracy, *other_metrics = model.evaluate(test_in, test_out)
    
    fpr, tpr, model_auc = get_ROC_curve(model, test_in, test_out)
    
    return loss, accuracy, train_accuracy, elapsed, model, fpr, tpr, model_auc

def test_plot():
    
    loss, accuracy, elapsed, model, fpr, tpr = main(250, 500, 150)
    
    print(fpr)
    
    plt.plot([0,1],[0,1], label="random")
    plt.plot(fpr, tpr)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.show()

def trainsize_data(train_sizes:list, test_size:int, iterations:int):     
    
    # Initialise lists
    test_scores = []
    train_scores = []
    timings = []
    fprs = []
    tprs = []
    aucs = []
    
    # Train model for each # of events
    for train_size in train_sizes:
        
        # Get data for current model
        loss, test_score, train_score, elapsed, model, fpr, tpr, model_auc = main(train_size, test_size, iterations)
        
        # Add data to array
        fprs.append(fpr)
        tprs.append(tpr)
        aucs.append(model_auc)
        train_scores.append(train_score)
        test_scores.append(test_score)
        timings.append(elapsed)

    return train_scores, test_scores, timings, fprs, tprs, aucs
