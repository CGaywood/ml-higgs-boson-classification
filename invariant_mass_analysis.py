# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 13:48:49 2026

@author: Chester Omotosho-Gaywood
"""

import math
import csv
import matplotlib.pyplot as plt
from pylorentz import Momentum4

#------------------------------------------------------------------------------

def get_mass_distribution(data):
    
    total_masses = []   #invariant masses of two photon systems
    
    for row in data:
        
        p1 = Momentum4.e_eta_phi_pt(float(row["y1_E"]), float(row["y1_eta"]), float(row["y1_phi"]), float(row["y1_pt"]))
        p2 = Momentum4.e_eta_phi_pt(float(row["y2_E"]), float(row["y2_eta"]), float(row["y2_phi"]), float(row["y2_pt"]))
        p_total = p1 + p2
        total_mass = p_total.m
        total_masses.append(total_mass)
        
    return total_masses

def amount_within_bounds(lower, upper, distribution) -> float:
    
    bounded_count = 0
    for value in distribution:
        if lower < value < upper:
            bounded_count += 1
    
    return bounded_count/len(distribution)

#------------------------------------------------------------------------------

# Get background data
with open("bkg.csv", mode= 'r') as csvfile:
    
    background_data = csv.DictReader(csvfile)
    background_distribution = get_mass_distribution(background_data)

# Get signal data    
with open("ggf_signal.csv", mode= 'r') as csvfile:
    
    signal_data = csv.DictReader(csvfile)
    signal_distribution = get_mass_distribution(signal_data)
    
# Plot data
ax = plt.subplot()
plt.hist(background_distribution, bins=200, density=True)
plt.hist(signal_distribution, bins=200, density=True)
ax.set_xlim([105000,160000])
plt.show()

# Check what percentage of data fits within bounds
background_proportion = amount_within_bounds(121000, 129000, background_distribution)
signal_proportion = amount_within_bounds(121000, 129000, signal_distribution)

print(background_proportion)
print(signal_proportion)