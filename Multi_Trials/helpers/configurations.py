# load main configurations
import argparse
import numpy as np

def setup_parameters():
    dict = {}

    # Data config
    dict['root_path'] = '/Users/asif/NUS/NUS Research/Code/QuantumML/SynGen-QML'
    # dict['data_path'] = 'Datasets\\creditcard.csv'
    # dict['checkpoint_path'] = 'Checkpoints\\checkpoint_temp.pth'

    # Paths for Linux
    # dict['root_path'] = '/home/svu/aiqbal/PythonCode/SynGen-QML'
    dict['data_path_cc'] = 'Datasets/creditcard.csv'
    dict['data_path_comp'] = 'Datasets/ComputerActivity/ComputerActivity.csv'
    dict['dataset'] = 'creditcard'
    dict['checkpoint_path'] = 'Checkpoints/checkpoint_test_8.pth'

    # data setup parameters
    dict['max_samples'] = 1500
    dict['use_gpu'] = True
    dict['nClass'] = 0  # class to keep -> non-fraud only
    dict['use_impfeats'] = 12  # based on FeatsImportance, how many to keep, None for all
    dict['pruning'] = True
    dict['trteperc'] = [0.9, 0.1]
    dict['nGroups'] = 2  # For data clustering
    # use feature clustering for grouping
    dict['use_clustering'] = True

    # Problem formulation
    dict['useGroups'] = 2  # how many feature groups to use in the experiment (num of models)
    dict['batch_size'] = 256
    dict['useScaleGenOut'] = False # scale and bias at Quantum Measurements!

    # Discriminator setting
    dict['nLayers'] = [64, 32, 1]
    dict['activation'] = 'GELU'

    # Training setting
    dict['epochs'] = 120
    dict['lr'] = [1e-2, 5e-3, 1e-3]
    dict['phase_sw'] = np.array([0.35, 0.8])
    # dict['phase_sw'] = [2,3]
    # for warmup, transition, and final phase

    # WGAN-GP setting
    dict['disc_steps'] = 2  # how many discriminator updates for a single Gen update
    dict['lambd'] = 5  # GP parameter

    # Quantum Parameters
    dict['useQTM'] = True  # not implemented -> Always true
    dict['entang'] = 'circular'  # full, linear, reverse_linear, circular (check n_local documentation)
    dict['qcct'] = 'nLoc'  # RealAmp, EFSU2, Pauli2D, nLoc
    dict['depth'] = 2
    dict['num_threads'] = 4

    # Ablation parameters
    dict['use_datareup'] = True
    dict['use_teachforcing'] = True

    # Preparing for experiment
    config = argparse.Namespace(**dict)

    return config