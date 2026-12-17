# This code replaces the quantum circuits within HiQ-GAN framework with an MLP. The rest of the code is
# unchanged. - Ablation for VQC
import time
from Multi_Trials.helpers.exp_main import Exp_Main
from Multi_Trials.helpers.configurations import setup_parameters
import matplotlib.pyplot as plt
import numpy as np
import os
import Multi_Trials.helpers.utilities_basic as utb
import pickle
import argparse

# to fix the debug error caused by clustering code 'clustering.fit_predict(combined_sim)'
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# ========================== Computer Activity dataset ==========================
if __name__ == '__main__':
    # Call the file to generate the configuration variable
    config = setup_parameters()

    # config.root_path = '/home/svu/aiqbal/PythonCode/SynGen-QML'

    # the parameters to train over are as follows
    # for CCF - use the best performing nLoc with depth 5
    # for CA - use the best performing EFSU2 with depth 4
    config.dataset = 'computer' # computer , creditcard
    config.depth = 4
    config.qcct = 'EFSU2'                # 'nLoc', 'RealAmp', 'EFSU2', 'Pauli2D'
    config.use_datareup = True
    config.use_teachforcing = False
    config.lr = [5e-3, 5e-3, 5e-3]  # No teacher forcing -> all training in the 'final' phase
    config.phase_sw = np.array([0.0, 0.01])

    # using nLoc quantum circuit
    config.use_impfeats = 15    # 15, 20
    config.batch_size = 128
    # config.lr = [1e-2, 5e-3, 1e-3]

    config.epochs = 150
    config.lambd = 1.5
    config.max_samples = 2000

    # print the configuration
    for k, v in vars(config).items():
        print(f"{k}: {v}")


    cp_file_name = (f'checkpoint-{config.qcct}-{config.dataset}-TF-{int(config.use_teachforcing)}.pth')
    folder_location = 'Multi_Trials/TETC_R2/Checkpoints'
    config.checkpoint_path = os.path.join(folder_location, cp_file_name)
    print(f'Trial Starting: {cp_file_name}')
    time_start = time.time()

    exp_main = Exp_Main(config)
    _, _ = exp_main.train(verbose=False)
    # exp_main.load_state(config.checkpoint_path)
    # exp_main.config.root_path = 'F:\\NUS Dropbox\\Asif Iqbal\\NUS Research\\Code\\QuantumML\\SynGen-QML'

    loss_qgen, loss_disc = exp_main.print_losses(reply=True, verbose=True)
    diagnostic, quality_report = utb.syn_quality_check(exp_main, path='Multi_Trials')
    plt.savefig(f'{cp_file_name}.pdf', bbox_inches='tight')

    results = {'loss_qgen': loss_qgen,
               'loss_disc': loss_disc,
               'diagnostic': diagnostic,
               'quality_report': quality_report}

    res_file_name = (f'checkpoint-{config.qcct}-{config.dataset}-TF-{int(config.use_teachforcing)}.pkl')
    res_path = os.path.join(config.root_path, folder_location, res_file_name)

    with open(res_path, "wb") as f:
        pickle.dump(results, f)

    # load back
    # with open(res_path, "rb") as f:
    #     loaded_results = pickle.load(f)

    print(f'Training Complete....ish in {(time.time() - time_start) / 60:0.2f} minutes')

