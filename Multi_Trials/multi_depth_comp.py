import time
from Multi_Trials.helpers.exp_main import Exp_Main
from Multi_Trials.helpers.configurations import setup_parameters
import os
import Multi_Trials.helpers.utilities_basic as utb
import pickle
import argparse

# ========================== Computer Activity dataset ==========================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Multi Depth Script for Computer Activity Dataset")
    parser.add_argument(
        "--qcct",  # Quantum CCT type
        type=str,
        default='nLoc',
        help="Value for qcct (e.g. 'nLoc', 'RealAmp', 'EFSU2', 'Pauli2D')"
    )
    args = parser.parse_args()
    # Call the file to generate the configuration variable
    config = setup_parameters()

    # config.root_path = '/home/svu/aiqbal/PythonCode/SynGen-QML'
    config.dataset = 'computer'

    # the parameters to train over are as follows
    config.qcct = args.qcct
    depth = [1, 2, 3, 4, 5]
    # using nLoc quantum circuit
    config.use_impfeats = 15
    config.batch_size = 128
    config.lr = [1e-2, 5e-3, 1e-3]
    config.epochs = 150
    config.lambd = 1.5
    config.max_samples = 2000
    # use feature clustering for grouping
    config.use_clustering = True
    # print the configuration
    for k, v in vars(config).items():
        print(f"{k}: {v}")

    for dep in depth:
        config.depth = dep
        cp_file_name = (f'checkpoint-{config.qcct}--depth-{dep}-comp_NoClustering.pth')
        folder_location = 'Multi_Trials/Checkpoints'
        config.checkpoint_path = os.path.join(folder_location, cp_file_name)
        print(f'Trial Starting: {cp_file_name}')
        time_start = time.time()

        exp_main = Exp_Main(config)
        _, _ = exp_main.train(verbose=False)
        # exp_main.load_state(config.checkpoint_path)
        # exp_main.config.root_path = 'F:\\NUS Dropbox\\Asif Iqbal\\NUS Research\\Code\\QuantumML\\SynGen-QML'

        loss_qgen, loss_disc = exp_main.print_losses(reply=True, verbose=False)
        diagnostic, quality_report = utb.syn_quality_check(exp_main, path='Multi_Trials')

        results = {'loss_qgen': loss_qgen,
                   'loss_disc': loss_disc,
                   'diagnostic': diagnostic,
                   'quality_report': quality_report}

        res_file_name = (f'results-{config.qcct}--depth-{dep}-comp_NoClustering.pkl')
        res_path = os.path.join(folder_location, res_file_name)

        with open(res_path, "wb") as f:
            pickle.dump(results, f)

        # load back
        # with open(res_path, "rb") as f:
        #     loaded_results = pickle.load(f)

        print(f'Training Complete....ish in {(time.time() - time_start) / 60:0.2f} minutes')
