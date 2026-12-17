import time
from Multi_Trials.helpers.exp_main import Exp_Main
from Multi_Trials.helpers.configurations import setup_parameters
import os
import Multi_Trials.helpers.utilities_basic as utb
import pickle


if __name__ == '__main__':
    # Call the file to generate the configuration variable
    config = setup_parameters()

    # the parameters to train over are as follows
    use_impfeats = [12, 16, 20]
    batch_size = [128, 256]
    lr = [[1e-2, 5e-3, 1e-3], [5e-3, 1e-3, 5e-4]]
    lambd = [2, 10]
    depth = [1, 2, 3, 4]

    # four configuration files would be used for 4 different trial instances
    # lr and lambd do not affect execution length, so these are chosen
    # The file name is 0_0 -> for lr and lambd
    ii, jj = 0, 0
    config.lambd = lambd[ii]
    config.lr = lr[jj]

    for uif in use_impfeats:
        config.use_impfeats = uif
        for bs in batch_size:
            config.batch_size = bs
            for dep in depth:
                config.depth = dep
                cp_file_name = (f'checkpoint_featSize-{uif}--batch-{bs}--depth-{dep}--lambd'
                             f'-{ii}--lr-{jj}.pth')
                folder_location = 'Multi_Trials/Checkpoints'
                config.checkpoint_path = os.path.join(folder_location, cp_file_name)
                print(f'Trial Starting: {cp_file_name}')

                time_start = time.time()

                exp_main = Exp_Main(config)
                _, _ = exp_main.train(verbose=False)

                loss_qgen, loss_disc = exp_main.print_losses(reply=True, verbose=False)
                diagnostic, quality_report = utb.syn_quality_check(exp_main)

                results = {'loss_qgen': loss_qgen,
                           'loss_disc': loss_disc,
                           'diagnostic': diagnostic,
                           'quality_report': quality_report}

                res_file_name = (f'results_featSize-{uif}--batch-{bs}--depth-{dep}--lambd'
                             f'-{ii}--lr-{jj}.pkl')
                res_path = os.path.join(folder_location, res_file_name)

                with open(res_path, "wb") as f:
                    pickle.dump(results, f)

                # load back
                # with open(res_path, "rb") as f:
                #     loaded_results = pickle.load(f)

                print(f'Training Complete....ish in {(time.time() - time_start)/60:0.2f} minutes')
