# to setup the classical synthesizers
# import time
# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd

# to fix the debug error caused by clustering code 'clustering.fit_predict(combined_sim)'
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
#-------------------------------------
from Multi_Trials.helpers.configurations import setup_parameters
import os
import Multi_Trials.helpers.utilities_basic as utb
import pickle

from sdv.single_table import CTGANSynthesizer, CopulaGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdmetrics.reports.single_table import DiagnosticReport
from sdmetrics.reports.single_table import QualityReport
from sdmetrics.visualization import get_column_plot
from sdmetrics.single_table import NewRowSynthesis

if __name__ == '__main__':
    # Call the file to generate the configuration variable
    config = setup_parameters()

    # config.root_path = '/home/svu/aiqbal/PythonCode/SynGen-QML'   # Uncomment for HPC run
    config.root_path = '/Users/asif/NUS/NUS Research/Code/QuantumML/SynGen-QML'   # Uncomment for mac

    config.dataset = 'computer'
    config.use_impfeats = 15
    config.batch_size = 20  # keep it a multiple of pac=10
    config.epochs = 1500
    config.max_samples = 2000

    _, _, _, _, real_df = utb.data_provider(config) # Dataframe loaded

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=real_df)

    copulagansynth = CopulaGANSynthesizer(metadata=metadata, batch_size=config.batch_size,
                                  verbose=True, cuda=True, discriminator_dim=(128, 64),
                                  generator_dim=(256, 256), epochs=config.epochs)

    copulagansynth.fit(real_df)
    save_path = 'copulagan_computer_checkpoint.pt'
    copulagansynth.save(save_path)
    # copulagansynth.load(save_path)
    gen_df = copulagansynth.sample(num_rows=5000)
    gen_df.to_csv("copulaGANdf_computer.csv", index=False)
    # gen_df = pd.read_csv('copulaGANdf_computer.csv')
    diagnostic = DiagnosticReport()
    diagnostic.generate(real_df, gen_df, metadata.to_dict())

    validity_details = diagnostic.get_details('Data Validity')
    validity_details.head()

    quality_report = QualityReport()
    quality_report.generate(real_df, gen_df, metadata.to_dict())

