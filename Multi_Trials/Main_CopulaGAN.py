# to setup the classical synthesizers
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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

    config.root_path = '/home/svu/aiqbal/PythonCode/SynGen-QML'   # Uncomment for HPC run

    config.use_impfeats = 20
    config.batch_size = 20  # keep it a multiple of pac=10
    config.epochs = 3
    config.max_samples = 2000

    _, _, _, _, real_df = utb.data_provider(config) # Dataframe loaded

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=real_df)

    copulagansynth = CopulaGANSynthesizer(metadata=metadata, batch_size=config.batch_size,
                                  verbose=True, cuda=False, discriminator_dim=(128, 64),
                                  generator_dim=(256, 256), epochs=config.epochs)

    # copulagansynth.fit(real_df)
    save_path = 'copulagan_checkpoint.pt'
    # copulagansynth.save(save_path)
    copulagansynth.load(save_path)
    gen_df = copulagansynth.sample(num_rows=config.max_samples)
    gen_df.to_csv("copulaGANdf.csv", index=False)
    # # gen_df = pd.read_csv('copulaGANdf.csv')
    # diagnostic = DiagnosticReport()
    # diagnostic.generate(real_df, gen_df, metadata.to_dict())
    #
    # validity_details = diagnostic.get_details('Data Validity')
    # validity_details.head()
    #
    # quality_report = QualityReport()
    # quality_report.generate(real_df, gen_df, metadata.to_dict())
    #
    # # quality_report.get_details('Column Shapes')
    # # quality_report.get_details('Column Pair Trends')
    #
    # # calculate whether the synthetic data is new or whether it's an exact copy of the real data
    # NewRowSynthesis.compute(
    #     real_df,
    #     gen_df,
    #     metadata.to_dict()
    # )

    # Create a folder to store the plots
    # output_dir = "Multi_Trials/column_plots_CopulaGAN"
    # os.makedirs(output_dir, exist_ok=True)
    #
    # # Loop through all columns in your dataframe
    # for col in real_df.columns:
    #     try:
    #         # Generate the plot
    #         fig = get_column_plot(
    #             real_data=real_df,
    #             synthetic_data=gen_df,
    #             column_name=col,
    #         )
    #
    #         # Save to PNG (requires `kaleido` installed)
    #         save_path = os.path.join(output_dir, f"{col}")
    #         fig.write_image(save_path+'.png')
    #         # fig.write_html(save_path+'.html')
    #         fig.write_json(save_path+'.json')
    #         print(f"✅ Saved: {save_path}")
    #
    #     except Exception as e:
    #         print(f"⚠️ Could not plot column '{col}': {e}")
