# to setup the classical synthesizers
import time
import numpy as np
import matplotlib.pyplot as plt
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
    config.epochs = 1500
    config.max_samples = 2000

    _, _, _, _, real_df = utb.data_provider(config) # Dataframe loaded

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=real_df)

    ctgansynth = CTGANSynthesizer(metadata=metadata, batch_size=config.batch_size,
                                  verbose=True, cuda=True, discriminator_dim=(128, 64),
                                  generator_dim=(256, 256), epochs=config.epochs)
    ctgansynth.fit(real_df)
    save_path = 'ctgan_checkpoint.pt'
    ctgansynth.save(save_path)

    gen_df = ctgansynth.sample(num_rows=config.max_samples)

    diagnostic = DiagnosticReport()
    diagnostic.generate(real_df, gen_df, metadata.to_dict())

    validity_details = diagnostic.get_details('Data Validity')
    validity_details.head()

    quality_report = QualityReport()
    quality_report.generate(real_df, gen_df, metadata.to_dict())

    # quality_report.get_details('Column Shapes')
    # quality_report.get_details('Column Pair Trends')

    # calculate whether the synthetic data is new or whether it's an exact copy of the real data
    NewRowSynthesis.compute(
        real_df,
        gen_df,
        metadata.to_dict()
    )

    # Create a folder to store the plots
    output_dir = "column_plots_CTGAN"
    os.makedirs(output_dir, exist_ok=True)

    # Loop through all columns in your dataframe
    for col in real_df.columns:
        try:
            # Generate the plot
            fig = get_column_plot(
                real_data=real_df,
                synthetic_data=gen_df,
                column_name=col,
            )

            # Save to PNG (requires `kaleido` installed)
            save_path = os.path.join(output_dir, f"{col}.html")
            # fig.write_image(save_path)
            fig.write_html(save_path)
            print(f"✅ Saved: {save_path}")

        except Exception as e:
            print(f"⚠️ Could not plot column '{col}': {e}")