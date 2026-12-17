import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.under_sampling import NearMiss
from collections import Counter
import os
import sys
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mutual_info_score
from sklearn.metrics.pairwise import rbf_kernel
from scipy.stats import spearmanr
from sklearn.cluster import SpectralClustering
from sklearn.model_selection import train_test_split

from sdmetrics.reports.single_table import DiagnosticReport
from sdv.metadata import SingleTableMetadata
from sdmetrics.reports.single_table import QualityReport
from sdmetrics.visualization import get_column_plot

import torch
from torch.utils.data import Dataset, DataLoader

def prepare_groups(nG=3, nClass=None, pruning=True, verbose=False,
                   data_path='./Datasets/creditcard.csv', max_samples=None, feats_keep=None,
                   use_clustering=True):
    # nClass for different cases
    # if None, then all data with downsampling, 0 -> Non-Fraud only, 1 -> Fraud only
    df = pd.read_csv(data_path)

    df.drop(columns="Time", inplace=True)
    df['Log Amount'] = np.log(df.pop('Amount') + 0.001)

    if verbose:
        print('No Frauds', round(df['Class'].value_counts()[0] / len(df) * 100, 2), '% of the dataset')
        print('Frauds', round(df['Class'].value_counts()[1] / len(df) * 100, 2), '% of the dataset')

    # Which feats to keep based on Feats Importance scores
    if feats_keep is not None:
        df = df[feats_keep+['Class']]

    # ------ Implement outlier removal - Keep focus on main data distribution
    # ---- AFTER TESTING, TRY TO REMOVE THIS STEP, AS THIS DISTURBS CLASS DISTRIBUTIONS ------------- #
    df0 = df[df["Class"] == 0].copy()
    df1 = df[df["Class"] == 1].copy()  # leave fraud untouched
    df0_clean = df0.copy()

    if pruning:
        for col in df0_clean.columns:
            if col == 'Class': continue
            lower = df0_clean[col].quantile(0.02)
            upper = df0_clean[col].quantile(0.98)
            df0_clean = df0_clean[(df0_clean[col] >= lower) & (df0_clean[col] <= upper)]  # REMOVE
            # df0_clean[col] = df0_clean[col].clip(lower, upper)  # CLIP only (gets spikes at the distribution end
        if verbose:
            df0_clean.hist(bins=100)
            plt.suptitle('After Pruning, Only Non-Fraud Cases')

    # -----------------------------------------------------------
    # differentiating whether to use both or a single class data
    if nClass is None:
        df_clean = pd.concat([df0_clean, df1], axis=0)

        # --------------------- Downsampling with care
        x = df_clean.drop(columns='Class')
        y = df_clean['Class']
        nm1 = NearMiss(version=1)
        nm2 = NearMiss(version=2)
        nm3 = NearMiss(version=3)
        x_res_1, y_res_1 = nm1.fit_resample(x, y)
        x_res_2, y_res_2 = nm2.fit_resample(x, y)
        x_res_3, y_res_3 = nm3.fit_resample(x, y)

        # Data to analyze now
        x_res = pd.concat([x_res_1[y_res_1 == 0], x_res_2[y_res_2 == 0], x_res_3[y_res_3 == 0]], axis=0).drop_duplicates()
    elif nClass == 0:
        x_res = df0_clean.drop(columns='Class')
    elif nClass == 1:
        x_res = df1.drop(columns='Class')

    if max_samples is not None:
        x_res = x_res.sample(n=max_samples, random_state=42, replace=False)

    # --------------------------------------------------------
    scaler = MinMaxScaler(feature_range=(-1.0,1.0))
    x_ = scaler.fit_transform(x_res.values)
    x_res_scaled = pd.DataFrame(x_, columns=x_res.columns)

    if verbose:
        x_res_scaled.hist(bins=100)
        plt.suptitle('After DownSampling and Scaling')

    # ---------------
    corr_matrix, _ = spearmanr(x_res_scaled)
    n_feats = x_res_scaled.shape[1]

    # --- Mutual information matrix (discretize features) ---
    X_disc = (x_res_scaled * 10).astype(int)
    mi_matrix = np.zeros((n_feats, n_feats))
    for i in range(n_feats):
        for j in range(i, n_feats):
            mi = mutual_info_score(X_disc.iloc[:, i], X_disc.iloc[:, j])
            mi_matrix[i, j] = mi_matrix[j, i] = mi

    # ------------------- Combine and cluster
    corr_sim = np.abs(corr_matrix)
    corr_sim = (corr_sim - corr_sim.min()) / (corr_sim.max() - corr_sim.min())
    mi_sim = (mi_matrix - mi_matrix.min()) / (mi_matrix.max() - mi_matrix.min())
    combined_sim = 0.5 * corr_sim + 0.5 * mi_sim

    clustering = SpectralClustering(n_clusters=nG, affinity="precomputed", random_state=69)
    labels = clustering.fit_predict(combined_sim)

    groups = []
    # whether to use the clustering for grouping or not
    if use_clustering:
        for g in range(nG):
            groups = groups + [[x_res_scaled.columns[i] for i in range(n_feats) if labels[i] == g]]
            print(f"Group {g}: {groups[g]}")
    else:

        num_cols = len(feats_keep)
        max_num = num_cols // nG
        for g in range(nG):
            if g < (nG-1):
                groups = groups + [feats_keep[g*max_num:max_num*(g+1)]]
            else:
                groups = groups + [feats_keep[g*max_num:]]
            print(f"Group {g}: {groups[g]}")

    # --- Visualization ---
    if verbose:
        order = np.argsort(labels)
        ordered_sim = combined_sim[order][:, order]
        ordered_features = [x_res.columns[i] for i in order]

        plt.figure(figsize=(10, 8))
        sns.heatmap(ordered_sim, xticklabels=ordered_features, yticklabels=ordered_features, cmap="viridis")
        plt.title("Feature Similarity (Correlation + MI) with Grouping")

    # Print within group and cross group affinities
    print(within_group_affinity(combined_sim, labels))
    print(cross_group_affinity(combined_sim, labels))
    return x_res_scaled, groups, combined_sim, scaler

def within_group_affinity(A, labels):
    """
    Returns the average affinity within each cluster.
    """
    results = {}

    for cluster in np.unique(labels):
        idx = np.where(labels == cluster)[0]

        vals = []
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                vals.append(A[idx[i], idx[j]])

        results[cluster] = np.mean(vals)

    return results

def cross_group_affinity(A, labels):
    """
    Returns the average affinity between every pair of clusters.
    """
    results = {}

    clusters = np.unique(labels)

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):

            idx1 = np.where(labels == clusters[i])[0]
            idx2 = np.where(labels == clusters[j])[0]

            vals = []

            for r in idx1:
                for c in idx2:
                    vals.append(A[r, c])

            results[(clusters[i], clusters[j])] = np.mean(vals)

    return results

def prepare_groups_computer(nG=3, pruning=True, verbose=False,
                            data_path='./Datasets/ComputerActivity/ComputerActivity.csv',
                            max_samples=None, feats_keep=None, use_clustering=True):
    df = pd.read_csv(data_path)
    # Which feats to keep based on Feats Importance scores
    if feats_keep is not None:
        df0_clean = df[feats_keep]

    if pruning:
        for col in df0_clean.columns:
            lower = df0_clean[col].quantile(0.02)
            upper = df0_clean[col].quantile(0.98)
            df0_clean = df0_clean[(df0_clean[col] >= lower) & (df0_clean[col] <= upper)]  # REMOVE


    if max_samples is not None:
        df0_clean = df0_clean.sample(n=max_samples, random_state=42, replace=False)

    # --------------------------------------------------------
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    x_ = scaler.fit_transform(df0_clean.values)
    x_res_scaled = pd.DataFrame(x_, columns=df0_clean.columns)

# ---------------
    corr_matrix, _ = spearmanr(x_res_scaled)
    n_feats = x_res_scaled.shape[1]

    # --- Mutual information matrix (discretize features) ---
    X_disc = (x_res_scaled * 10).astype(int)
    mi_matrix = np.zeros((n_feats, n_feats))
    for i in range(n_feats):
        for j in range(i, n_feats):
            mi = mutual_info_score(X_disc.iloc[:, i], X_disc.iloc[:, j])
            mi_matrix[i, j] = mi_matrix[j, i] = mi

    # ------------------- Combine and cluster
    corr_sim = np.abs(corr_matrix)
    corr_sim = (corr_sim - corr_sim.min()) / (corr_sim.max() - corr_sim.min())
    mi_sim = (mi_matrix - mi_matrix.min()) / (mi_matrix.max() - mi_matrix.min())
    combined_sim = 0.5 * corr_sim + 0.5 * mi_sim

    clustering = SpectralClustering(n_clusters=nG, affinity="precomputed", random_state=69)
    labels = clustering.fit_predict(combined_sim)

    groups = []
    # whether to use the clustering for grouping or not
    if use_clustering:
        for g in range(nG):
            groups = groups + [[x_res_scaled.columns[i] for i in range(n_feats) if labels[i] == g]]
            print(f"Group {g}: {groups[g]}")
    else:
        num_cols = len(feats_keep)
        max_num = num_cols // nG
        for g in range(nG):
            if g < (nG - 1):
                groups = groups + [feats_keep[g * max_num:max_num * (g + 1)]]
            else:
                groups = groups + [feats_keep[g * max_num:]]
            print(f"Group {g}: {groups[g]}")

    # Print within group and cross group affinities
    print(within_group_affinity(combined_sim, labels))
    print(cross_group_affinity(combined_sim, labels))

    return x_res_scaled, groups, combined_sim, scaler


class DatasetFraud(Dataset):
    def __init__(self, dataframe, groups, scaler, max_samples):
        self.data = dataframe
        self.groups = groups
        self.nG = len(groups)
        self.data_g = [self.data[groups[i]].values for i in range(self.nG)]
        self.scaler = scaler
        self.max_samples = max_samples


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tensor_list = []
        for ii in range(self.nG):
            tensor_list.append(torch.tensor(self.data_g[ii][idx]))

        return tensor_list


def data_provider(config):
    batch_size = config.batch_size
    if config.dataset == 'creditcard':
        dp = config.data_path_cc
    elif config.dataset == 'computer':
        dp = config.data_path_comp

    data_path = os.path.join(config.root_path, dp)
    feats_sorted_importance_fraud = ['V14', 'V10', 'V4', 'V12', 'V17', 'V11', 'V7', 'V16', 'V3', 'V2', 'V9',
       'Log Amount', 'V18', 'V19', 'V21', 'V5', 'V20', 'V8', 'V6', 'V26', 'V1',
       'V27', 'V28', 'V13', 'V22', 'V23', 'V15', 'V25', 'V24']
    feats_sorted_importance_computer = ['usr', 'freeswap', 'runqsz', 'vflt', 'freemem', 'scall', 'swrite', 'ppgin',
       'sread', 'wchar', 'exec', 'rchar', 'pflt', 'pgin', 'lread', 'ppgout',
       'fork', 'pgout', 'pgfree', 'lwrite', 'atch', 'pgscan']

    if config.use_impfeats is not None:
        if config.dataset == 'creditcard':
            feats_keep = feats_sorted_importance_fraud[:config.use_impfeats]
        elif config.dataset == 'computer':
            feats_keep = feats_sorted_importance_computer[:config.use_impfeats]
    else:
        feats_keep = None
    if config.dataset == 'creditcard':
        data, groups, csim, scaler = prepare_groups(nG=config.nGroups, nClass=config.nClass,
                                                pruning=config.pruning, verbose=False,
                                                data_path=data_path, max_samples=config.max_samples,
                                                feats_keep=feats_keep, use_clustering=config.use_clustering)
    elif config.dataset == 'computer':
        data, groups, csim, scaler = prepare_groups_computer(nG=config.nGroups,
                                                    pruning=config.pruning, verbose=False,
                                                    data_path=data_path, max_samples=config.max_samples,
                                                    feats_keep=feats_keep, use_clustering=config.use_clustering)

    train_df, test_df = train_test_split(data[:config.max_samples], test_size=config.trteperc[1], random_state=69)

    train_dataset = DatasetFraud(train_df, groups, scaler, config.max_samples)
    test_dataset = DatasetFraud(test_df, groups, scaler, config.max_samples)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataset, train_loader, test_dataset, test_loader, data


# --------- HSIC function -------
def hsic(x, y, sigma=1.0):
    K = rbf_kernel(x.reshape(-1, 1), x.reshape(-1, 1), gamma=1.0/(2*sigma**2))
    L = rbf_kernel(y.reshape(-1, 1), y.reshape(-1, 1), gamma=1.0/(2*sigma**2))
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n))/n
    Kc, Lc = H@K@H, H@K@H
    result = np.trace(Kc @ Lc) / (n**2)
    return result

# ---- Normalized HSIC -----
def nhsic(x, y, sigma=1.0):
    hsic_xy = hsic(x, y, sigma=sigma)
    hsic_xx = hsic(x, x, sigma=sigma)
    hsic_yy = hsic(y, y, sigma=sigma)
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy + 1e-9))

# ----- Extract Numerical results -----
def syn_quality_check(exp_main, nsamps=1500, verbose=False, path=None):
    # generate some synthetic samples and save if requested

    gen_samples = exp_main.gen_samples(nsamps)
    groups = exp_main.train_loader.dataset.groups
    col_names = groups[0] + groups[1]
    gen_df = pd.DataFrame(gen_samples, columns=col_names)
    real_df = exp_main.data_df[gen_df.columns]
    if verbose:
        gen_df.hist(bins=100), plt.suptitle('Generated Samples')
        real_df.hist(bins=100), plt.suptitle('Original Samples')

    if path is not None:
        save_path = os.path.join(exp_main.config.root_path, path, f"{exp_main.config.qcct}_{exp_main.config.depth}_df_computer.csv")
        gen_df.to_csv(save_path, index=False)


    # Now onto SDMETRICS based checks
    # Load metadata from DataFrame
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=real_df)

    diagnostic = DiagnosticReport()
    diagnostic.generate(real_df, gen_df, metadata.to_dict())

    validity_details = diagnostic.get_details('Data Validity')
    validity_details.head()

    quality_report = QualityReport()
    quality_report.generate(real_df, gen_df, metadata.to_dict())

    return diagnostic, quality_report

# TSNE plots
def tsne_visualize(df, pts=250):
    # points to show = pts
    from sklearn.manifold import TSNE
    import random

    labels = list(df.keys())
    names = ['nLoc', 'nLoc2', 'EFSU2', 'Pauli2D', 'RealAmp', 'InputData']
    colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray']

    plt.figure(dpi=200)
    plt.grid()
    ii = -1  # for color and name indexing
    for key, val in df.items():
        ii+=1
        data = val.to_numpy()
        if key == 'nloc_scm': continue
        reduced_data = TSNE(n_components=2, random_state=42).fit_transform(data)
        indices = random.sample(range(1, data.shape[1]), pts)
        plt.scatter(reduced_data[indices, 0], reduced_data[indices, 1], label=names[ii],
                    linewidth=0.2, edgecolors='none', c=colors[ii])
    plt.legend(loc='best', markerscale=2)
    plt.title('2D Projection')
    plt.xlabel('z(1)', fontsize=14), plt.ylabel('z(2)', fontsize=14)
    plt.show()





