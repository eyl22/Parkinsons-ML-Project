import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import linear_sum_assignment
from scipy.stats import entropy
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings('ignore')

# ============================================================
# STEP 5 (UPGRADED): REPRODUCIBILITY ANCHOR + CONSENSUS SUPPORT
# ============================================================
# Purpose:
#   Make stability a central paper argument rather than a side check.
#
# Core logic:
#   1) Use the uploaded Step 3 subtype labels as the formal reference system.
#   2) Compare two rediscovery tracks:
#        - t-SNE + KMeans   (exact discovery-style rediscovery track)
#        - PCA + KMeans     (formal robustness anchor track)
#   3) Repeatedly subsample patients and quantify:
#        - run-to-run reproducibility
#        - agreement with the reported Step 3 labels
#        - preservation of pathway signatures
#        - patient-level label support and "core" members
#
# Paper use:
#   - Present t-SNE as the discovery view.
#   - Present PCA as the reproducibility anchor.
#   - Use the patient-level support and core-patient outputs downstream.
# ============================================================

# -------------------------------
# User settings
# -------------------------------
input_file = os.environ.get('STEP5_INPUT_FILE', 'patient_by_pathway_burden.csv')
reference_labels_file = os.environ.get('STEP5_REFERENCE_LABELS', 'step3_patient_subtypes.csv')
reference_signature_file = os.environ.get('STEP5_REFERENCE_SIGNATURES', 'step3_cluster_pathway_signatures.csv')

id_col = os.environ.get('STEP5_ID_COL', 'Patient_ID')
label_col = os.environ.get('STEP5_LABEL_COL', 'Subtype')

random_state = int(os.environ.get('STEP5_RANDOM_STATE', '123'))
final_k = int(os.environ.get('STEP5_K', '3'))

# Old Step 5 used these Step 3-style settings.
tsne_n_components = int(os.environ.get('STEP5_TSNE_COMPONENTS', '3'))
perplexity = float(os.environ.get('STEP5_TSNE_PERPLEXITY', '50.0'))
pca_n_components = int(os.environ.get('STEP5_PCA_COMPONENTS', '10'))

kmeans_init = os.environ.get('STEP5_KMEANS_INIT', 'random')
kmeans_n_init = int(os.environ.get('STEP5_KMEANS_N_INIT', '50'))
kmeans_max_iter = int(os.environ.get('STEP5_KMEANS_MAX_ITER', '500'))
kmeans_algorithm = os.environ.get('STEP5_KMEANS_ALGO', 'elkan')

subsample_fraction = float(os.environ.get('STEP5_SUBSAMPLE_FRACTION', '0.80'))
n_stability_runs = int(os.environ.get('STEP5_N_RUNS', '100'))
min_pairwise_overlap = int(os.environ.get('STEP5_MIN_OVERLAP', '30'))
core_support_threshold = float(os.environ.get('STEP5_CORE_SUPPORT_THRESHOLD', '0.80'))

include_tsne_track = os.environ.get('STEP5_INCLUDE_TSNE', '1') == '1'
build_cross_embedding_support = os.environ.get('STEP5_CROSS_EMBEDDING_SUMMARY', '1') == '1'

out_dir = os.environ.get('STEP5_OUT_DIR', 'step5_reproducibility_anchor_outputs_k=3')
os.makedirs(out_dir, exist_ok=True)

# -------------------------------
# Output files
# -------------------------------
clean_matrix_file = os.path.join(out_dir, 'step5_cleaned_pathway_matrix.csv')
reference_labels_used_file = os.path.join(out_dir, 'step5_reference_labels_used.csv')
reference_signatures_used_file = os.path.join(out_dir, 'step5_reference_signatures_used.csv')
full_data_comparison_file = os.path.join(out_dir, 'step5_full_data_track_comparison_vs_reference.csv')
overall_summary_file = os.path.join(out_dir, 'step5_overall_reproducibility_summary.csv')
pca_explained_variance_file = os.path.join(out_dir, 'step5_pca_explained_variance_full_data.csv')
text_summary_file = os.path.join(out_dir, 'step5_publication_summary.txt')
cross_embedding_support_file = os.path.join(out_dir, 'step5_cross_embedding_patient_support.csv')

track_files = {
    'PCA_anchor': {
        'assignments': os.path.join(out_dir, 'step5_pca_run_assignments_mapped_to_reference.csv'),
        'run_summary': os.path.join(out_dir, 'step5_pca_run_summary.csv'),
        'pairwise': os.path.join(out_dir, 'step5_pca_pairwise_ari.csv'),
        'consensus': os.path.join(out_dir, 'step5_pca_consensus_matrix.csv'),
        'support': os.path.join(out_dir, 'step5_pca_patient_label_support.csv'),
        'core': os.path.join(out_dir, 'step5_pca_core_patients.csv'),
        'sigcorr': os.path.join(out_dir, 'step5_pca_run_signature_correlations.csv'),
        'ari_hist': os.path.join(out_dir, 'step5_pca_pairwise_ari_hist.png'),
        'support_hist': os.path.join(out_dir, 'step5_pca_reference_support_hist.png'),
        'consensus_heatmap': os.path.join(out_dir, 'step5_pca_consensus_heatmap.png'),
        'subtype_sig_bar': os.path.join(out_dir, 'step5_pca_subtype_signature_corr_to_reference.png'),
    }
}

if include_tsne_track:
    track_files['tSNE_rediscovery'] = {
        'assignments': os.path.join(out_dir, 'step5_tsne_run_assignments_mapped_to_reference.csv'),
        'run_summary': os.path.join(out_dir, 'step5_tsne_run_summary.csv'),
        'pairwise': os.path.join(out_dir, 'step5_tsne_pairwise_ari.csv'),
        'consensus': os.path.join(out_dir, 'step5_tsne_consensus_matrix.csv'),
        'support': os.path.join(out_dir, 'step5_tsne_patient_label_support.csv'),
        'core': os.path.join(out_dir, 'step5_tsne_core_patients.csv'),
        'sigcorr': os.path.join(out_dir, 'step5_tsne_run_signature_correlations.csv'),
        'ari_hist': os.path.join(out_dir, 'step5_tsne_pairwise_ari_hist.png'),
        'support_hist': os.path.join(out_dir, 'step5_tsne_reference_support_hist.png'),
        'consensus_heatmap': os.path.join(out_dir, 'step5_tsne_consensus_heatmap.png'),
        'subtype_sig_bar': os.path.join(out_dir, 'step5_tsne_subtype_signature_corr_to_reference.png'),
    }

track_summary_plot = os.path.join(out_dir, 'step5_track_summary_bar.png')


# ============================================================
# Helpers
# ============================================================
def safe_read_csv(path):
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return None


def normalize_signature_df(sig_df):
    sig_df = sig_df.copy()
    first_col = sig_df.columns[0]
    sig_df = sig_df.rename(columns={first_col: 'Pathway'})
    sig_df['Pathway'] = sig_df['Pathway'].astype(str)
    sig_df = sig_df.set_index('Pathway')
    for i in range(final_k):
        col = f'Subtype_{i}'
        if col not in sig_df.columns:
            sig_df[col] = np.nan
    for col in ['Max_Mean', 'Min_Mean', 'Range']:
        if col not in sig_df.columns:
            sig_df[col] = np.nan
    keep = [f'Subtype_{i}' for i in range(final_k)] + ['Max_Mean', 'Min_Mean', 'Range']
    return sig_df[keep]


def clean_feature_matrix(df):
    df = df.copy()
    if id_col not in df.columns:
        raise ValueError(f"Missing ID column: {id_col}")
    df[id_col] = df[id_col].astype(str)
    df = df.sort_values(id_col).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c != id_col]
    X = df[feature_cols].copy()
    if X.isnull().sum().sum() > 0:
        X = X.fillna(0)
    dup_mask = X.T.duplicated()
    dup_cols = X.columns[dup_mask].tolist()
    X = X.loc[:, ~dup_mask.values].copy()
    const_mask = X.nunique(dropna=False) <= 1
    const_cols = X.columns[const_mask].tolist()
    X = X.loc[:, ~const_mask.values].copy()
    clean_df = pd.concat([df[[id_col]], X], axis=1)
    return clean_df, dup_cols, const_cols


def subtype_cols():
    return [f'Subtype_{i}' for i in range(final_k)]


def make_signature_table(X_df, labels):
    tmp = X_df.copy()
    tmp['Subtype'] = np.asarray(labels)
    sig = tmp.groupby('Subtype')[X_df.columns].mean().T
    sig.columns = [f'Subtype_{int(c)}' for c in sig.columns]
    for col in subtype_cols():
        if col not in sig.columns:
            sig[col] = np.nan
    sig = sig[subtype_cols()]
    sig['Max_Mean'] = sig[subtype_cols()].max(axis=1)
    sig['Min_Mean'] = sig[subtype_cols()].min(axis=1)
    sig['Range'] = sig['Max_Mean'] - sig['Min_Mean']
    sig = sig.sort_values('Range', ascending=False)
    sig.index.name = 'Pathway'
    return sig


def common_signatures(sig_a, sig_b):
    a = sig_a[subtype_cols()].copy()
    b = sig_b[subtype_cols()].copy()
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    a = a[mask]
    b = b[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def flattened_signature_corr(ref_sig, run_sig):
    ref, run = common_signatures(ref_sig, run_sig)
    return safe_corr(ref[subtype_cols()].values.flatten(), run[subtype_cols()].values.flatten())


def per_subtype_signature_corr(ref_sig, run_sig):
    ref, run = common_signatures(ref_sig, run_sig)
    rows = []
    for i in range(final_k):
        rows.append({
            'Reference_Subtype': i,
            'Signature_Correlation': safe_corr(ref[f'Subtype_{i}'].values, run[f'Subtype_{i}'].values)
        })
    return pd.DataFrame(rows)


def best_overlap_mapping(reference_labels, raw_labels):
    contingency = np.zeros((final_k, final_k), dtype=int)
    for r, t in zip(reference_labels, raw_labels):
        contingency[int(r), int(t)] += 1
    cost = contingency.max() - contingency
    row_ind, col_ind = linear_sum_assignment(cost)
    target_to_reference = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    return contingency, target_to_reference


def apply_mapping(raw_labels, target_to_reference):
    raw_labels = np.asarray(raw_labels)
    mapped = np.empty_like(raw_labels)
    for raw_lab, ref_lab in target_to_reference.items():
        mapped[raw_labels == raw_lab] = ref_lab
    return mapped.astype(int)


def fit_kmeans(X, seed):
    km = KMeans(
        n_clusters=final_k,
        init=kmeans_init,
        random_state=seed,
        n_init=kmeans_n_init,
        max_iter=kmeans_max_iter,
        algorithm=kmeans_algorithm,
    )
    labels = km.fit_predict(X)
    return km, labels


def fit_tsne(X_scaled, seed):
    tsne = TSNE(n_components=tsne_n_components, perplexity=perplexity, random_state=seed)
    emb = tsne.fit_transform(X_scaled)
    extra = {'tSNE_KL_Divergence': float(tsne.kl_divergence_)}
    return emb, extra


def fit_pca(X_scaled, seed):
    n_comp = min(pca_n_components, X_scaled.shape[0], X_scaled.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    emb = pca.fit_transform(X_scaled)
    extra = {
        'PCA_N_Components_Used': int(n_comp),
        'PCA_Cumulative_Explained_Variance': float(np.sum(pca.explained_variance_ratio_))
    }
    return emb, extra, pca


def compare_labels(reference_labels, mapped_labels):
    return {
        'ARI_To_Reference': float(adjusted_rand_score(reference_labels, mapped_labels)),
        'NMI_To_Reference': float(normalized_mutual_info_score(reference_labels, mapped_labels)),
        'Accuracy_To_Reference': float(np.mean(np.asarray(reference_labels) == np.asarray(mapped_labels))),
    }


def subtype_size_string(labels):
    counts = pd.Series(labels).value_counts().sort_index()
    return ', '.join([f'{int(k)}:{int(v)}' for k, v in counts.items()])


def center_alignment_mapping(reference_centers, target_centers):
    dist = np.zeros((final_k, final_k), dtype=float)
    for i in range(final_k):
        for j in range(final_k):
            dist[i, j] = np.linalg.norm(reference_centers[i] - target_centers[j])
    row_ind, col_ind = linear_sum_assignment(dist)
    target_to_reference = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    score = float(dist[row_ind, col_ind].sum())
    return target_to_reference, score


def pairwise_run_ari(assign_df):
    run_ids = sorted(assign_df['Run'].unique())
    rows = []
    for i, run_a in enumerate(run_ids):
        df_a = assign_df.loc[assign_df['Run'] == run_a, [id_col, 'Mapped_Subtype']].copy()
        for run_b in run_ids[i + 1:]:
            df_b = assign_df.loc[assign_df['Run'] == run_b, [id_col, 'Mapped_Subtype']].copy()
            merged = pd.merge(df_a, df_b, on=id_col, how='inner', suffixes=('_a', '_b'))
            overlap = merged.shape[0]
            ari = adjusted_rand_score(merged['Mapped_Subtype_a'], merged['Mapped_Subtype_b']) if overlap >= min_pairwise_overlap else np.nan
            rows.append({'Run_A': run_a, 'Run_B': run_b, 'Overlap_N': overlap, 'ARI': ari})
    return pd.DataFrame(rows)


def co_clustering_matrix(assign_df, all_ids):
    ids = [str(x) for x in all_ids]
    idx_map = {pid: i for i, pid in enumerate(ids)}
    together = np.zeros((len(ids), len(ids)), dtype=float)
    same = np.zeros((len(ids), len(ids)), dtype=float)
    for run_id, sub in assign_df.groupby('Run'):
        pids = sub[id_col].astype(str).tolist()
        labs = sub['Mapped_Subtype'].astype(int).tolist()
        for i in range(len(pids)):
            ii = idx_map[pids[i]]
            together[ii, ii] += 1
            same[ii, ii] += 1
            for j in range(i + 1, len(pids)):
                jj = idx_map[pids[j]]
                together[ii, jj] += 1
                together[jj, ii] += 1
                if labs[i] == labs[j]:
                    same[ii, jj] += 1
                    same[jj, ii] += 1
    with np.errstate(divide='ignore', invalid='ignore'):
        consensus = np.divide(same, together, out=np.zeros_like(same), where=together > 0)
    return pd.DataFrame(consensus, index=ids, columns=ids)


def patient_support_table(assign_df, reference_df):
    ref_lookup = dict(zip(reference_df[id_col].astype(str), reference_df[label_col].astype(int)))
    rows = []
    for pid, sub in assign_df.groupby(id_col):
        pid = str(pid)
        labs = sub['Mapped_Subtype'].astype(int).tolist()
        n = len(labs)
        counts = pd.Series(labs).value_counts().sort_index().to_dict()
        ref_label = int(ref_lookup[pid])
        ref_match_count = int(sum(x == ref_label for x in labs))
        ref_support = ref_match_count / n if n > 0 else np.nan
        label_series = pd.Series(labs).value_counts()
        most_freq = int(label_series.idxmax()) if n > 0 else np.nan
        most_freq_prop = float(label_series.max() / n) if n > 0 else np.nan
        probs = np.array([counts.get(i, 0) for i in range(final_k)], dtype=float)
        probs = probs / probs.sum() if probs.sum() > 0 else probs
        ent = float(entropy(probs, base=2)) if probs.sum() > 0 else np.nan
        row = {
            id_col: pid,
            'Reference_Subtype': ref_label,
            'N_Runs_Seen': n,
            'Reference_Label_Match_Count': ref_match_count,
            'Reference_Label_Support': ref_support,
            'Most_Frequent_Mapped_Label': most_freq,
            'Most_Frequent_Label_Proportion': most_freq_prop,
            'Label_Entropy_Bits': ent,
            'Core_Patient': bool((most_freq == ref_label) and (ref_support >= core_support_threshold)),
        }
        for i in range(final_k):
            row[f'Count_Label_{i}'] = int(counts.get(i, 0))
            row[f'Prop_Label_{i}'] = float(counts.get(i, 0) / n) if n > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['Reference_Subtype', 'Reference_Label_Support', id_col], ascending=[True, False, True])


def plot_hist(values, title, xlabel, outfile):
    vals = pd.Series(values).dropna()
    plt.figure(figsize=(7, 5))
    plt.hist(vals, bins=20)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_heatmap(mat_df, title, outfile):
    plt.figure(figsize=(8, 7))
    plt.imshow(mat_df.values, aspect='auto', vmin=0, vmax=1)
    plt.colorbar(label='Consensus')
    plt.title(title)
    plt.xlabel('Patients')
    plt.ylabel('Patients')
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_subtype_corr(sigcorr_df, title, outfile):
    plt.figure(figsize=(7, 5))
    plt.bar(sigcorr_df['Reference_Subtype'].astype(str), sigcorr_df['Signature_Correlation'])
    plt.ylim(-1, 1)
    plt.xlabel('Reference subtype')
    plt.ylabel('Correlation to reference signature')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def plot_track_summary_bar(summary_df, outfile):
    metrics = ['Mean_Pairwise_ARI', 'Mean_Run_ARI_To_Reference', 'Mean_Reference_Label_Support']
    x = np.arange(len(metrics))
    width = 0.35 if summary_df.shape[0] > 1 else 0.6
    plt.figure(figsize=(9, 5))
    for idx, (_, row) in enumerate(summary_df.iterrows()):
        offset = (idx - (summary_df.shape[0] - 1) / 2.0) * width
        plt.bar(x + offset, [row[m] for m in metrics], width=width, label=row['Track'])
    plt.xticks(x, [m.replace('_', ' ') for m in metrics], rotation=15, ha='right')
    plt.ylabel('Value')
    plt.title('Central reproducibility metrics by track')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()


def build_text_summary(full_df, overall_df):
    lines = []
    lines.append('UPGRADED STEP 5: REPRODUCIBILITY ANCHOR SUMMARY')
    lines.append('=' * 58)
    lines.append('')
    lines.append('This script anchors Step 5 to the uploaded Step 3 subtype labels, rather than only comparing unsupervised reruns to themselves.')
    lines.append('')
    lines.append('Full-data comparisons against the reported Step 3 labels:')
    for _, row in full_df.iterrows():
        lines.append(
            f"- {row['Track']}: ARI={row['ARI_vs_Reference']:.4f}, accuracy={row['Accuracy_vs_Reference']:.4f}, "
            f"mean subtype-signature corr={row['Mean_Subtype_Signature_Correlation_vs_Reference']:.4f}, "
            f"flattened signature corr={row['Flattened_Signature_Correlation_vs_Reference']:.4f}."
        )
    lines.append('')
    lines.append('Subsampling-based central reproducibility metrics:')
    for _, row in overall_df.iterrows():
        lines.append(
            f"- {row['Track']}: mean pairwise ARI={row['Mean_Pairwise_ARI']:.4f}, "
            f"mean run ARI to reference={row['Mean_Run_ARI_To_Reference']:.4f}, "
            f"mean reference-label support={row['Mean_Reference_Label_Support']:.4f}, "
            f"core-patient fraction={row['Core_Patient_Fraction']:.4f}."
        )
    lines.append('')
    if overall_df.shape[0] >= 2:
        recommended = overall_df.sort_values(['Mean_Pairwise_ARI', 'Mean_Reference_Label_Support'], ascending=False).iloc[0]['Track']
        lines.append(f'Recommended paper framing: use {recommended} as the formal reproducibility anchor and keep the other track as the discovery / comparison view.')
    else:
        recommended = overall_df.iloc[0]['Track']
        lines.append(f'Recommended paper framing: use {recommended} as the formal reproducibility anchor.')
    lines.append('')
    lines.append('Downstream use:')
    lines.append('- Use the core-patient file for stricter high-confidence analyses.')
    lines.append('- Keep the original Step 3 labels as the reported system unless you intentionally decide to redefine subtype labels and rerun downstream analyses.')
    return '\n'.join(lines)


# ============================================================
# Load and prepare data
# ============================================================
print('Loading files...')
feature_df = pd.read_csv(input_file)
labels_df = pd.read_csv(reference_labels_file)
labels_df[id_col] = labels_df[id_col].astype(str)
labels_df[label_col] = labels_df[label_col].astype(int)
labels_df = labels_df.sort_values(id_col).reset_index(drop=True)
labels_df.to_csv(reference_labels_used_file, index=False)

clean_df, dup_cols, const_cols = clean_feature_matrix(feature_df)
clean_df.to_csv(clean_matrix_file, index=False)

analysis_df = pd.merge(clean_df, labels_df[[id_col, label_col]], on=id_col, how='inner')
analysis_df = analysis_df.sort_values(id_col).reset_index(drop=True)

patient_ids = analysis_df[id_col].astype(str).reset_index(drop=True)
reference_labels = analysis_df[label_col].astype(int).to_numpy()
X_clean = analysis_df.drop(columns=[id_col, label_col]).copy()

reference_sig_uploaded = safe_read_csv(reference_signature_file)
reference_sig_recomputed = make_signature_table(X_clean, reference_labels)
if reference_sig_uploaded is not None:
    reference_sig_uploaded = normalize_signature_df(reference_sig_uploaded)
    overlap = reference_sig_recomputed.index.intersection(reference_sig_uploaded.index)
    if len(overlap) >= max(10, int(0.5 * len(reference_sig_recomputed))):
        reference_signatures = reference_sig_uploaded.loc[overlap].copy()
        for col in ['Max_Mean', 'Min_Mean', 'Range']:
            if reference_signatures[col].isna().all():
                reference_signatures[col] = reference_sig_recomputed.loc[overlap, col]
        reference_source = 'uploaded_step3_cluster_pathway_signatures'
    else:
        reference_signatures = reference_sig_recomputed.copy()
        reference_source = 'recomputed_from_step3_patient_subtypes'
else:
    reference_signatures = reference_sig_recomputed.copy()
    reference_source = 'recomputed_from_step3_patient_subtypes'
reference_signatures.to_csv(reference_signatures_used_file)

print(f'Patients: {analysis_df.shape[0]}')
print(f'Clean pathway features: {X_clean.shape[1]}')
print(f'Duplicate features removed: {len(dup_cols)}')
print(f'Constant features removed: {len(const_cols)}')
print(f'Reference signatures used: {reference_source}')


# ============================================================
# Full-data track fits
# ============================================================
print('\nBuilding full-data track comparisons...')
X_scaled_full = StandardScaler().fit_transform(X_clean)
track_ctx = {}
full_rows = []

if include_tsne_track:
    tsne_emb_full, tsne_extra = fit_tsne(X_scaled_full, random_state)
    km_tsne_full, tsne_raw_full = fit_kmeans(tsne_emb_full, random_state)
    _, tsne_target_to_ref = best_overlap_mapping(reference_labels, tsne_raw_full)
    tsne_mapped_full = apply_mapping(tsne_raw_full, tsne_target_to_ref)
    tsne_sig_full = make_signature_table(X_clean, tsne_mapped_full)
    tsne_sigcorr = per_subtype_signature_corr(reference_signatures, tsne_sig_full)
    tsne_metrics = compare_labels(reference_labels, tsne_mapped_full)
    full_rows.append({
        'Track': 'tSNE_rediscovery',
        'ARI_vs_Reference': tsne_metrics['ARI_To_Reference'],
        'NMI_vs_Reference': tsne_metrics['NMI_To_Reference'],
        'Accuracy_vs_Reference': tsne_metrics['Accuracy_To_Reference'],
        'Mean_Subtype_Signature_Correlation_vs_Reference': float(tsne_sigcorr['Signature_Correlation'].mean()),
        'Flattened_Signature_Correlation_vs_Reference': flattened_signature_corr(reference_signatures, tsne_sig_full),
        'Cluster_Sizes': subtype_size_string(tsne_mapped_full),
        'Mapping_Method': 'full_data_overlap_to_reference',
    })
    ordered_centers = np.vstack([
        km_tsne_full.cluster_centers_[next(raw for raw, ref in tsne_target_to_ref.items() if ref == ref_label)]
        for ref_label in range(final_k)
    ])
    track_ctx['tSNE_rediscovery'] = {
        'kind': 'tsne',
        'ordered_reference_centers': ordered_centers,
    }

pca_emb_full, pca_extra, pca_model_full = fit_pca(X_scaled_full, random_state)
pca_var_df = pd.DataFrame({
    'PC': [f'PC{i+1}' for i in range(pca_emb_full.shape[1])],
    'Explained_Variance_Ratio': pca_model_full.explained_variance_ratio_,
    'Cumulative_Explained_Variance': np.cumsum(pca_model_full.explained_variance_ratio_),
})
pca_var_df.to_csv(pca_explained_variance_file, index=False)

km_pca_full, pca_raw_full = fit_kmeans(pca_emb_full, random_state)
_, pca_target_to_ref = best_overlap_mapping(reference_labels, pca_raw_full)
pca_mapped_full = apply_mapping(pca_raw_full, pca_target_to_ref)
pca_sig_full = make_signature_table(X_clean, pca_mapped_full)
pca_sigcorr = per_subtype_signature_corr(reference_signatures, pca_sig_full)
pca_metrics = compare_labels(reference_labels, pca_mapped_full)
full_rows.append({
    'Track': 'PCA_anchor',
    'ARI_vs_Reference': pca_metrics['ARI_To_Reference'],
    'NMI_vs_Reference': pca_metrics['NMI_To_Reference'],
    'Accuracy_vs_Reference': pca_metrics['Accuracy_To_Reference'],
    'Mean_Subtype_Signature_Correlation_vs_Reference': float(pca_sigcorr['Signature_Correlation'].mean()),
    'Flattened_Signature_Correlation_vs_Reference': flattened_signature_corr(reference_signatures, pca_sig_full),
    'Cluster_Sizes': subtype_size_string(pca_mapped_full),
    'Mapping_Method': 'full_data_overlap_to_reference',
})
ordered_centers = np.vstack([
    km_pca_full.cluster_centers_[next(raw for raw, ref in pca_target_to_ref.items() if ref == ref_label)]
    for ref_label in range(final_k)
])
track_ctx['PCA_anchor'] = {
    'kind': 'pca',
    'ordered_reference_centers': ordered_centers,
}

full_df = pd.DataFrame(full_rows)
full_df.to_csv(full_data_comparison_file, index=False)
print(full_df)


# ============================================================
# Repeated subsampling
# ============================================================
print('\nRunning reproducibility loop...')
subsample_n = int(round(subsample_fraction * analysis_df.shape[0]))
track_assignments = {track: [] for track in track_ctx}
track_run_summaries = {track: [] for track in track_ctx}
track_sigcorr_rows = {track: [] for track in track_ctx}

for run_idx in range(1, n_stability_runs + 1):
    seed = random_state + run_idx
    rng = np.random.RandomState(seed)
    chosen_idx = np.sort(rng.choice(analysis_df.shape[0], size=subsample_n, replace=False))

    X_sub = X_clean.iloc[chosen_idx].reset_index(drop=True)
    ids_sub = patient_ids.iloc[chosen_idx].reset_index(drop=True)
    ref_sub = reference_labels[chosen_idx]
    X_scaled_sub = StandardScaler().fit_transform(X_sub)

    for track_name, ctx in track_ctx.items():
        if ctx['kind'] == 'tsne':
            emb_sub, extra = fit_tsne(X_scaled_sub, seed)
        else:
            emb_sub, extra, _ = fit_pca(X_scaled_sub, seed)

        km_sub, raw_sub = fit_kmeans(emb_sub, seed)
        center_target_to_ref, center_score = center_alignment_mapping(ctx['ordered_reference_centers'], km_sub.cluster_centers_)
        mapped_sub = apply_mapping(raw_sub, center_target_to_ref)

        assign_df = pd.DataFrame({
            id_col: ids_sub.astype(str),
            'Run': run_idx,
            'Mapped_Subtype': mapped_sub,
        })
        track_assignments[track_name].append(assign_df)

        metrics = compare_labels(ref_sub, mapped_sub)
        run_sig = make_signature_table(X_sub, mapped_sub)
        flat_sig_corr = flattened_signature_corr(reference_signatures, run_sig)
        subtype_sigcorr = per_subtype_signature_corr(reference_signatures, run_sig)

        counts = pd.Series(mapped_sub).value_counts().sort_index()
        summary = {
            'Run': run_idx,
            'Seed': seed,
            'Subsample_N': len(ids_sub),
            'Cluster_Sizes': subtype_size_string(mapped_sub),
            'Min_Cluster_Size': int(counts.min()),
            'Max_Cluster_Size': int(counts.max()),
            'Center_Mapping_Score': center_score,
            'Flattened_Signature_Correlation_To_Reference': flat_sig_corr,
        }
        summary.update(metrics)
        summary.update(extra)
        for i in range(final_k):
            summary[f'Cluster_{i}_Size'] = int(counts.get(i, 0))
        track_run_summaries[track_name].append(summary)

        for _, row in subtype_sigcorr.iterrows():
            track_sigcorr_rows[track_name].append({
                'Run': run_idx,
                'Reference_Subtype': int(row['Reference_Subtype']),
                'Signature_Correlation': row['Signature_Correlation'],
            })

    if run_idx == 1 or run_idx % 10 == 0 or run_idx == n_stability_runs:
        print(f'Completed run {run_idx}/{n_stability_runs}')


# ============================================================
# Save track outputs + summaries
# ============================================================
overall_rows = []
support_tables = {}

for track_name in track_ctx:
    assign_df = pd.concat(track_assignments[track_name], axis=0, ignore_index=True)
    run_summary_df = pd.DataFrame(track_run_summaries[track_name])
    sigcorr_df = pd.DataFrame(track_sigcorr_rows[track_name])
    pairwise_df = pairwise_run_ari(assign_df)
    consensus_df = co_clustering_matrix(assign_df, patient_ids)
    support_df = patient_support_table(assign_df, analysis_df[[id_col, label_col]])
    core_df = support_df.loc[support_df['Core_Patient']].copy()

    support_tables[track_name] = support_df.copy()

    assign_df.to_csv(track_files[track_name]['assignments'], index=False)
    run_summary_df.to_csv(track_files[track_name]['run_summary'], index=False)
    pairwise_df.to_csv(track_files[track_name]['pairwise'], index=False)
    consensus_df.to_csv(track_files[track_name]['consensus'])
    support_df.to_csv(track_files[track_name]['support'], index=False)
    core_df.to_csv(track_files[track_name]['core'], index=False)
    sigcorr_df.to_csv(track_files[track_name]['sigcorr'], index=False)

    pairwise_vals = pairwise_df['ARI'].dropna()
    subtype_sig_means = sigcorr_df.groupby('Reference_Subtype')['Signature_Correlation'].mean().reset_index()

    overall_rows.append({
        'Track': track_name,
        'N_Runs': int(run_summary_df.shape[0]),
        'Mean_Pairwise_ARI': float(pairwise_vals.mean()) if len(pairwise_vals) > 0 else np.nan,
        'Median_Pairwise_ARI': float(pairwise_vals.median()) if len(pairwise_vals) > 0 else np.nan,
        'Std_Pairwise_ARI': float(pairwise_vals.std(ddof=1)) if len(pairwise_vals) > 1 else np.nan,
        'Mean_Run_ARI_To_Reference': float(run_summary_df['ARI_To_Reference'].mean()),
        'Median_Run_ARI_To_Reference': float(run_summary_df['ARI_To_Reference'].median()),
        'Mean_Run_Accuracy_To_Reference': float(run_summary_df['Accuracy_To_Reference'].mean()),
        'Mean_Flattened_Signature_Correlation_To_Reference': float(run_summary_df['Flattened_Signature_Correlation_To_Reference'].mean()),
        'Mean_Subtype_Signature_Correlation_To_Reference': float(subtype_sig_means['Signature_Correlation'].mean()),
        'Mean_Reference_Label_Support': float(support_df['Reference_Label_Support'].mean()),
        'Median_Reference_Label_Support': float(support_df['Reference_Label_Support'].median()),
        'Core_Patient_Count': int(core_df.shape[0]),
        'Core_Patient_Fraction': float(core_df.shape[0] / support_df.shape[0]),
        'Mean_Min_Cluster_Size': float(run_summary_df['Min_Cluster_Size'].mean()),
        'Mean_Max_Cluster_Size': float(run_summary_df['Max_Cluster_Size'].mean()),
    })

    # Plots
    plot_hist(pairwise_df['ARI'], f'{track_name}: pairwise ARI across subsample runs', 'Adjusted Rand Index', track_files[track_name]['ari_hist'])
    plot_hist(support_df['Reference_Label_Support'], f'{track_name}: patient-level support for Step 3 label', 'Reference label support', track_files[track_name]['support_hist'])
    plot_heatmap(consensus_df, f'{track_name}: patient co-clustering consensus', track_files[track_name]['consensus_heatmap'])
    plot_subtype_corr(subtype_sig_means, f'{track_name}: subtype signature correlation to Step 3 reference', track_files[track_name]['subtype_sig_bar'])

overall_df = pd.DataFrame(overall_rows)
overall_df.to_csv(overall_summary_file, index=False)
plot_track_summary_bar(overall_df, track_summary_plot)
print('\nOverall reproducibility summary:')
print(overall_df)


# ============================================================
# Cross-embedding support summary
# ============================================================
if build_cross_embedding_support and len(support_tables) >= 2:
    merged = None
    for track_name, df_track in support_tables.items():
        tmp = df_track[[id_col, 'Reference_Subtype', 'Reference_Label_Support', 'Most_Frequent_Mapped_Label', 'Most_Frequent_Label_Proportion', 'Core_Patient']].copy()
        tmp = tmp.rename(columns={
            'Reference_Label_Support': f'{track_name}_Reference_Label_Support',
            'Most_Frequent_Mapped_Label': f'{track_name}_Most_Frequent_Mapped_Label',
            'Most_Frequent_Label_Proportion': f'{track_name}_Most_Frequent_Label_Proportion',
            'Core_Patient': f'{track_name}_Core_Patient',
        })
        if merged is None:
            merged = tmp
        else:
            merged = pd.merge(merged, tmp.drop(columns=['Reference_Subtype']), on=id_col, how='inner')
    support_cols = [c for c in merged.columns if c.endswith('_Reference_Label_Support')]
    core_cols = [c for c in merged.columns if c.endswith('_Core_Patient')]
    merged['Mean_Cross_Embedding_Reference_Support'] = merged[support_cols].mean(axis=1)
    merged['Core_In_All_Tracks'] = merged[core_cols].all(axis=1)
    merged = merged.sort_values(['Reference_Subtype', 'Mean_Cross_Embedding_Reference_Support', id_col], ascending=[True, False, True])
    merged.to_csv(cross_embedding_support_file, index=False)
    print(f'Cross-embedding support file saved: {cross_embedding_support_file}')


# ============================================================
# Text summary
# ============================================================
text_summary = build_text_summary(full_df, overall_df)
with open(text_summary_file, 'w', encoding='utf-8') as f:
    f.write(text_summary)

print('\n' + text_summary)
print('\nMain output directory:', out_dir)
