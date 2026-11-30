# Stage-2 Advanced Ensemble Script
# Adds cluster-wise blending, residual LightGBM correction, isotonic calibration
# Assumes previous feature extraction steps ran and produced:
# X_train_scaled, X_test_scaled, y_train_log, y_train_raw, meta features etc.
# If you want, run the full v3 script first (the one that produced OOFs), then run this block.
# Or run this as a standalone full script — it includes the full pipeline (rebuilds features).

import os, re, gc
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error
from scipy.optimize import nnls

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# -----------------------
# CONFIG (adjust if needed)
# -----------------------
BASE_PATH = "/content/drive/MyDrive/images"
TRAIN_CSV_PATH = f"{BASE_PATH}/local_datasets/train_local.csv"
TEST_CSV_PATH = f"{BASE_PATH}/local_datasets/test_local.csv"
TEXT_EMB_PATH = f"{BASE_PATH}/text_embeddings/train_text_embeddings_clip512.npy"
IMG_EMB_PATH = f"{BASE_PATH}/image_embeddings/train_image_embeddings.npy"
TEST_TEXT_EMB_PATH = f"{BASE_PATH}/text_embeddings/test_text_embeddings_clip512.npy"
TEST_IMG_EMB_PATH = f"{BASE_PATH}/image_embeddings/test_image_embeddings.npy"
OUTPUT_PATH = f"{BASE_PATH}/predictions/test_out_stage2.csv"

SEED = 42
KF_SPLITS = 5
TFIDF_DIM = 128
PCA_TEXT_DIMS = 128
PCA_IMG_DIMS = 128
N_TEXT_CLUSTERS = 50   # cluster count used for cluster-wise blending
KNN_K = 10
USE_GPU = True

BASE_N_ESTIMATORS = 800

print("Config ready. SEED:", SEED, "KF:", KF_SPLITS, "TFIDF_DIM:", TFIDF_DIM, "Clusters:", N_TEXT_CLUSTERS, "GPU:", USE_GPU)

# -----------------------
# Helper functions
# -----------------------
def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom[denom == 0] = 1e-8
    return 100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom)

def normalize_unit_qty_and_weight(text):
    t = str(text).lower().replace(',', '')
    unit_qty = 0.0; unit = 'none'; pack = 1; total_weight_g = 0.0
    m = re.search(r'(\d{1,4})\s*[x×]\s*(\d{1,5}(?:\.\d+)?)\s*(ml|l|g|gram|kg|oz|ounce|lb)\b', t)
    if m:
        pack = int(m.group(1)); unit_qty = float(m.group(2)); unit = m.group(3)
    else:
        m2 = re.search(r'(\d{1,5}(?:\.\d+)?)\s*(ml|l|g|gram|kg|oz|ounce|lb)\s*[x×]\s*(\d{1,4})', t)
        if m2:
            unit_qty = float(m2.group(1)); unit = m2.group(2); pack = int(m2.group(3))
        else:
            m3 = re.search(r'(?:pack of|case of|pk of)\s*(\d{1,4})', t)
            if m3: pack = int(m3.group(1))
            else:
                m4 = re.search(r'(\d{1,4})\s*(?:-pack|-count|ct|units)\b', t)
                if m4: pack = int(m4.group(1))
            m5 = re.search(r'(\d{1,5}(?:\.\d+)?)\s*(ml|l|g|gram|kg|oz|ounce|lb)\b', t)
            if m5:
                unit_qty = float(m5.group(1)); unit = m5.group(2)
    unit_key = 'count'
    if 'g' in unit or 'gram' in unit: unit_key = 'g'
    elif unit == 'kg': unit_key = 'kg'
    elif 'ml' in unit: unit_key = 'ml'
    elif unit.startswith('l'): unit_key = 'l'
    elif unit in ('oz','ounce'): unit_key = 'oz'
    elif unit in ('lb','pound'): unit_key = 'lb'
    if unit_key == 'g': total_weight_g = unit_qty * pack
    elif unit_key == 'kg': total_weight_g = unit_qty * 1000.0 * pack
    elif unit_key == 'ml': total_weight_g = unit_qty * pack
    elif unit_key == 'l': total_weight_g = unit_qty * 1000.0 * pack
    elif unit_key == 'oz': total_weight_g = unit_qty * 28.3495 * pack
    elif unit_key == 'lb': total_weight_g = unit_qty * 453.592 * pack
    return {'unit_qty_per_item': unit_qty, 'unit_measure': unit_key, 'pack_count': pack, 'total_weight_g': total_weight_g}

def extract_brand_proxy_safe(text):
    t = str(text)
    m = re.search(r'Brand:\s*(.*?)(?:\n|$)', t)
    if m and m.group(1).strip():
        brand_raw = m.group(1).strip()
    else:
        m2 = re.search(r'Item Name:\s*(.*?)(?:Bullet Point 1:|Product Description:|Value:|$)', t, re.DOTALL)
        if m2 and m2.group(1).strip():
            parts = m2.group(1).strip().split()
            brand_raw = parts[0] if parts else 'none'
        else:
            brand_raw = 'none'
    brand = re.sub(r'[^a-zA-Z0-9 ]', ' ', str(brand_raw)).strip().lower()
    noise = {'premium','original','deluxe','the','new','brand','product'}
    bp = [w for w in brand.split() if w not in noise]
    return bp[0] if bp else brand

# -----------------------
# LOAD DATA (full 75k)
# -----------------------
print("Loading data...")
train_df = pd.read_csv(TRAIN_CSV_PATH)
test_df = pd.read_csv(TEST_CSV_PATH)
y_train = train_df['price'].values
y_train_log = np.log1p(y_train)
print("Loaded shapes:", train_df.shape, test_df.shape)

# -----------------------
# Extract catalog features (vectorized loop)
# -----------------------
print("Extracting catalog features...")
def extract_features_from_series(series):
    feats = []
    for t in series.fillna('').astype(str):
        d = {}
        d['char_count'] = len(t)
        d['word_count'] = len(t.split())
        d['digit_count'] = sum(c.isdigit() for c in t)
        d['special_char_count'] = sum(not c.isalnum() and not c.isspace() for c in t)
        d['uppercase_ratio'] = sum(1 for c in t if c.isupper()) / max(len(t),1)
        d['bullet_count'] = len(re.findall(r'bullet point \d+:', t.lower()))
        d['has_description'] = int('product description:' in t.lower())
        q = normalize_unit_qty_and_weight(t)
        d.update(q)
        m = re.search(r'Value:\s*([\d\.]+)', t)
        d['value_extracted'] = float(m.group(1)) if m else 0.0
        d['total_units'] = d['value_extracted'] * max(d.get('pack_count',1),1) if d.get('value_extracted',0)>0 else d.get('pack_count',1)
        d['normalized_weight_g'] = (d['total_weight_g'] / max(d.get('pack_count',1),1)) if d.get('total_weight_g',0)>0 else 0.0
        um = d.get('unit_measure','count')
        if 'g' in um: d['unit_std'] = 'Gram'
        elif 'kg' in um: d['unit_std'] = 'Kilogram'
        elif 'ml' in um or um=='l': d['unit_std'] = 'Volume'
        elif 'oz' in um or 'lb' in um: d['unit_std'] = 'Ounce'
        else: d['unit_std'] = 'Count'
        d['brand_proxy'] = extract_brand_proxy_safe(t)
        tl = t.lower()
        d['is_premium'] = int(any(w in tl for w in ['premium','luxury','gourmet','artisanal']))
        d['is_health'] = int(any(w in tl for w in ['organic','natural','non-gmo','vegan','gluten']))
        d['is_bulk'] = int(any(w in tl for w in ['bulk','case','wholesale','food service']))
        feats.append(d)
    return pd.DataFrame(feats)

cat_train_raw = extract_features_from_series(train_df['catalog_content'])
cat_test_raw = extract_features_from_series(test_df['catalog_content'])
print("Catalog extraction done.")

# -----------------------
# brand aggregates (train) and merge into cat dfs
# -----------------------
print("Computing brand aggregates from training data...")
brand_prices = pd.DataFrame({'brand': cat_train_raw['brand_proxy'], 'price': train_df['price']})
brand_agg = brand_prices.groupby('brand')['price'].agg(['mean','median','std','count']).rename(columns={
    'mean':'brand_mean','median':'brand_median','std':'brand_std','count':'brand_count'
}).fillna(0)
# reduce brands to top set and merge
def reduce_brand_series(s, topN=100):
    vc = s.value_counts()
    top = set(vc[vc>5].index.tolist()[:topN])
    return s.apply(lambda x: x if x in top else 'Other')

cat_train_raw['brand_reduced'] = reduce_brand_series(cat_train_raw['brand_proxy'], topN=100)
cat_test_raw['brand_reduced'] = cat_test_raw['brand_proxy'].apply(lambda x: x if x in brand_agg.index else 'Other')

brand_agg_reset = brand_agg.reset_index()
cat_train = cat_train_raw.merge(brand_agg_reset, how='left', left_on='brand_reduced', right_on='brand')
cat_test = cat_test_raw.merge(brand_agg_reset, how='left', left_on='brand_reduced', right_on='brand')

global_mean = train_df['price'].mean()
global_median = train_df['price'].median()
for df in [cat_train, cat_test]:
    df['brand_mean'] = df['brand_mean'].fillna(global_mean)
    df['brand_median'] = df['brand_median'].fillna(global_median)
    df['brand_std'] = df['brand_std'].fillna(0.0)
    df['brand_count'] = df['brand_count'].fillna(0).astype(int)

# remove redundant columns
for df in [cat_train, cat_test]:
    for c in ['brand','brand_proxy']:
        if c in df.columns:
            try: df.drop(columns=[c], inplace=True)
            except: pass

# -----------------------
# KNN neighborhood price features (text embeddings)
# -----------------------
print("Loading text embeddings and computing KNN neighborhood price features...")
X_text_emb = np.load(TEXT_EMB_PATH)
X_text_emb_test = np.load(TEST_TEXT_EMB_PATH)

# ensure alignment: use full 75k
X_text_emb = X_text_emb[:len(train_df)]
X_text_emb_test = X_text_emb_test[:len(test_df)]

pca_txt = PCA(n_components=min(PCA_TEXT_DIMS, X_text_emb.shape[1]), random_state=SEED)
X_text_reduced = pca_txt.fit_transform(X_text_emb)
X_text_reduced_test = pca_txt.transform(X_text_emb_test)

nbrs = NearestNeighbors(n_neighbors=KNN_K+1, algorithm='auto', n_jobs=-1).fit(X_text_reduced)
dist, idx = nbrs.kneighbors(X_text_reduced)
train_prices = train_df['price'].values
knn_price_mean = []; knn_price_median = []
for i in range(len(train_prices)):
    neigh_ix = idx[i,1:]
    neigh_prices = train_prices[neigh_ix]
    knn_price_mean.append(neigh_prices.mean() if len(neigh_prices)>0 else np.nan)
    knn_price_median.append(np.median(neigh_prices) if len(neigh_prices)>0 else np.nan)
cat_train['knn_price_mean'] = knn_price_mean
cat_train['knn_price_median'] = knn_price_median

# test knn
dist_t, idx_t = nbrs.kneighbors(X_text_reduced_test)
knn_price_mean_test = []; knn_price_median_test = []
for i in range(len(idx_t)):
    neigh_ix = idx_t[i,:]
    neigh_prices = train_prices[neigh_ix]
    knn_price_mean_test.append(neigh_prices.mean() if len(neigh_prices)>0 else np.nan)
    knn_price_median_test.append(np.median(neigh_prices) if len(neigh_prices)>0 else np.nan)
cat_test['knn_price_mean'] = knn_price_mean_test
cat_test['knn_price_median'] = knn_price_median_test

cat_train[['knn_price_mean','knn_price_median']] = cat_train[['knn_price_mean','knn_price_median']].fillna(global_mean)
cat_test[['knn_price_mean','knn_price_median']] = cat_test[['knn_price_mean','knn_price_median']].fillna(global_mean)

# -----------------------
# text clusters (KMeans) for cluster-wise blending
# -----------------------
print("Building text clusters (topics)...")
kmeans = KMeans(n_clusters=N_TEXT_CLUSTERS, random_state=SEED, n_init=10)
text_clusters_train = kmeans.fit_predict(X_text_reduced)
text_clusters_test = kmeans.predict(X_text_reduced_test)
cat_train['text_cluster'] = text_clusters_train
cat_test['text_cluster'] = text_clusters_test

# -----------------------
# TF-IDF + SVD
# -----------------------
print("Computing TF-IDF + SVD on catalog text...")
tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
tfidf_train = tfidf.fit_transform(train_df['catalog_content'].fillna(''))
tfidf_test = tfidf.transform(test_df['catalog_content'].fillna(''))
svd = TruncatedSVD(n_components=TFIDF_DIM, random_state=SEED)
tfidf_train_svd = svd.fit_transform(tfidf_train)
tfidf_test_svd = svd.transform(tfidf_test)

# -----------------------
# image embeddings PCA
# -----------------------
print("Loading image embeddings and reducing via PCA...")
X_img_emb = np.load(IMG_EMB_PATH)
X_img_emb_test = np.load(TEST_IMG_EMB_PATH)
X_img_emb = X_img_emb[:len(train_df)]
X_img_emb_test = X_img_emb_test[:len(test_df)]
pca_img = PCA(n_components=min(PCA_IMG_DIMS, X_img_emb.shape[1]), random_state=SEED)
X_img_reduced = pca_img.fit_transform(X_img_emb)
X_img_reduced_test = pca_img.transform(X_img_emb_test)

# -----------------------
# assemble catalog features and dummies
# -----------------------
print("Assembling catalog feature tables...")
def prepare_cat_df(cat_df):
    df = cat_df.copy()
    if 'unit_std' in df.columns:
        df['unit_std'] = df['unit_std'].astype(str)
        unit_dummies = pd.get_dummies(df['unit_std'], prefix='unit')
        df = pd.concat([df, unit_dummies], axis=1)
    if 'brand_reduced' in df.columns:
        df['brand_reduced'] = df['brand_reduced'].astype(str)
        brand_dummies = pd.get_dummies(df['brand_reduced'], prefix='brand').iloc[:, :50]
        df = pd.concat([df, brand_dummies], axis=1)
    return df

cat_train_fe = prepare_cat_df(cat_train)
cat_test_fe = prepare_cat_df(cat_test)
cat_train_fe = cat_train_fe.fillna(0)
cat_test_fe = cat_test_fe.fillna(0)

# select numeric catalog features
cat_numeric_cols = cat_train_fe.select_dtypes(include=[np.number]).columns.tolist()
print("Catalog numeric features:", len(cat_numeric_cols))

# -----------------------
# create final feature matrix (embeddings, tfidf, catalog nums)
# -----------------------
print("Building feature matrices...")
def build_feature_matrix(X_text, X_img, tfidf_svd, cat_df):
    features = {}
    txt_n = min(64, X_text.shape[1]); img_n = min(64, X_img.shape[1])
    for i in range(txt_n): features[f'text_emb_{i}'] = X_text[:, i]
    for i in range(img_n): features[f'img_emb_{i}'] = X_img[:, i]
    features['text_mean'] = X_text.mean(axis=1)
    features['text_std'] = X_text.std(axis=1)
    features['img_mean'] = X_img.mean(axis=1)
    features['img_std'] = X_img.std(axis=1)
    for i in range(min(32, tfidf_svd.shape[1])): features[f'tfidf_{i}'] = tfidf_svd[:, i]
    features['tfidf_mean'] = tfidf_svd.mean(axis=1)
    for c in cat_numeric_cols: features[f'cat_{c}'] = cat_df[c].values
    return pd.DataFrame(features)

X_train = build_feature_matrix(X_text_reduced, X_img_reduced, tfidf_train_svd, cat_train_fe)
X_test = build_feature_matrix(X_text_reduced_test, X_img_reduced_test, tfidf_test_svd, cat_test_fe)
print("Feature shapes:", X_train.shape, X_test.shape)

# -----------------------
# basic preprocessing (outlier filter + scale)
# -----------------------
print("Preprocessing and outlier removal...")
price_mean, price_std = y_train.mean(), y_train.std()
mask = (y_train >= price_mean - 3.5*price_std) & (y_train <= price_mean + 3.5*price_std)
X_train_clean = X_train[mask].reset_index(drop=True)
y_train_clean = y_train[mask]
y_train_log_clean = np.log1p(y_train_clean)
print("Removed outliers:", len(y_train) - len(y_train_clean))

missing_cols = set(X_train_clean.columns) - set(X_test.columns)
for c in missing_cols:
    X_test[c] = 0
X_test = X_test[X_train_clean.columns]

X_train_clean = X_train_clean.select_dtypes(include=[np.number]).apply(pd.to_numeric, errors='coerce').fillna(0)
X_test = X_test.select_dtypes(include=[np.number]).apply(pd.to_numeric, errors='coerce').fillna(0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_clean)
X_test_scaled = scaler.transform(X_test)

# -----------------------
# Base models OOF (XGB, LGB, Cat) - produce OOF preds and test preds
# -----------------------
print("Training base models (OOF) - XGB, LGB, Cat ...")
kf = KFold(n_splits=KF_SPLITS, shuffle=True, random_state=SEED)
oof = {'xgb':np.zeros(len(X_train_scaled)), 'lgb':np.zeros(len(X_train_scaled)), 'cat':np.zeros(len(X_train_scaled))}
test_preds = {'xgb':np.zeros(len(X_test_scaled)), 'lgb':np.zeros(len(X_test_scaled)), 'cat':np.zeros(len(X_test_scaled))}

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train_scaled), 1):
    print(" Fold", fold)
    Xtr, Xval = X_train_scaled[tr_idx], X_train_scaled[val_idx]
    ytr, yval = y_train_log_clean[tr_idx], y_train_log_clean[val_idx]

    xgb_params = dict(n_estimators=BASE_N_ESTIMATORS, max_depth=8, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, random_state=SEED)
    if USE_GPU: xgb_params['tree_method'] = 'gpu_hist'
    xgb = XGBRegressor(**xgb_params, verbosity=0)
    xgb.fit(Xtr, ytr)
    oof['xgb'][val_idx] = xgb.predict(Xval)
    test_preds['xgb'] += xgb.predict(X_test_scaled) / KF_SPLITS

    lgb_params = dict(n_estimators=BASE_N_ESTIMATORS, max_depth=9, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, random_state=SEED)
    if USE_GPU: lgb_params['device'] = 'gpu'
    lgb = LGBMRegressor(**lgb_params, verbose=-1)
    lgb.fit(Xtr, ytr)
    oof['lgb'][val_idx] = lgb.predict(Xval)
    test_preds['lgb'] += lgb.predict(X_test_scaled) / KF_SPLITS

    cat_params = dict(iterations=BASE_N_ESTIMATORS, depth=6, learning_rate=0.07, random_state=SEED, verbose=0)
    if USE_GPU: cat_params['task_type'] = 'GPU'
    cat = CatBoostRegressor(**cat_params)
    cat.fit(Xtr, ytr)
    oof['cat'][val_idx] = cat.predict(Xval)
    test_preds['cat'] += cat.predict(X_test_scaled) / KF_SPLITS

    gc.collect()

print("OOF base models ready.")

# -----------------------
# Meta baseline: RidgeCV on OOF predictions (global)
# -----------------------
print("Training global RidgeCV on meta OOFs...")
meta_train = np.column_stack([oof['xgb'], oof['lgb'], oof['cat']])
meta_test = np.column_stack([test_preds['xgb'], test_preds['lgb'], test_preds['cat']])

meta_scaler = StandardScaler()
meta_train_s = meta_scaler.fit_transform(meta_train)
meta_test_s = meta_scaler.transform(meta_test)

ridge_cv = RidgeCV(alphas=np.logspace(-3,2,30), cv=5)
ridge_cv.fit(meta_train_s, y_train_log_clean)
meta_oof_global = ridge_cv.predict(meta_train_s)
meta_test_global = ridge_cv.predict(meta_test_s)
print("Global Ridge alpha:", ridge_cv.alpha_)

# -----------------------
# Cluster-wise Ridge blending (train per text_cluster)
# -----------------------
print("Performing cluster-wise Ridge blending...")
# need cluster labels matching filtered training mask
cluster_labels = cat_train['text_cluster'].values
cluster_labels = cluster_labels[mask]  # only rows in X_train_clean
cluster_test_labels = cat_test['text_cluster'].values

# prepare storage
meta_oof_cluster = np.zeros_like(meta_oof_global)
meta_test_cluster = np.zeros(len(meta_test_global))
cluster_models = {}

for c in np.unique(cluster_labels):
    idx_c = np.where(cluster_labels == c)[0]
    if len(idx_c) < 50:
        # fallback to global ridge for small clusters
        meta_oof_cluster[idx_c] = meta_oof_global[idx_c]
        continue
    # train ridge on this cluster (meta features)
    ridge_local = RidgeCV(alphas=np.logspace(-3,2,20), cv=3)
    ridge_local.fit(meta_train_s[idx_c], y_train_log_clean[idx_c])
    meta_oof_cluster[idx_c] = ridge_local.predict(meta_train_s[idx_c])
    cluster_models[c] = ridge_local

# For test: apply cluster models where available else global
for i, cl in enumerate(cluster_test_labels):
    if cl in cluster_models:
        meta_test_cluster[i] = cluster_models[cl].predict(meta_test_s[i].reshape(1,-1))[0]
    else:
        meta_test_cluster[i] = meta_test_global[i]

# Combined meta predictions (weighted average: prefer cluster local)
meta_oof_combined = 0.7 * meta_oof_cluster + 0.3 * meta_oof_global
meta_test_combined = 0.7 * meta_test_cluster + 0.3 * meta_test_global

# -----------------------
# Residual correction with LightGBM (KFold OOF for residuals)
# -----------------------
print("Training residual correction model (LightGBM) with K-Fold OOF predictions...")

# residual targets (log space)
residuals_oof = np.zeros(len(meta_oof_combined))
residuals_test_folds = np.zeros((len(X_test_scaled), KF_SPLITS))

kf2 = KFold(n_splits=KF_SPLITS, shuffle=True, random_state=SEED+1)
for fold, (tr_idx, val_idx) in enumerate(kf2.split(X_train_scaled), 0):
    print(" Residual fold", fold+1)
    # train on Xtr to predict residual (y_log - meta_pred)
    Xtr, Xval = X_train_scaled[tr_idx], X_train_scaled[val_idx]
    resid_tr = y_train_log_clean[tr_idx] - meta_oof_combined[tr_idx]
    resid_val = y_train_log_clean[val_idx] - meta_oof_combined[val_idx]

    lgb_res = LGBMRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    if USE_GPU:
        try:
            lgb_res.set_params(device='gpu')
        except:
            pass
    lgb_res.fit(Xtr, resid_tr)
    residuals_oof[val_idx] = lgb_res.predict(Xval)
    residuals_test_folds[:, fold] = lgb_res.predict(X_test_scaled)
    gc.collect()

# average test residual predictions
residuals_test_pred = residuals_test_folds.mean(axis=1)

# final log-space predictions after residual correction
final_oof_log = meta_oof_combined + residuals_oof
final_test_log = meta_test_combined + residuals_test_pred

# convert to raw
final_oof_raw = np.expm1(final_oof_log)
final_test_raw = np.expm1(final_test_log)

# -----------------------
# Isotonic calibration on raw predictions
# -----------------------
print("Isotonic calibration...")
iso = IsotonicRegression(out_of_bounds='clip')
# fit on train: map final_oof_raw -> y_train_clean (raw)
iso.fit(final_oof_raw, y_train_clean)
final_test_calibrated = iso.predict(final_test_raw)
final_oof_calibrated = iso.predict(final_oof_raw)

# -----------------------
# Evaluate
# -----------------------
smape_before = smape(y_train_clean, np.expm1(meta_oof_global))
smape_cluster = smape(y_train_clean, np.expm1(meta_oof_combined))
smape_after = smape(y_train_clean, final_oof_raw)
smape_calibrated = smape(y_train_clean, final_oof_calibrated)

print(f"SMAPE (global Ridge meta): {smape_before:.4f}%")
print(f"SMAPE (cluster-wise meta): {smape_cluster:.4f}%")
print(f"SMAPE (after residual LGBM): {smape_after:.4f}%")
print(f"SMAPE (after isotonic calib): {smape_calibrated:.4f}%")

# -----------------------
# Save predictions
# -----------------------
print("Saving final predictions to:", OUTPUT_PATH)
out_df = pd.DataFrame({'sample_id': test_df['sample_id'].values, 'price': np.maximum(final_test_calibrated, 0.1)})
out_df = out_df.sort_values('sample_id').reset_index(drop=True)
out_df.to_csv(OUTPUT_PATH, index=False)
print("Saved. Predicted price range: [{:.2f}, {:.2f}] mean {:.2f}".format(out_df['price'].min(), out_df['price'].max(), out_df['price'].mean()))
