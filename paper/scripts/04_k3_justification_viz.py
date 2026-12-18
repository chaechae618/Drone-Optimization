
import os
import sys
import warnings
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import (
    KMeans, AgglomerativeClustering, SpectralClustering,
    DBSCAN, MeanShift, AffinityPropagation, estimate_bandwidth
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
 
warnings.filterwarnings("ignore")
 
OUT_DIR = "outputs"
INPUT_PATH = os.path.join(OUT_DIR, "hospital_level_366.csv")
RANDOM_STATE = 42
K = 3
K_RANGE = list(range(2, 11))
 
if not os.path.exists(INPUT_PATH):
    sys.exit(f"❌ {INPUT_PATH} 가 없습니다. 먼저 01_confirm_hospital_dataset.py 를 실행하세요.")
 
hosp = pd.read_csv(INPUT_PATH)
lon_col, lat_col, q95_col = "병원경도", "병원위도", "Q95_출고건수"
coords = hosp[[lon_col, lat_col]].values
q95_weight = hosp[q95_col].values
print(f"[로드] {INPUT_PATH} ({len(hosp)}개 병원)\n")
 
 
# ==================================================================
# 1. Elbow curve + Silhouette curve (k=2~10)
# ==================================================================
print("=" * 70)
print("1. Elbow / Silhouette curve (k=2~10)")
print("=" * 70)
 
inertias, sils = [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(coords)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(coords, km.labels_))
 
score_df = pd.DataFrame({"k": K_RANGE, "inertia": inertias, "silhouette": sils})
score_df.to_csv(os.path.join(OUT_DIR, "k_search_scores.csv"), index=False)
print(score_df.to_string(index=False))
 
k2_sil = sils[K_RANGE.index(2)]
k3_sil = sils[K_RANGE.index(3)]
 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(K_RANGE, inertias, marker="o")
axes[0].axvline(2, color="gray", linestyle=":", alpha=0.6)
axes[0].axvline(3, color="red", linestyle="--", alpha=0.7, label="k=3 (adopted)")
axes[0].set_title("Elbow Curve (Inertia)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].legend()
 
axes[1].plot(K_RANGE, sils, marker="o", color="darkorange")
axes[1].axvline(2, color="gray", linestyle=":", alpha=0.6, label="k=2 (max)")
axes[1].axvline(3, color="red", linestyle="--", alpha=0.7, label="k=3 (adopted)")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_elbow_silhouette.png"), dpi=150)
plt.show()
print(f"\n[저장] {OUT_DIR}/fig_elbow_silhouette.png\n")
 
 
# ==================================================================
# 2. k=3 고정, 여러 알고리즘 간 Silhouette 비교 (민감도 분석)
# ==================================================================
print("=" * 70)
print("2. k=3 고정, 알고리즘별 Silhouette 비교")
print("=" * 70)
 
algo_results = []
 
km3 = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit(coords)
algo_results.append(("KMeans (k=3)", silhouette_score(coords, km3.labels_)))
 
km_w = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit(coords, sample_weight=q95_weight)
algo_results.append(("Weighted KMeans (k=3, Q95)", silhouette_score(coords, km_w.labels_)))
 
agg = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(coords)
algo_results.append(("Agglomerative-Ward (k=3)", silhouette_score(coords, agg.labels_)))
 
gmm = GaussianMixture(n_components=K, random_state=RANDOM_STATE).fit(coords)
algo_results.append(("GMM (k=3)", silhouette_score(coords, gmm.predict(coords))))
 
try:
    spec = SpectralClustering(n_clusters=K, random_state=RANDOM_STATE,
                               affinity="nearest_neighbors", n_neighbors=10,
                               assign_labels="kmeans").fit(coords)
    algo_results.append(("Spectral (k=3)", silhouette_score(coords, spec.labels_)))
except Exception as e:
    print(f"[Spectral 실패: {e}]")
 
try:
    import skfuzzy as fuzz
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        coords.T, c=K, m=2.0, error=0.005, maxiter=1000, seed=RANDOM_STATE
    )
    fcm_labels = np.argmax(u, axis=0)
    algo_results.append(("Fuzzy C-means (k=3)", silhouette_score(coords, fcm_labels)))
except ImportError:
    print("[Fuzzy C-means 건너뜀: pip install scikit-fuzzy 필요]")
 
comparison_df = pd.DataFrame(algo_results, columns=["Model", "Silhouette"])
comparison_df.to_csv(os.path.join(OUT_DIR, "k3_algorithm_comparison.csv"),
                      index=False, encoding="utf-8-sig")
print(comparison_df.to_string(index=False))
 
sil_min = comparison_df["Silhouette"].min()
sil_max = comparison_df["Silhouette"].max()
 
plt.figure(figsize=(9, 5))
plt.bar(comparison_df["Model"], comparison_df["Silhouette"], color="steelblue")
plt.axhline(k2_sil, color="gray", linestyle=":", label=f"k=2 max reference ({k2_sil:.3f})")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score by Algorithm (k=3 fixed)")
plt.xticks(rotation=30, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_k3_algorithm_comparison.png"), dpi=150)
plt.show()
print(f"\n[저장] {OUT_DIR}/fig_k3_algorithm_comparison.png\n")
 
 
# ==================================================================
# 2.5 전체 비교표 — k를 지정하지 않는 알고리즘까지 포함 (참고용)
#     "이 데이터가 몇 개를 자연스럽게 원하는지" 참고 자료
# ==================================================================
print("=" * 70)
print("2-1. 전체 비교 요약 (k=3 고정 알고리즘 + k 자동탐지 알고리즘)")
print("=" * 70)
 
full_results = []
 
 
def add_full_result(name, labels, sil_coords):
    labels = np.asarray(labels)
    unique = set(labels.tolist())
    n_noise = int((labels == -1).sum()) if -1 in unique else 0
    n_clusters = len(unique) - (1 if -1 in unique else 0)
    if n_clusters >= 2:
        mask = labels != -1
        try:
            sil = silhouette_score(sil_coords[mask], labels[mask])
        except Exception:
            sil = np.nan
    else:
        sil = np.nan
    full_results.append({
        "Model": name, "n_clusters": n_clusters,
        "silhouette": round(sil, 4) if not np.isnan(sil) else None,
        "n_noise": n_noise,
    })
 
 
# k=3 고정 알고리즘 결과 재사용
add_full_result("KMeans (k=3, baseline)", km3.labels_, coords)
add_full_result("Weighted KMeans (k=3, Q95 가중)", km_w.labels_, coords)
add_full_result("Agglomerative (ward, k=3)", agg.labels_, coords)
add_full_result("GMM (k=3)", gmm.predict(coords), coords)
try:
    add_full_result("Spectral Clustering (k=3)", spec.labels_, coords)
except NameError:
    pass
try:
    add_full_result("Fuzzy C-means (k=3)", fcm_labels, coords)
except NameError:
    pass
 
# k를 지정하지 않는(자동탐지) 알고리즘들
scaler = StandardScaler()
coords_scaled = scaler.fit_transform(coords)
 
best_db, best_sil, best_eps = None, -1, None
for eps in np.arange(0.05, 1.05, 0.05):
    db = DBSCAN(eps=eps, min_samples=5).fit(coords_scaled)
    lbl = db.labels_
    nc = len(set(lbl)) - (1 if -1 in lbl else 0)
    if nc >= 2:
        mask = lbl != -1
        try:
            s = silhouette_score(coords_scaled[mask], lbl[mask])
        except Exception:
            continue
        if s > best_sil:
            best_sil, best_db, best_eps = s, lbl, eps
if best_db is not None:
    add_full_result(f"DBSCAN (최적 eps={best_eps:.2f})", best_db, coords_scaled)
 
try:
    import hdbscan as hdbscan_lib
    hdb = hdbscan_lib.HDBSCAN(min_cluster_size=10).fit(coords_scaled)
    add_full_result("HDBSCAN (k 자동)", hdb.labels_, coords_scaled)
except ImportError:
    print("[HDBSCAN 건너뜀: pip install hdbscan 필요]")
 
bandwidth = estimate_bandwidth(coords, quantile=0.2)
ms = MeanShift(bandwidth=bandwidth).fit(coords)
add_full_result(f"Mean Shift (bandwidth={bandwidth:.4f}, k 자동)", ms.labels_, coords)
 
ap = AffinityPropagation(random_state=RANDOM_STATE).fit(coords)
add_full_result("Affinity Propagation (k 자동)", ap.labels_, coords)
 
full_df = pd.DataFrame(full_results)
full_df.to_csv(os.path.join(OUT_DIR, "clustering_model_comparison_full.csv"),
               index=False, encoding="utf-8-sig")
print(full_df.to_string(index=False))
print(f"\n[저장] {OUT_DIR}/clustering_model_comparison_full.csv\n")
 
 
# ==================================================================
# 3. 덴드로그램
# ==================================================================
print("=" * 70)
print("3. 계층적 군집 덴드로그램")
print("=" * 70)
 
Z = linkage(coords, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, no_labels=True, color_threshold=Z[-(K - 1), 2])
plt.axhline(y=Z[-(K - 1), 2], color="red", linestyle="--", label="k=3 cut line")
plt.title("Hierarchical Clustering Dendrogram (366 hospitals)")
plt.xlabel("Hospitals")
plt.ylabel("Ward distance")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_dendrogram.png"), dpi=150)
plt.show()
print(f"[저장] {OUT_DIR}/fig_dendrogram.png\n")