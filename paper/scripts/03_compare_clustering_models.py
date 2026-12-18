# -*- coding: utf-8 -*-
"""
03_compare_clustering_models.py

목적
----
Table 5는 신경 쓰지 않고, "366개 병원 좌표(+ Q95 수요)"를 기준으로
여러 클러스터링 기법을 실험해서 k=3이 자연스럽게 나오는 결과인지
비교한다.

입력
----
- outputs/hospital_level_366.csv  (1단계 스크립트가 만든 파일)
  없으면 먼저 01_confirm_hospital_dataset.py 를 실행할 것

사용법
------
    python 03_compare_clustering_models.py

출력
----
- outputs/clustering_model_comparison.csv  : 알고리즘별 비교 요약표
- outputs/dendrogram.png                   : 계층적 군집 덴드로그램
- 콘솔에 알고리즘별 상세 결과 출력

필요 패키지 (없으면 해당 알고리즘만 자동으로 건너뜀)
------------------------------------------------
    pip install scikit-learn scipy matplotlib
    pip install hdbscan            # HDBSCAN 쓰려면
    pip install scikit-fuzzy        # Fuzzy C-means 쓰려면
    pip install scikit-learn-extra  # K-medoids 쓰려면 (환경에 따라 설치 실패할 수 있음)
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import (
    KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering,
    MeanShift, AffinityPropagation, estimate_bandwidth
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

OUT_DIR = "outputs"
INPUT_PATH = os.path.join(OUT_DIR, "hospital_level_366.csv")
RANDOM_STATE = 42
K = 3  # 논문에서 채택한 k

# ------------------------------------------------------------------
# 0. 입력 확인
# ------------------------------------------------------------------
if not os.path.exists(INPUT_PATH):
    sys.exit(
        f"❌ {INPUT_PATH} 가 없습니다. 먼저 01_confirm_hospital_dataset.py 를 실행하세요."
    )

hosp = pd.read_csv(INPUT_PATH)
lon_col, lat_col, name_col, q95_col = "병원경도", "병원위도", "기관명", "Q95_출고건수"
n = len(hosp)
print(f"[로드] {INPUT_PATH} ({n}개 병원)\n")

coords = hosp[[lon_col, lat_col]].values
q95_weight = hosp[q95_col].values

results = []  # 요약표에 쌓을 행들


def log_result(name, labels, note=""):
    """클러스터 라벨을 받아서 실루엣/클러스터 수를 계산하고 결과 리스트에 저장."""
    labels = np.asarray(labels)
    unique = set(labels.tolist())
    n_noise = int((labels == -1).sum()) if -1 in unique else 0
    n_clusters = len(unique) - (1 if -1 in unique else 0)

    if n_clusters >= 2:
        mask = labels != -1  # noise 포인트는 실루엣 계산에서 제외
        try:
            sil = silhouette_score(coords[mask], labels[mask])
        except Exception:
            sil = np.nan
    else:
        sil = np.nan

    sizes = pd.Series(labels[labels != -1]).value_counts().sort_index().tolist()
    print(f"--- {name} ---")
    print(f"  클러스터 수: {n_clusters}  (noise/미분류: {n_noise}개)")
    print(f"  클러스터별 병원 수: {sizes}")
    print(f"  Silhouette: {sil:.4f}" if not np.isnan(sil) else "  Silhouette: 계산불가")
    print()

    results.append({
        "Model": name,
        "n_clusters": n_clusters,
        "cluster_sizes": sizes,
        "silhouette": round(sil, 4) if not np.isnan(sil) else None,
        "n_noise": n_noise,
        "note": note,
    })


# ------------------------------------------------------------------
# 1. K-means (기준선, k=3)
# ------------------------------------------------------------------
km = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit(coords)
log_result("KMeans (k=3, baseline)", km.labels_)

# ------------------------------------------------------------------
# 2. Weighted K-means — Q95 수요로 가중치를 줘서, 수요가 큰 병원 쪽으로
#    중심이 더 끌리게 함 (sklearn KMeans는 sample_weight 지원)
# ------------------------------------------------------------------
km_w = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit(
    coords, sample_weight=q95_weight
)
log_result("Weighted KMeans (k=3, Q95 가중)", km_w.labels_,
            note="병원 좌표는 그대로, Q95가 큰 병원의 위치에 더 큰 영향력을 줌")

# ------------------------------------------------------------------
# 3. K-medoids (옵션 — 설치 안 됐거나 numpy 버전 충돌 시 자동 스킵)
# ------------------------------------------------------------------
try:
    from sklearn_extra.cluster import KMedoids
    kmed = KMedoids(n_clusters=K, random_state=RANDOM_STATE, method="pam").fit(coords)
    log_result("K-medoids (PAM, k=3)", kmed.labels_)
except Exception as e:
    print(f"--- K-medoids: 건너뜀 (설치 필요: pip install scikit-learn-extra) [{e}]\n")

# ------------------------------------------------------------------
# 4. Agglomerative (Ward linkage, k=3) + 덴드로그램
# ------------------------------------------------------------------
agg = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(coords)
log_result("Agglomerative (ward, k=3)", agg.labels_)

Z = linkage(coords, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, no_labels=True, color_threshold=Z[-(K - 1), 2])
plt.axhline(y=Z[-(K - 1), 2], color="red", linestyle="--", label=f"k={K} cut line")
plt.title("Hierarchical Clustering Dendrogram (366 hospitals)")
plt.xlabel("Hospitals")
plt.ylabel("Ward distance")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "dendrogram.png"), dpi=150)
plt.close()
print(f"[저장] {OUT_DIR}/dendrogram.png\n")

# ------------------------------------------------------------------
# 5. Gaussian Mixture Model (k=3)
# ------------------------------------------------------------------
gmm = GaussianMixture(n_components=K, random_state=RANDOM_STATE).fit(coords)
gmm_labels = gmm.predict(coords)
log_result("GMM (k=3)", gmm_labels)

# ------------------------------------------------------------------
# 6. DBSCAN — eps를 스캔해서 가장 실루엣 좋은 결과 하나만 리포트
# ------------------------------------------------------------------
scaler = StandardScaler()
coords_scaled = scaler.fit_transform(coords)
best_db, best_sil = None, -1
for eps in np.arange(0.05, 1.05, 0.05):
    db = DBSCAN(eps=eps, min_samples=5).fit(coords_scaled)
    labels = db.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    if n_clusters >= 2:
        mask = labels != -1
        try:
            sil = silhouette_score(coords_scaled[mask], labels[mask])
        except Exception:
            continue
        if sil > best_sil:
            best_sil, best_db, best_eps = sil, labels, eps
if best_db is not None:
    log_result(f"DBSCAN (최적 eps={best_eps:.2f})", best_db)
else:
    print("--- DBSCAN: 2개 이상 클러스터를 찾지 못함\n")

# ------------------------------------------------------------------
# 7. HDBSCAN (옵션)
# ------------------------------------------------------------------
try:
    import hdbscan as hdbscan_lib
    hdb = hdbscan_lib.HDBSCAN(min_cluster_size=10).fit(coords_scaled)
    log_result("HDBSCAN", hdb.labels_)
except Exception as e:
    print(f"--- HDBSCAN: 건너뜀 (설치 필요: pip install hdbscan) [{e}]\n")

# ------------------------------------------------------------------
# 8. Spectral Clustering (k=3)
# ------------------------------------------------------------------
try:
    spec = SpectralClustering(
        n_clusters=K, random_state=RANDOM_STATE, affinity="nearest_neighbors",
        n_neighbors=10, assign_labels="kmeans"
    ).fit(coords)
    log_result("Spectral Clustering (k=3)", spec.labels_)
except Exception as e:
    print(f"--- Spectral Clustering 실패: {e}\n")

# ------------------------------------------------------------------
# 9. Mean Shift — k를 지정하지 않고 자동으로 몇 개가 나오는지 확인
# ------------------------------------------------------------------
bandwidth = estimate_bandwidth(coords, quantile=0.2)
ms = MeanShift(bandwidth=bandwidth).fit(coords)
log_result(f"Mean Shift (bandwidth={bandwidth:.4f}, k 자동)", ms.labels_,
            note="k를 지정하지 않고 알고리즘이 스스로 찾은 자연스러운 군집 수")

# ------------------------------------------------------------------
# 10. Affinity Propagation — k를 지정하지 않고 자동으로 몇 개가 나오는지 확인
# ------------------------------------------------------------------
ap = AffinityPropagation(random_state=RANDOM_STATE).fit(coords)
log_result("Affinity Propagation (k 자동)", ap.labels_,
            note="k를 지정하지 않고 알고리즘이 스스로 찾은 자연스러운 군집 수")

# ------------------------------------------------------------------
# 11. Fuzzy C-means (옵션, k=3) — 병원별 소속 확률(membership)도 같이 저장
# ------------------------------------------------------------------
try:
    import skfuzzy as fuzz
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        coords.T, c=K, m=2.0, error=0.005, maxiter=1000, seed=RANDOM_STATE
    )
    fcm_labels = np.argmax(u, axis=0)
    log_result("Fuzzy C-means (k=3)", fcm_labels,
                note=f"Fuzzy Partition Coefficient(FPC)={fpc:.4f} (1에 가까울수록 경계가 뚜렷함)")

    # 클러스터 경계에 걸친(애매한) 병원 찾기 — 최댓값 소속확률이 낮은 병원
    max_membership = u.max(axis=0)
    ambiguous = hosp.loc[max_membership < 0.6, name_col].tolist()
    print(f"  [참고] 소속이 애매한(최대 확률<60%) 병원 {len(ambiguous)}개: {ambiguous[:10]}"
          f"{' ...' if len(ambiguous) > 10 else ''}\n")
except Exception as e:
    print(f"--- Fuzzy C-means: 건너뜀 (설치 필요: pip install scikit-fuzzy) [{e}]\n")

# ------------------------------------------------------------------
# 12. 결과 요약 저장
# ------------------------------------------------------------------
summary_df = pd.DataFrame(results)
out_path = os.path.join(OUT_DIR, "clustering_model_comparison.csv")
summary_df.to_csv(out_path, index=False, encoding="utf-8-sig")

print("=" * 70)
print("✅ 전체 비교 요약")
print("=" * 70)
print(summary_df[["Model", "n_clusters", "silhouette", "n_noise"]].to_string(index=False))
print(f"\n[저장 완료] {out_path}")
print(f"\n※ Max-p-regions / SKATER(pysal)는 별도 라이브러리(pysal, libpysal, spopt) 설치와")
print(f"  '지리적 인접성(contiguity)' 그래프 구성이 추가로 필요해서 이 스크립트엔 포함하지")
print(f"  않았습니다. 관심 있으시면 별도로 구현해드릴게요.")
