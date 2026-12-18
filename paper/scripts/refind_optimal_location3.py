# -*- coding: utf-8 -*-
"""
final_table5_table6_analysis.py

서울시 드론 기반 응급 혈액 배송 네트워크 최적화 — Table 5, Table 6 최종 분석

수정 사항 요약
--------------
1. K-means 클러스터링 및 목적함수 계산은 병원 단위(N=366)로 dedup된
   데이터를 사용한다 (기존 코드는 dedup 없이 일별 레코드를 사용하여
   출고빈도가 높은 병원의 영향력이 과대 산정되는 문제가 있었음).
2. 클러스터 번호(0/1/2)는 원본 논문 Table 6 좌표에 최근접 매칭하여
   고정한다 (K-means 라벨은 실행마다 임의로 바뀔 수 있음).
3. 최적 스테이션 후보지는 CANDIDATED_RESULTS_OPTIMIZED.csv의
   Optimal==1(한강·서울 행정경계 마스킹이 이미 반영된 2,503개 후보지)만
   사용한다 (기존 코드는 이 필터를 누락하여 한강 인근 지점이 선택될
   가능성이 있었음).

입력 파일
--------
- data/FINAL_BLOOD_RELEASE_2023_WITH_Q95_UPDATED*.csv
- CANDIDATED_RESULTS_OPTIMIZED.csv
- 서울_행정동_경계_2017.geojson (시각화용)
- han_river.geojson (시각화용)

출력
----
- outputs/table5_final.csv
- outputs/table6_final.csv
- outputs/table6_map.png
"""

import glob
import os

import geopandas as gpd
import haversine as hs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_CLUSTERS = 3
MAX_RANGE_KM = 50

PAPER_TABLE6_REF = {  # 클러스터 라벨 고정 기준(원본 논문 Table 6)
    0: (126.931365, 37.550967),
    1: (127.025865, 37.586967),
    2: (127.088865, 37.514967),
}


def find_file(name, search_dirs=(".", DATA_DIR)):
    for d in search_dirs:
        matches = glob.glob(os.path.join(d, name))
        if matches:
            return matches[0]
    return None


def read_csv_robust(path):
    for enc in ["utf-8", "utf-8-sig", "cp949"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise RuntimeError(f"'{path}' 파일을 읽지 못했습니다.")


def haversine_km(lat1, lon1, lat2, lon2):
    return hs.haversine((lat1, lon1), (lat2, lon2), unit="km")


# ==================================================================
# 1. 병원 데이터 로드 및 병원 단위(366개) 집계
# ==================================================================
q95_path = find_file("*Q95_UPDATED*.csv") or find_file("*WITH_Q95*.csv")
df = read_csv_robust(q95_path)
df.columns = [c.strip() for c in df.columns]
lon_col, lat_col, name_col = "병원경도", "병원위도", "기관명"
q95_col = [c for c in df.columns if "Q95" in c][0]

hosp = (
    df.groupby(name_col)
    .agg(**{lon_col: (lon_col, "first"), lat_col: (lat_col, "first"), q95_col: (q95_col, "first")})
    .reset_index()
)

# ==================================================================
# 2. K-means(k=3) 클러스터링 + 클러스터 라벨 고정
# ==================================================================
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10).fit(
    hosp[[lon_col, lat_col]].values
)
centroids = kmeans.cluster_centers_
label_map, used = {}, set()
for paper_id, (plon, plat) in PAPER_TABLE6_REF.items():
    dists = [np.hypot(centroids[i][0] - plon, centroids[i][1] - plat) if i not in used else np.inf
             for i in range(N_CLUSTERS)]
    best = int(np.argmin(dists))
    label_map[best] = paper_id
    used.add(best)
hosp["Cluster"] = pd.Series(kmeans.labels_).map(label_map).values

# ==================================================================
# 3. Table 5 — 클러스터별 요약 통계
# ==================================================================
table5 = (
    hosp.groupby("Cluster")
    .agg(
        Hospital_Count=(name_col, "count"),
        Center_Lon=(lon_col, "mean"),
        Center_Lat=(lat_col, "mean"),
        Q95_Mean=(q95_col, "mean"),
        Q95_Std=(q95_col, "std"),
    )
    .round(3)
    .reset_index()
)
table5.to_csv(os.path.join(OUT_DIR, "table5_final.csv"), index=False, encoding="utf-8-sig")
print("=== Table 5 ===")
print(table5.to_string(index=False))

# ==================================================================
# 4. 후보지 로드 (Optimal==1: 한강·서울경계 마스킹 완료 후보지만 사용)
# ==================================================================
cand_path = find_file("CANDIDATED_RESULTS_OPTIMIZED.csv")
cand = read_csv_robust(cand_path)
cand = cand[cand["Optimal"] == 1].copy()

cc = cand[["경도", "위도"]].copy()
cc.columns = [lon_col, lat_col]
raw_cluster = kmeans.predict(cc)
cand["Cluster"] = pd.Series(raw_cluster).map(label_map).values

# ==================================================================
# 5. Table 6 — 클러스터별 최적 스테이션
#    목적함수: J(c) = 2 * Σ Q95(h) * haversine(c, h),  제약: max distance <= 50km
# ==================================================================
results = []
for cl in range(N_CLUSTERS):
    candidates_cl = cand[cand["Cluster"] == cl]
    hospitals_cl = hosp[hosp["Cluster"] == cl]

    best_obj, best_candidate = np.inf, None
    for _, c in candidates_cl.iterrows():
        distances = hospitals_cl.apply(
            lambda row: haversine_km(c["위도"], c["경도"], row[lat_col], row[lon_col]), axis=1
        )
        if distances.max() > MAX_RANGE_KM:
            continue
        obj_val = 2 * np.sum(distances * hospitals_cl[q95_col])
        if obj_val < best_obj:
            best_obj, best_candidate = obj_val, c

    results.append({
        "Cluster": cl,
        "Hospital_Count": len(hospitals_cl),
        "Latitude": best_candidate["위도"],
        "Longitude": best_candidate["경도"],
        "Objective": best_obj,
    })

table6 = pd.DataFrame(results)
table6.to_csv(os.path.join(OUT_DIR, "table6_final.csv"), index=False, encoding="utf-8-sig")
print("\n=== Table 6 ===")
print(table6.to_string(index=False))

# ==================================================================
# 6. 시각화 — 서울 행정경계 + 한강 + 후보지 격자 + 최적 스테이션
# ==================================================================
geo_path = find_file("서울_행정동_경계_2017.geojson")
han_path = find_file("han_river.geojson")

fig, ax = plt.subplots(figsize=(10, 10))

if geo_path:
    gpd.read_file(geo_path).set_crs(epsg=4326, allow_override=True) \
        .plot(ax=ax, color="lightgray", edgecolor="black", linewidth=0.5, zorder=1)
if han_path:
    gpd.read_file(han_path).set_crs(epsg=4326, allow_override=True) \
        .plot(ax=ax, color="#a8d4f0", edgecolor="steelblue", linewidth=1.0, zorder=2)

ax.scatter(cand["경도"], cand["위도"], color="gray", s=5, alpha=0.35, zorder=3)

colors = {0: "#1f4fd8", 1: "#1f9e4d", 2: "#d81f1f"}
for _, row in table6.iterrows():
    cl = int(row["Cluster"])
    ax.scatter(row["Longitude"], row["Latitude"], marker="o", s=420,
               c=colors[cl], edgecolors="black", linewidths=1.2, zorder=5,
               label=f"Optimal Station {cl}")
    ax.text(row["Longitude"], row["Latitude"], str(cl), fontsize=11,
            color="white", fontweight="bold", ha="center", va="center", zorder=6)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Optimal Drone Station Locations by Cluster")
ax.set_xlim(126.75, 127.2)
ax.set_ylim(37.42, 37.72)
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()py
plt.savefig(os.path.join(OUT_DIR, "table6_map.png"), dpi=150)
print(f"\n저장 완료: {OUT_DIR}/table5_final.csv, table6_final.csv, table6_map.png")
plt.show()