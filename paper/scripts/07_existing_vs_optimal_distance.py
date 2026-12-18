# -*- coding: utf-8 -*-
"""
07_existing_vs_optimal_distance.py
=====================================================================
[무엇을 하는 스크립트인가]

1차 제출본의 Table 16/17("67.3% 감소")을 만들었던 원본 코드에는 두 가지 버그가 있었음:

  버그 A) 병원 단위 dedup 없이 원본 30,745행(병원×출고일자)에 groupby().sum()을 그대로 적용
          -> 출고일수가 많은 병원의 거리가 그만큼 반복 합산되어 총 거리가 부풀려짐
          -> Table 5의 "12,491개 병원" 같은 비현실적 수치의 근본 원인과 동일

  버그 B) 혈액원-클러스터 매핑을 리스트 인덱스로 고정
          blood_centers = [중앙(idx0), 남부(idx1), 동부(idx2)]
          -> 클러스터 1(동북부)이 남부혈액원에, 클러스터 2(강남/송파)가 동부혈액원에 배정됨
          -> 실제 최근접 관계(1->동부, 2->남부)와 반대로 뒤바뀐 상태였음

이 스크립트는 두 버그를 모두 고쳐서 Table 14(기존 혈액원)·Table 15(최적 스테이션)를
다시 계산함:
  - 병원 단위 dedup (366개 병원, 1행당 1병원)
  - 혈액원-클러스터 매핑을 "최적 스테이션과의 최근접 거리" 기준으로 코드가 직접 검증 후 배정
  - 드론 기종별 적재량 반영 (Wingcopter 198: 7팩, DJI FlyCart30: 36팩) - 최종 개정 논문(§8) 기준

추가로, 리뷰어 8번 요청("67.3% 개선이 최적화 프레임워크 자체의 효과인지, 단순 재배치 효과인지
구분해달라")에 대응하기 위해 "단순 중심점(비가중 평균좌표)" 벤치마크도 함께 계산함.
이 세 번째 지점은 실제 시설 후보가 아니라 순수 비교용 참고점임.

필요한 선행 파일 (2개뿐, 자체완결형):
  - table6_final.csv (또는 table6_FINAL.csv)  : 최적 스테이션 좌표, refind_optimal_location3.py 산출물
  - Q95 CSV (*WITH_Q95* 또는 *Q95_UPDATED*)   : data 폴더, 2023년 병원별 Q95 원자료

병원-클러스터 매핑은 06_hybrid_fleet_sizing.py와 동일한 방식(K-means + Table 6 좌표 앵커)으로
스크립트가 자체적으로 재수행하므로 hospital_cluster_assignment.csv가 없어도 실행 가능함.

실행:
  PS paper> py 07_existing_vs_optimal_distance.py
=====================================================================
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import haversine as hs
from sklearn.cluster import KMeans

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# =====================================================================
# 0. 경로 설정
# =====================================================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # paper/
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LON_COL, LAT_COL, NAME_COL = "병원경도", "병원위도", "기관명"

RANDOM_STATE = 42
N_CLUSTERS = 3
N_INIT = 10
PAPER_TABLE6_REF = {
    0: (126.931365, 37.550967),
    1: (127.025865, 37.586967),
    2: (127.088865, 37.514967),
}


def find_file(name, search_dirs=(OUT_DIR, DATA_DIR, ROOT_DIR)):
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


def fix_cluster_labels(kmeans_model, ref_coords, n_clusters):
    centroids = kmeans_model.cluster_centers_
    label_map, used = {}, set()
    for paper_id, (plon, plat) in ref_coords.items():
        dists = [
            np.hypot(centroids[i][0] - plon, centroids[i][1] - plat) if i not in used else np.inf
            for i in range(n_clusters)
        ]
        best = int(np.argmin(dists))
        label_map[best] = paper_id
        used.add(best)
    return label_map


# =====================================================================
# 1. 최적 스테이션 좌표 (논문 Table 6 확정값 - 하드코딩)
# =====================================================================
# [중요] 이 값은 로컬 table6_FINAL.csv를 읽지 않고 논문에 최종 확정된 값을
# 코드에 직접 고정한 것입니다. 이렇게 하는 이유:
#   - 로컬 outputs\table6_FINAL.csv에 구버전 값(37.550967, 126.926865)이
#     남아있는 것이 확인되었고, 논문 Table 6(37.546467, 126.922365)과
#     달라서 최적 스테이션 관련 계산 결과가 미세하게(약 0.6km) 어긋났었음
#   - refind_optimal_location3.py를 재실행하면 후보지 풀 상태나 실행 시점에
#     따라 또 다른 값이 나올 위험이 있어, 파일을 매번 신뢰하기보다
#     "논문에 최종 확정된 값"을 코드에 직접 고정하는 것이 가장 안전함
#   - 만약 이후 최적화를 다시 수행해 Table 6이 갱신된다면, 아래 딕셔너리와
#     PAPER_TABLE6_REF(§2, 클러스터 라벨 앵커용) 두 곳을 함께 갱신해야 함
hub_coords = {
    0: (37.546467, 126.922365),  # Cluster 0 (강북/도심)
    1: (37.586967, 127.025865),  # Cluster 1 (동북부)
    2: (37.510467, 127.084365),  # Cluster 2 (강남/송파)
}
print("[확정값 사용] 최적 스테이션 좌표 (논문 Table 6 하드코딩):")
for cl, (lat, lon) in hub_coords.items():
    print(f"  Cluster {cl}: ({lat}, {lon})")
print()

# =====================================================================
# 1-2. Q95 원자료 로드 + 병원 단위 dedup + 클러스터링
# =====================================================================
q95_path = find_file("*Q95_UPDATED*.csv") or find_file("*WITH_Q95*.csv")
if q95_path is None:
    raise FileNotFoundError(f"Q95 CSV 파일을 {DATA_DIR}에서 찾지 못했습니다.")
df_q95_raw = read_csv_robust(q95_path)
df_q95_raw.columns = [c.strip() for c in df_q95_raw.columns]
q95_col = [c for c in df_q95_raw.columns if "Q95" in c][0]

# [버그 A 수정] 병원 단위 dedup
hosp_full = (
    df_q95_raw.groupby(NAME_COL)
    .agg(**{LON_COL: (LON_COL, "first"), LAT_COL: (LAT_COL, "first"), q95_col: (q95_col, "first")})
    .reset_index()
)
print(f"[로드 완료] 병원 단위 dedup 완료: {len(hosp_full)}개 병원, Q95 컬럼명: {q95_col}")

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT).fit(
    hosp_full[[LON_COL, LAT_COL]].values
)
label_map = fix_cluster_labels(kmeans, PAPER_TABLE6_REF, N_CLUSTERS)
hosp_full["Cluster"] = pd.Series(kmeans.labels_).map(label_map).values
cluster_counts = hosp_full["Cluster"].value_counts().sort_index().to_dict()
print(f"[클러스터링 완료] 클러스터별 병원 수: {cluster_counts}\n")


# =====================================================================
# 2. [버그 B 수정] 기존 혈액원 - 클러스터 매핑을 최근접 기준으로 코드가 직접 검증
# =====================================================================
existing_centers_raw = {
    "서울중앙혈액원": (37.5617672, 126.8075326),
    "서울남부혈액원": (37.4822675, 127.0489626),
    "서울동부혈액원": (37.6479147, 127.0622334),
}

print("=" * 70)
print("[검증] 클러스터별 최적 스테이션 -> 최근접 기존 혈액원 자동 매핑")
print("=" * 70)
existing_centers = {}
for cl, (hlat, hlon) in hub_coords.items():
    dists = {name: haversine_km(hlat, hlon, lat, lon) for name, (lat, lon) in existing_centers_raw.items()}
    nearest = min(dists, key=dists.get)
    elat, elon = existing_centers_raw[nearest]
    existing_centers[cl] = (elat, elon, nearest)
    print(f"  Cluster {cl} 최적 스테이션 -> {nearest} (거리 {dists[nearest]:.2f}km)  "
          f"[참고: 전체 거리 = {dists}]")
print()

# [참고용] 리뷰어 8번 대응 - 단순 중심점(비가중 평균좌표) 벤치마크
centroid_coords = {}
for cl, g in hosp_full.groupby("Cluster"):
    centroid_coords[cl] = (g[LAT_COL].mean(), g[LON_COL].mean())
print("[참고] 클러스터별 단순 중심점(비가중 평균좌표, 실제 시설 후보 아님):", centroid_coords, "\n")


# =====================================================================
# 3. 드론 스펙 (최종 개정 논문 §8 기준)
# =====================================================================
drones = {
    "Wingcopter 198": {"MAX_PACKS_PER_TRIP": 7},
    "DJI FlyCart30": {"MAX_PACKS_PER_TRIP": 36},
}


# =====================================================================
# 4. Table 14(기존) / Table 15(최적) 재계산
# =====================================================================
def compute_table(hub_dict, label):
    """hub_dict: {cluster: (lat, lon)} 또는 {cluster: (lat, lon, name)}"""
    rows = []
    for drone_name, dp in drones.items():
        P = dp["MAX_PACKS_PER_TRIP"]
        for cl in sorted(hosp_full["Cluster"].unique()):
            h = hosp_full[hosp_full["Cluster"] == cl]
            hub = hub_dict[cl]
            hlat, hlon = hub[0], hub[1]
            hub_name = hub[2] if len(hub) > 2 else label
            dist = h.apply(lambda row: haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL]), axis=1)
            trips = np.ceil(h[q95_col] / P)
            total_dist = (dist * 2 * trips).sum()
            rows.append({
                "구성": label, "클러스터": cl, "지점명": hub_name, "드론기종": drone_name,
                "왕복횟수": int(trips.sum()), "총이동거리(km)": round(total_dist, 1),
                "평균편도거리(km)": round(dist.mean(), 2), "최장편도거리(km)": round(dist.max(), 2),
            })
    return pd.DataFrame(rows)


table_existing = compute_table(existing_centers, "기존 혈액원 (Table 14)")
table_optimal = compute_table(hub_coords, "최적 스테이션 (Table 15)")
table_centroid = compute_table(centroid_coords, "단순 중심점 (참고용)")

combined = pd.concat([table_existing, table_optimal, table_centroid], ignore_index=True)
combined.to_csv(os.path.join(OUT_DIR, "table14_15_corrected.csv"), index=False, encoding="utf-8-sig")

print("=" * 70)
print("Table 14/15 재계산 결과 (버그 A+B 수정 반영)")
print("=" * 70)
print(combined.to_string(index=False))


# =====================================================================
# 5. 기종별 최종 요약 (감소율 계산)
# =====================================================================
print("\n\n" + "=" * 70)
print("[최종 요약] 드론 기종별 총 배송거리 및 감소율")
print("=" * 70)
summary_rows = []
for drone_name in drones.keys():
    e = table_existing[table_existing["드론기종"] == drone_name]["총이동거리(km)"].sum()
    o = table_optimal[table_optimal["드론기종"] == drone_name]["총이동거리(km)"].sum()
    c = table_centroid[table_centroid["드론기종"] == drone_name]["총이동거리(km)"].sum()
    reduction_opt = (1 - o / e) * 100
    reduction_centroid = (1 - c / e) * 100
    print(f"\n--- {drone_name} ---")
    print(f"  기존 혈액원      총거리: {e:12,.1f} km")
    print(f"  단순 중심점(참고) 총거리: {c:12,.1f} km   (기존 대비 {reduction_centroid:5.1f}% 감소 - 순수 재배치 효과)")
    print(f"  최적 스테이션    총거리: {o:12,.1f} km   (기존 대비 {reduction_opt:5.1f}% 감소 - 최적화 전체 효과)")
    print(f"  -> 최적화 프레임워크의 순수 기여분(단순 재배치 대비): {reduction_opt - reduction_centroid:+.1f}%p")
    summary_rows.append({
        "드론기종": drone_name, "기존_총거리(km)": round(e, 1), "단순중심점_총거리(km)": round(c, 1),
        "최적_총거리(km)": round(o, 1), "감소율_최적(%)": round(reduction_opt, 2),
        "감소율_단순중심점(%)": round(reduction_centroid, 2),
        "최적화_순수기여(%p)": round(reduction_opt - reduction_centroid, 2),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, "table14_15_summary_corrected.csv"), index=False, encoding="utf-8-sig")

print(f"\n\n저장 완료:")
print(f"  {os.path.join(OUT_DIR, 'table14_15_corrected.csv')}          (클러스터별 상세)")
print(f"  {os.path.join(OUT_DIR, 'table14_15_summary_corrected.csv')}  (기종별 최종 요약)")