"""
08_q95_sensitivity_analysis.py
--------------------------------------------------------------
리뷰어 코멘트 대응: Q95 수요지표 정의 검증 + 대안 지표(mean, median,
Q90, Q99) 민감도 분석.

- Table B1: 클러스터별 대표수요값 비교 (지표별)
- Table B2: 지표별 최적 station 좌표가 Q95 기준 대비 얼마나 이동하는지
- Table B3: 지표별 fleet size 비교 (Case 1: 적재+충전 포함)

[수정 1] CANDIDATED_RESULTS_OPTIMIZED.csv에는 클러스터 컬럼이 없으므로,
병원 좌표로 K-means(K=3, random_state=42, n_init=10)를 다시 학습하고
같은 모델로 후보지 좌표에 predict()해서 클러스터를 붙인다.
(원본 파이프라인 CANDIDATED_LOCATION_KDE 노트북 Cell 8과 동일 로직)

[수정 2] ★ 본문(Table 5/10)과 동일한 수요지표 산출 절차를 적용 ★
본문의 Q95는 다음 3단계로 만들어졌다:
    (1) 병원-날짜별 출고건수 합산
    (2) 일별 시계열에서 quantile(linear)
    (3) 팩 단위 올림(ceil)
기존 버전은 (1)과 (3)이 모두 빠져 있어 Table B1의 Q95 합계가 본문
Table 10과 어긋났다(2,358.6 vs 2,380). 이번 버전은 다섯 지표 전부를
동일한 3단계로 계산하므로, Table B1의 Q95 열이 본문과 정확히 일치한다.
후보지 선정 및 최적화 로직은 일절 변경하지 않았다.
"""

import glob
import math
import os

import numpy as np
import pandas as pd
import haversine as hs
from sklearn.cluster import KMeans

# =====================================================================
# 0. 경로 설정
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LON_COL, LAT_COL, NAME_COL, CLUSTER_COL = "병원경도", "병원위도", "기관명", "클러스터"
DATE_COL = "출고일자"          # [수정 2] 날짜 집계에 사용
MAX_RANGE_KM = 50
LOADING_TIME = 10  # 분

N_CLUSTERS = 3
RANDOM_STATE = 42
N_INIT = 10

# 클러스터 라벨을 0/1/2로 고정하기 위한 앵커 좌표 (논문 Table 6, 최적 station 좌표)
# -> kmeans는 매번 라벨 번호가 임의로 바뀔 수 있어서, 이 앵커에 가장 가까운 centroid를
#    해당 번호로 고정한다. (기존 Co_data_station 노트북 fix_cluster_labels와 동일 로직)
PAPER_TABLE6_REF = {
    0: (126.922365, 37.546467),
    1: (127.025865, 37.586967),
    2: (127.084365, 37.510467),
}

# 본문 Table 10의 클러스터별 Q95 합계 (재현 검증용)
PAPER_TABLE10_Q95 = {0: 2380, 1: 1946, 2: 3145}


def find_file(pattern, search_dirs=(DATA_DIR, BASE_DIR)):
    for d in search_dirs:
        matches = glob.glob(os.path.join(d, pattern))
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
    """KMeans 라벨(임의 순서)을 ref_coords 기준으로 0/1/2에 고정 매핑"""
    centroids = kmeans_model.cluster_centers_  # (lon, lat) 순서로 fit했다고 가정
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
# 1. 원본 2023 일별 출고 데이터 로드
# =====================================================================
daily_path = (
    find_file("*BLOOD_RELEASE_2023_WITH_Q95_UPDATED*.csv")
    or find_file("*BLOOD_RELEASE_2023_WITH_Q95*.csv")
    or find_file("*BLOOD_RELEASE*.csv")
)
if daily_path is None:
    raise FileNotFoundError("2023년 일별 출고 데이터 CSV를 data/ 폴더에서 찾지 못했습니다.")
print(f"[1] 일별 출고 데이터 로드: {daily_path}")

df_daily = read_csv_robust(daily_path)
df_daily.columns = [c.strip() for c in df_daily.columns]

release_col = [c for c in df_daily.columns if "출고건수" in c and "Q95" not in c]
release_col = release_col[0] if release_col else "출고건수"
print(f"    -> 일별 출고건수 컬럼: '{release_col}', 레코드 수: {len(df_daily):,}")

# ---------------------------------------------------------------------
# [수정 2 - 단계 (1)] 병원-날짜별 출고건수 합산
#   같은 병원의 같은 날짜에 여러 행이 존재하는 경우가 있어(2023년 기준 88행),
#   본문 4.2절과 동일하게 하루치로 합산한 뒤 분위수를 계산해야 한다.
#   이 단계를 빼면 Table B1의 Q95가 본문 Table 10보다 낮게 나온다.
# ---------------------------------------------------------------------
existing_q95_col = [c for c in df_daily.columns if "Q95" in c]
q95_ref = None
if existing_q95_col:
    q95_ref = df_daily.groupby(NAME_COL)[existing_q95_col[0]].first().reset_index()
    q95_ref.columns = [NAME_COL, "Q95_existing"]

n_before = len(df_daily)
df_daily = df_daily.groupby([NAME_COL, DATE_COL], as_index=False).agg(
    **{
        release_col: (release_col, "sum"),
        LON_COL: (LON_COL, "first"),
        LAT_COL: (LAT_COL, "first"),
    }
)
print(f"    -> 병원-날짜 집계 후: {len(df_daily):,}행 "
      f"(중복 {n_before - len(df_daily)}행이 하루치로 합산됨)")


# =====================================================================
# 2. 병원 단위로 5개 대표수요지표 재계산
#    [수정 2 - 단계 (2)(3)] 분위수 계산 후 팩 단위 올림
# =====================================================================
metric_funcs = {
    "Mean":   lambda s: np.ceil(s.mean()),
    "Median": lambda s: np.ceil(s.median()),
    "Q90":    lambda s: np.ceil(s.quantile(0.90)),
    "Q95":    lambda s: np.ceil(s.quantile(0.95)),
    "Q99":    lambda s: np.ceil(s.quantile(0.99)),
}

grp = df_daily.groupby(NAME_COL)[release_col]
hosp_demand = grp.agg(list(metric_funcs.values()))
hosp_demand.columns = list(metric_funcs.keys())
hosp_demand = hosp_demand.reset_index()

hosp_meta = (
    df_daily.groupby(NAME_COL)
    .agg(**{LON_COL: (LON_COL, "first"), LAT_COL: (LAT_COL, "first")})
    .reset_index()
)
hosp = hosp_meta.merge(hosp_demand, on=NAME_COL, how="left")
print(f"[2] 병원 단위 대표수요지표 계산 완료: {len(hosp)}개 병원")
print(hosp[["Mean", "Median", "Q90", "Q95", "Q99"]].describe().round(2))

if q95_ref is not None:
    check = hosp.merge(q95_ref, on=NAME_COL, how="left")
    max_diff = (check["Q95"] - check["Q95_existing"]).abs().max()
    n_match = int((check["Q95"] - check["Q95_existing"]).abs().lt(1e-9).sum())
    print(f"    -> 기존 Q95 컬럼과의 최대 차이: {max_diff:.4f} "
          f"(일치 병원 {n_match}/{len(check)}개)")
    if max_diff > 1e-9:
        print("    ⚠️ 0이 아닙니다. 본문과 산출 절차가 여전히 다를 수 있으니 확인하세요.")


# =====================================================================
# 3. 클러스터 재학습 (병원 좌표 기준) + 기존 매핑과 교차검증
# =====================================================================
print("\n[3] K-means 재학습 (K=3, random_state=42, n_init=10)...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT).fit(
    hosp[[LON_COL, LAT_COL]].values
)
label_map = fix_cluster_labels(kmeans, PAPER_TABLE6_REF, N_CLUSTERS)
hosp[CLUSTER_COL] = pd.Series(kmeans.labels_).map(label_map).values
print(f"    -> 클러스터별 병원 수: {hosp[CLUSTER_COL].value_counts().sort_index().to_dict()}")

# [수정 2 검증] 클러스터별 Q95 합계가 본문 Table 10과 일치하는지 확인
print("    -> 본문 Table 10 재현 검증:")
all_ok = True
for cl in sorted(hosp[CLUSTER_COL].unique()):
    got = int(hosp.loc[hosp[CLUSTER_COL] == cl, "Q95"].sum())
    exp = PAPER_TABLE10_Q95.get(cl)
    mark = "OK" if got == exp else "MISMATCH"
    if got != exp:
        all_ok = False
    print(f"       Cluster {cl}: 계산 {got:,} / 논문 {exp:,}  [{mark}]")
if all_ok:
    print("       ✅ 전부 일치 — Table B1을 논문에 그대로 반영해도 됩니다.")
else:
    print("       ❌ 불일치 — 결과를 논문에 반영하기 전에 원인을 확인하세요.")

# 기존 저장된 매핑(hospital_cluster_assignment.csv)이 있으면 일치율 확인
existing_map_path = find_file("hospital_cluster_assignment.csv", search_dirs=(OUT_DIR, DATA_DIR, BASE_DIR))
if existing_map_path:
    df_existing_map = read_csv_robust(existing_map_path)
    df_existing_map.columns = [c.strip() for c in df_existing_map.columns]
    existing_cluster_col = [c for c in df_existing_map.columns if "클러스터" in c or c.lower() == "cluster"]
    if existing_cluster_col:
        cmp = hosp[[NAME_COL, CLUSTER_COL]].merge(
            df_existing_map[[NAME_COL, existing_cluster_col[0]]], on=NAME_COL, how="inner"
        )
        agree = (cmp[CLUSTER_COL] == cmp[existing_cluster_col[0]].astype(int)).mean()
        print(f"    -> 기존 클러스터 매핑과 일치율: {agree*100:.1f}% "
              f"(100%가 아니면 라벨 앵커 좌표가 실제 centroid와 달라 재확인 필요)")


# =====================================================================
# 4. 후보지 로드 + 같은 kmeans 모델로 클러스터 predict()
#    [변경 없음]
# =====================================================================
cand_path = find_file("CANDIDATED_RESULTS_OPTIMIZED.csv")
if cand_path is None:
    raise FileNotFoundError("CANDIDATED_RESULTS_OPTIMIZED.csv를 data/ 폴더에서 찾지 못했습니다.")
print(f"\n[4] 후보지 로드: {cand_path}")

cand = read_csv_robust(cand_path)
cand.columns = [c.strip() for c in cand.columns]
if "Optimal" in cand.columns:
    cand = cand[cand["Optimal"] == 1].copy()

lat_cand_col = "위도" if "위도" in cand.columns else LAT_COL
lon_cand_col = "경도" if "경도" in cand.columns else LON_COL

raw_cluster = kmeans.predict(cand[[lon_cand_col, lat_cand_col]].values)
cand[CLUSTER_COL] = pd.Series(raw_cluster).map(label_map).values

print(f"    -> 유효 후보지 수: {len(cand)}개 "
      f"(클러스터별: {cand[CLUSTER_COL].value_counts().sort_index().to_dict()})")


# =====================================================================
# 5. 지표별 최적 station 재선정 (6.1절과 동일: round-trip demand-weighted distance)
#    [변경 없음]
# =====================================================================
def select_optimal_station(hosp_df, cand_df, demand_col):
    results = {}
    for cl in sorted(hosp_df[CLUSTER_COL].unique()):
        hospitals_cl = hosp_df[hosp_df[CLUSTER_COL] == cl]
        candidates_cl = cand_df[cand_df[CLUSTER_COL] == cl]

        best_obj, best_lat, best_lon = np.inf, None, None
        for _, c in candidates_cl.iterrows():
            c_lat, c_lon = c[lat_cand_col], c[lon_cand_col]
            distances = hospitals_cl.apply(
                lambda row: haversine_km(c_lat, c_lon, row[LAT_COL], row[LON_COL]), axis=1
            )
            if distances.max() > MAX_RANGE_KM:
                continue
            obj_val = 2 * np.sum(distances * hospitals_cl[demand_col])
            if obj_val < best_obj:
                best_obj, best_lat, best_lon = obj_val, c_lat, c_lon

        assert best_lat is not None, f"[{demand_col}] 클러스터 {cl}: {MAX_RANGE_KM}km 조건을 만족하는 후보지가 없습니다."
        results[cl] = {"lat": best_lat, "lon": best_lon, "objective": best_obj}
    return results


print("\n[5] 지표별 최적 station 재선정 중 (시간이 다소 걸릴 수 있습니다)...")
station_by_metric = {}
for metric in metric_funcs.keys():
    station_by_metric[metric] = select_optimal_station(hosp, cand, metric)
    print(f"    -> {metric} 완료: {station_by_metric[metric]}")

# --- Table B1: 클러스터별 대표수요값 비교 ---
b1_rows = []
for cl in sorted(hosp[CLUSTER_COL].unique()):
    h_cl = hosp[hosp[CLUSTER_COL] == cl]
    row = {"Cluster": cl, "Hospital_Count": len(h_cl)}
    for metric in metric_funcs.keys():
        row[f"{metric}_Total"] = int(h_cl[metric].sum())
        row[f"{metric}_Mean"] = round(h_cl[metric].mean(), 2)
    b1_rows.append(row)
table_b1 = pd.DataFrame(b1_rows)
table_b1.to_csv(os.path.join(OUT_DIR, "table_B1_demand_metric_comparison.csv"), index=False, encoding="utf-8-sig")
print("\n=== Table B1. Cluster-Level Demand by Metric ===")
print(table_b1.to_string(index=False))

# 논문 붙여넣기용 (total / avg 형식)
print("\n--- 논문 붙여넣기용 ---")
hdr = f"{'Cluster':<9}{'Hospitals':<11}" + "".join(f"{m + ' (total/avg)':<22}" for m in metric_funcs)
print(hdr)
for _, r in table_b1.iterrows():
    line = f"{int(r['Cluster']):<9}{int(r['Hospital_Count']):<11}"
    line += "".join(f"{int(r[m + '_Total']):,} / {r[m + '_Mean']:.2f}".ljust(22) for m in metric_funcs)
    print(line)

# --- Table B2: Q95 기준 대비 station 좌표 이동거리 ---
b2_rows = []
for cl in sorted(hosp[CLUSTER_COL].unique()):
    ref = station_by_metric["Q95"][cl]
    for metric in metric_funcs.keys():
        s = station_by_metric[metric][cl]
        shift_km = haversine_km(ref["lat"], ref["lon"], s["lat"], s["lon"])
        b2_rows.append({
            "Cluster": cl, "Metric": metric,
            "Latitude": round(s["lat"], 6), "Longitude": round(s["lon"], 6),
            "Shift_from_Q95_km": round(shift_km, 3),
        })
table_b2 = pd.DataFrame(b2_rows)
table_b2.to_csv(os.path.join(OUT_DIR, "table_B2_station_shift.csv"), index=False, encoding="utf-8-sig")
print("\n=== Table B2. Optimal Station Shift Relative to Q95 Baseline ===")
print(table_b2.to_string(index=False))


# =====================================================================
# 6. 지표별 fleet size 재계산 (7.1절과 동일, Case 1: 적재+충전 포함)
#    [변경 없음]
# =====================================================================
drones = {
    "Wingcopter 198": {"MAX_PACKS_PER_TRIP": 7, "DRONE_SPEED": 150},
    "DJI FlyCart30": {"MAX_PACKS_PER_TRIP": 36, "DRONE_SPEED": 72},
}


def trip_time_min(dist_km, speed_kmh, include_loading=True, include_charging=True):
    flight_time = (2 * dist_km / speed_kmh) * 60
    t = flight_time
    if include_loading:
        t += LOADING_TIME
    if include_charging:
        t += 0.5 * flight_time
    return t


def calculate_fleet_size(hosp_df, hub_coords_by_cluster, demand_col, drone_params):
    max_packs = drone_params["MAX_PACKS_PER_TRIP"]
    speed = drone_params["DRONE_SPEED"]
    fleet = {}
    for cl, hub in hub_coords_by_cluster.items():
        h = hosp_df[hosp_df[CLUSTER_COL] == cl]
        total_time = 0.0
        for _, row in h.iterrows():
            dist = haversine_km(hub["lat"], hub["lon"], row[LAT_COL], row[LON_COL])
            t = trip_time_min(dist, speed)
            trips = math.ceil(row[demand_col] / max_packs)
            total_time += trips * t
        fleet[cl] = max(1, math.ceil(total_time / 1440))
    return fleet


print("\n[6] 지표별 fleet size 재계산 중 (Case 1: 적재+충전 포함)...")
b3_rows = []
for metric in metric_funcs.keys():
    hub_coords = station_by_metric[metric]
    for drone_name, params in drones.items():
        fleet = calculate_fleet_size(hosp, hub_coords, metric, params)
        row = {"Metric": metric, "Drone": drone_name}
        for cl in sorted(fleet.keys()):
            row[f"Cluster_{cl}"] = fleet[cl]
        row["Total"] = sum(fleet.values())
        b3_rows.append(row)
table_b3 = pd.DataFrame(b3_rows)
table_b3.to_csv(os.path.join(OUT_DIR, "table_B3_fleet_size_by_metric.csv"), index=False, encoding="utf-8-sig")
print("\n=== Table B3. Fleet Size by Demand Metric (Case 1: loading + charging) ===")
print(table_b3.to_string(index=False))

print(f"\n완료. 결과 파일: {OUT_DIR}\\table_B1_demand_metric_comparison.csv, "
      f"table_B2_station_shift.csv, table_B3_fleet_size_by_metric.csv")