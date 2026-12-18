# -*- coding: utf-8 -*-
"""
06_hybrid_fleet_sizing.py
=====================================================================
[무엇을 고쳤나 - 요약]

기존 코드(노트북 12/14/15/17번 셀)는 클러스터 하나에 드론 기종을
"Wingcopter 198 하나만" 또는 "DJI FlyCart30 하나만" 통일해서 썼음.

문제: 병원별 Q95 수요가 극단적으로 치우쳐 있음
  - Q95 <= 7팩인 병원: 266/366 (73%), 그런데 전체 수요의 13.2%뿐
  - Q95 >  7팩인 병원: 100/366 (27%), 전체 수요의 86.8%를 차지

그 결과:
  - Wingcopter(7팩) 하나로 통일 -> 대형병원이 여러 번 왕복해야 해서 운행 폭증 (1,245회)
  - DJI(36팩) 하나로 통일       -> 소형병원 266곳이 36팩 용량을 4팩만 채우고 뜸 (활용률 40.9%)

해법: "이원화 기단(Tiered/Hybrid Fleet)"
  - 1드론-1병원-왕복 셔틀 구조는 그대로 유지 (콜드체인/응급성 방어 논리 안 건드림)
  - 병원 "자신의" Q95 수요 크기에 따라 담당 기종만 다르게 배정
      Q95 <= HYBRID_THRESHOLD_PACKS(=7, Wingcopter 1회 적재량) -> Wingcopter 198 전담
      Q95 >  HYBRID_THRESHOLD_PACKS                            -> DJI FlyCart30 전담
  - 두 기종은 서로 다른 드론 풀(시간 자원 공유 안 함)이므로,
    클러스터별로 두 풀의 필요 대수를 "각자" 올림해서 더함

검증 결과(사전 계산, 클러스터별로 공정 비교):
    클러스터    Wingcopter단일    DJI단일    하이브리드
    CL0          5대              3대        3대
    CL1          4대              2대        2대
    CL2          6대              4대        3대
    합계        15대              9대        8대   <- 하이브리드가 최선

이 스크립트는:
  1) 기존 균일 기단(Wingcopter만/DJI만) 계산을 그대로 재현 (원본 Table 12/14/15와 비교용)
  2) 새로운 하이브리드 기단 계산을 추가
  3) 4개 시나리오(Case1~4) 전부에 대해 일별 시뮬레이션(2020-2024)까지 하이브리드로 재실행
  4) 기존 혈액원 vs 최적 스테이션 거리비교(Table 16/17)도 하이브리드 기준으로 재계산
  5) 모든 결과를 outputs 폴더에 CSV로 저장

[중요 - 자체완결형으로 수정됨]
이전 버전은 hospital_cluster_assignment.csv라는 외부 파일에 의존했으나,
이 파일은 Colab 노트북 6번 셀에서만 저장되고 로컬 outputs 폴더에는 없는 경우가 많음
(table6_FINAL.csv, hospital_level_366.csv만 있고 클러스터 매핑 파일은 없는 상태 확인됨).

그래서 이 스크립트는 병원-클러스터 매핑을 "자체적으로 재수행"함
(노트북 2번/6번 셀과 완전히 동일한 방법: K-means(k=3) + Table 6 좌표 앵커 고정).
따라서 이제 실행 전 필요한 건 단 두 가지뿐:
  - table6_final.csv (또는 table6_FINAL.csv)  : 클러스터별 최적 스테이션 좌표, refind_optimal_location3.py 산출물
  - FINAL_2020_2024_WITH_CLUSTER_0402.csv     : data 폴더, 2020-2024 일별 출고 원자료
  - Q95 CSV (*WITH_Q95* 또는 *Q95_UPDATED*)   : data 폴더, 2023년 병원별 Q95 원자료

병원-클러스터 매핑 결과는 이 스크립트 실행 시 outputs\hospital_cluster_assignment.csv로
새로 저장되므로, 다음 실행부터는 이 파일이 그대로 재사용됨(매번 재계산해도 K-means에
n_init/random_state를 고정했고 Table 6 좌표로 라벨을 앵커링하므로 결과는 항상 동일함).

실행:
  PS paper> py 06_hybrid_fleet_sizing.py
=====================================================================
"""

import glob
import math
import os
import sys

import numpy as np
import pandas as pd
import haversine as hs
from sklearn.cluster import KMeans

# 콘솔에서 한글/이모지 출력 시 인코딩 에러 방지 (Windows PowerShell 대비)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# =====================================================================
# 0. 경로 설정 (VS Code / 로컬 Windows 환경)
# =====================================================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # paper/
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LON_COL, LAT_COL, NAME_COL = "병원경도", "병원위도", "기관명"
LOADING_TIME = 10  # 분, 1차 논문 방법론과 동일 (운행 1회당 적재시간)

# [핵심] 이원화 기단의 임계값. Wingcopter 198의 1회 적재량(7팩)을 그대로 사용.
# 근거: 이 값 이하 수요는 Wingcopter 1회 운행으로 완전히 커버 가능하므로,
#       그 이상 수요를 가진 병원(대형병원)에만 대용량 DJI를 투입하는 것이 합리적.
HYBRID_THRESHOLD_PACKS = 7

# K-means 클러스터링 설정 (노트북 2번/6번 셀과 완전히 동일)
RANDOM_STATE = 42
N_CLUSTERS = 3
N_INIT = 10  # [중요] 명시하지 않으면 sklearn 버전마다 기본값이 달라 결과가 바뀔 수 있음

# 클러스터 라벨을 고정할 기준점 (1차 논문 Table 6 좌표, Lon/Lat 순서).
# 이 좌표 자체가 최종 결과가 아니라, "클러스터 0/1/2가 항상 같은 지역을 가리키게" 만드는 앵커 역할만 함.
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
    """KMeans 라벨(임의 순서)을 ref_coords(Table 6 좌표) 기준으로 0/1/2에 고정 매핑"""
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
# 1. 데이터 로드 + 병원-클러스터 매핑 (자체 재수행, 외부 파일 의존성 없음)
# =====================================================================
# 1-1. Table 6 (최적 스테이션 좌표) - refind_optimal_location3.py 산출물
table6_path = find_file("table6_final*.csv") or find_file("table6_FINAL*.csv") or find_file("*table6*final*.csv")
if table6_path is None:
    raise FileNotFoundError(
        f"table6_final.csv(최적 스테이션 좌표)를 {OUT_DIR}에서 찾지 못했습니다. "
        f"먼저 refind_optimal_location3.py를 실행해서 Table 6을 생성하세요."
    )
table6 = read_csv_robust(table6_path)
hub_coords = {int(row["Cluster"]): (row["Latitude"], row["Longitude"]) for _, row in table6.iterrows()}
print(f"[로드 완료] 최적 스테이션 좌표: {table6_path}")
print("허브 좌표:", hub_coords)

# 1-2. Q95 원자료 로드 + 병원 단위 dedup
q95_path = find_file("*Q95_UPDATED*.csv") or find_file("*WITH_Q95*.csv")
if q95_path is None:
    raise FileNotFoundError(f"Q95 CSV 파일을 {DATA_DIR}에서 찾지 못했습니다.")
df_q95_raw = read_csv_robust(q95_path)
df_q95_raw.columns = [c.strip() for c in df_q95_raw.columns]
q95_col = [c for c in df_q95_raw.columns if "Q95" in c][0]

# [핵심] 병원 단위 dedup (날짜별 행을 그대로 쓰면 Q95가 중복 합산되는 문제)
hosp_full = (
    df_q95_raw.groupby(NAME_COL)
    .agg(**{LON_COL: (LON_COL, "first"), LAT_COL: (LAT_COL, "first"), q95_col: (q95_col, "first")})
    .reset_index()
)
print(f"[로드 완료] 병원 단위 dedup 완료: {len(hosp_full)}개 병원, Q95 컬럼명: {q95_col}")

# 1-3. [자체 재수행] K-means(k=3) 클러스터링 + Table 6 좌표로 라벨 앵커 고정
#      -> hospital_cluster_assignment.csv가 로컬에 없어도 항상 동일한 결과를 재현함
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT).fit(
    hosp_full[[LON_COL, LAT_COL]].values
)
label_map = fix_cluster_labels(kmeans, PAPER_TABLE6_REF, N_CLUSTERS)
hosp_full["Cluster"] = pd.Series(kmeans.labels_).map(label_map).values

cluster_counts = hosp_full["Cluster"].value_counts().sort_index().to_dict()
print(f"[클러스터링 완료] 클러스터별 병원 수: {cluster_counts}")
assert sum(cluster_counts.values()) == len(hosp_full), "클러스터 배정 개수가 병원 수와 다릅니다."

# 다음 실행부터 재사용할 수 있도록 저장 (선택 사항, 필수 아님)
hosp_full[[NAME_COL, "Cluster"]].to_csv(
    os.path.join(OUT_DIR, "hospital_cluster_assignment.csv"), index=False, encoding="utf-8-sig"
)
print(f"[저장 완료] hospital_cluster_assignment.csv (다음 실행부터는 이 파일을 참고용으로 확인 가능)\n")


# =====================================================================
# 2. 드론 스펙 (기존과 동일, 변경 없음)
# =====================================================================
drones = {
    "Wingcopter 198": {"MAX_DISTANCE": 75, "MAX_PACKS_PER_TRIP": 7, "DRONE_SPEED": 150, "TOTAL_WEIGHT": 6},
    "DJI FlyCart30": {"MAX_DISTANCE": 16, "MAX_PACKS_PER_TRIP": 36, "DRONE_SPEED": 72, "TOTAL_WEIGHT": 30},
}


def trip_time_min(dist_km, speed_kmh, include_loading, include_charging):
    flight_time = (2 * dist_km / speed_kmh) * 60  # 왕복 비행시간(분)
    t = flight_time
    if include_loading:
        t += LOADING_TIME
    if include_charging:
        t += 0.5 * flight_time
    return t


# =====================================================================
# 3. [신규] 병원별 담당 기종 배정 (이원화 기단의 핵심)
# =====================================================================
hosp_full["Assigned_Drone"] = np.where(
    hosp_full[q95_col] <= HYBRID_THRESHOLD_PACKS, "Wingcopter 198", "DJI FlyCart30"
)

print("=" * 70)
print(f"[하이브리드 배정 요약] 임계값 = {HYBRID_THRESHOLD_PACKS}팩 (Wingcopter 1회 적재량)")
print("=" * 70)
tier_summary = (
    hosp_full.groupby("Assigned_Drone")
    .agg(Hospital_Count=(NAME_COL, "count"), Total_Q95_Demand=(q95_col, "sum"))
    .reset_index()
)
tier_summary["Demand_Share(%)"] = round(tier_summary["Total_Q95_Demand"] / hosp_full[q95_col].sum() * 100, 1)
print(tier_summary.to_string(index=False))
tier_summary.to_csv(os.path.join(OUT_DIR, "hybrid_tier_assignment_summary.csv"), index=False, encoding="utf-8-sig")

hosp_full[[NAME_COL, "Cluster", q95_col, "Assigned_Drone"]].to_csv(
    os.path.join(OUT_DIR, "hospital_drone_tier_assignment.csv"), index=False, encoding="utf-8-sig"
)
print(f"\n저장 완료: hybrid_tier_assignment_summary.csv, hospital_drone_tier_assignment.csv\n")


# =====================================================================
# 4. 기단 규모 산정 함수 - (A) 기존 균일 기단, (B) 신규 하이브리드 기단
# =====================================================================
def calculate_fleet_size_uniform(hosp_full, hub_coords, drone_params, include_loading, include_charging):
    """[원본 로직 그대로] 클러스터 전체가 한 기종만 사용하는 경우"""
    max_packs = drone_params["MAX_PACKS_PER_TRIP"]
    speed = drone_params["DRONE_SPEED"]
    fleet = {}
    for cl, (hlat, hlon) in hub_coords.items():
        h = hosp_full[hosp_full["Cluster"] == cl]
        total_time = 0.0
        for _, row in h.iterrows():
            dist = haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL])
            t = trip_time_min(dist, speed, include_loading, include_charging)
            trips = math.ceil(row[q95_col] / max_packs)
            total_time += trips * t
        fleet[cl] = max(1, math.ceil(total_time / 1440))
    return fleet


def calculate_fleet_size_hybrid(hosp_full, hub_coords, drones, include_loading, include_charging):
    """
    [신규] 병원별로 배정된(Assigned_Drone) 기종에 따라 두 개의 독립된 드론 풀을 운용.
    두 기종은 시간 자원을 공유하지 않으므로, 클러스터별로 각 풀을 "따로" 올림해서 더함.
    반환: {cluster: {drone_name: n_drones}}
    """
    fleet = {}
    for cl, (hlat, hlon) in hub_coords.items():
        fleet[cl] = {}
        h_cl = hosp_full[hosp_full["Cluster"] == cl]
        for drone_name, drone_params in drones.items():
            sub = h_cl[h_cl["Assigned_Drone"] == drone_name]
            if len(sub) == 0:
                fleet[cl][drone_name] = 0
                continue
            max_packs = drone_params["MAX_PACKS_PER_TRIP"]
            speed = drone_params["DRONE_SPEED"]
            total_time = 0.0
            for _, row in sub.iterrows():
                dist = haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL])
                t = trip_time_min(dist, speed, include_loading, include_charging)
                trips = math.ceil(row[q95_col] / max_packs)
                total_time += trips * t
            fleet[cl][drone_name] = max(1, math.ceil(total_time / 1440))
    return fleet


# =====================================================================
# 5. Table 12 확장 - 균일 기단(Wingcopter만/DJI만) vs 하이브리드 기단
# =====================================================================
SCENARIOS = {
    "Case 1 (적재O, 충전O)": {"loading": True, "charging": True},
    "Case 2 (적재O, 충전X)": {"loading": True, "charging": False},
    "Case 3 (적재X, 충전O)": {"loading": False, "charging": True},
    "Case 4 (적재X, 충전X)": {"loading": False, "charging": False},
}

table12_rows = []
print("=" * 70)
print("Table 12 (확장) - 균일 기단 vs 하이브리드 기단 필요 대수 비교")
print("=" * 70)
for scenario_name, cfg in SCENARIOS.items():
    inc_load, inc_chg = cfg["loading"], cfg["charging"]

    # (A) 균일 기단 - 원본 방식 그대로 (비교 기준선)
    uniform_fleets = {
        dn: calculate_fleet_size_uniform(hosp_full, hub_coords, dp, inc_load, inc_chg)
        for dn, dp in drones.items()
    }
    # (B) 하이브리드 기단 - 신규
    hybrid_fleet = calculate_fleet_size_hybrid(hosp_full, hub_coords, drones, inc_load, inc_chg)

    print(f"\n--- {scenario_name} ---")
    for dn, fleet in uniform_fleets.items():
        total = sum(fleet.values())
        print(f"  [균일:{dn:<15}] " + ", ".join(f"CL{cl}={n}" for cl, n in fleet.items()) + f"  합계={total}대")
        for cl, n in fleet.items():
            table12_rows.append({
                "시나리오": scenario_name, "구성": f"균일-{dn}", "클러스터": cl, "필요대수": n,
            })

    hybrid_total_by_cl = {cl: sum(v.values()) for cl, v in hybrid_fleet.items()}
    detail = ", ".join(
        f"CL{cl}=(Wing{v.get('Wingcopter 198', 0)}+DJI{v.get('DJI FlyCart30', 0)}={hybrid_total_by_cl[cl]})"
        for cl, v in hybrid_fleet.items()
    )
    print(f"  [하이브리드]        " + detail + f"  합계={sum(hybrid_total_by_cl.values())}대")
    for cl, v in hybrid_fleet.items():
        table12_rows.append({
            "시나리오": scenario_name, "구성": "하이브리드", "클러스터": cl,
            "필요대수": hybrid_total_by_cl[cl],
            "Wingcopter_대수": v.get("Wingcopter 198", 0),
            "DJI_대수": v.get("DJI FlyCart30", 0),
        })

table12_df = pd.DataFrame(table12_rows)
table12_df.to_csv(os.path.join(OUT_DIR, "table12_hybrid_final.csv"), index=False, encoding="utf-8-sig")
print(f"\n저장 완료: table12_hybrid_final.csv\n")


# =====================================================================
# 6. 일별 시뮬레이션(2020-2024) - 균일 기단 + 하이브리드 기단 둘 다 실행
# =====================================================================
hist_path = find_file("FINAL_2020_2024_WITH_CLUSTER_0402.csv")
if hist_path is None:
    raise FileNotFoundError(
        f"FINAL_2020_2024_WITH_CLUSTER_0402.csv를 {DATA_DIR}에서 찾지 못했습니다. "
        f"(참고: FINAL_2020_2024_WITH_CLUSTER_DISTANCE.csv는 이미 집계된 요약 파일이라 "
        f"날짜별 시뮬레이션에는 쓸 수 없습니다.)"
    )
df_hist = read_csv_robust(hist_path)
df_hist.columns = [c.strip() for c in df_hist.columns]
df_hist["출고일자"] = pd.to_datetime(df_hist["출고일자"])
if "cluster" in df_hist.columns:
    df_hist = df_hist.drop(columns=["cluster"])  # 원본 컬럼은 신뢰하지 않고 버림

n_before = df_hist[NAME_COL].nunique()
df_hist = df_hist.merge(hosp_full[[NAME_COL, "Cluster", "Assigned_Drone"]], on=NAME_COL, how="inner")
n_after = df_hist[NAME_COL].nunique()
print(f"2020~2024 데이터: {n_before}개 병원 중 {n_after}개가 캐노니컬 병원 목록(366개)에 매칭됨 "
      f"({n_before - n_after}개 병원은 2023년 Q95 기준 목록에 없어 제외됨)\n")

# 거리 캐싱 (병원-허브 거리는 날짜와 무관하게 고정)
dist_cache = {}
for _, row in hosp_full.iterrows():
    cl = row["Cluster"]
    hlat, hlon = hub_coords[cl]
    dist_cache[row[NAME_COL]] = haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL])


def simulate_day_uniform(day_df, drone_params, num_drones, include_loading, include_charging):
    """[원본 로직 그대로] 균일 기단 - 기종 하나로 클러스터 전체 처리"""
    speed = drone_params["DRONE_SPEED"]
    max_packs = drone_params["MAX_PACKS_PER_TRIP"]
    drones_time = [0.0] * num_drones
    for _, row in day_df.iterrows():
        hosp_name = row[NAME_COL]
        if hosp_name not in dist_cache or row["출고건수"] <= 0:
            continue
        dist = dist_cache[hosp_name]
        t = trip_time_min(dist, speed, include_loading, include_charging)
        trips = math.ceil(row["출고건수"] / max_packs)
        for _ in range(trips):
            idx = int(np.argmin(drones_time))
            drones_time[idx] += t
    return max(drones_time) if drones_time else 0.0


def simulate_day_hybrid(day_df, hybrid_fleet_cl, drones, include_loading, include_charging):
    """
    [신규] 하이브리드 기단 - 두 기종 풀을 독립적으로 운용.
    day_df에는 이미 Assigned_Drone 컬럼이 merge되어 있어야 함.
    성공 판정은 "두 풀 모두" 1440분 이내에 처리를 끝내는가로 정의.
    """
    max_times = []
    for drone_name, drone_params in drones.items():
        n_drones = hybrid_fleet_cl.get(drone_name, 0)
        sub = day_df[day_df["Assigned_Drone"] == drone_name]
        if n_drones == 0:
            # 이 기종을 담당할 병원이 애초에 없는 클러스터 -> 스킵
            continue
        speed = drone_params["DRONE_SPEED"]
        max_packs = drone_params["MAX_PACKS_PER_TRIP"]
        drones_time = [0.0] * n_drones
        for _, row in sub.iterrows():
            hosp_name = row[NAME_COL]
            if hosp_name not in dist_cache or row["출고건수"] <= 0:
                continue
            dist = dist_cache[hosp_name]
            t = trip_time_min(dist, speed, include_loading, include_charging)
            trips = math.ceil(row["출고건수"] / max_packs)
            for _ in range(trips):
                idx = int(np.argmin(drones_time))
                drones_time[idx] += t
        max_times.append(max(drones_time) if drones_time else 0.0)
    return max(max_times) if max_times else 0.0


def run_scenario_uniform_and_hybrid(scenario_name, include_loading, include_charging, df_hist, hosp_full, hub_coords):
    print(f"\n{'='*70}\n## {scenario_name}\n{'='*70}")
    summary = []

    # --- (A) 균일 기단 시뮬레이션 (원본 방식) ---
    for drone_name, drone_params in drones.items():
        fleet = calculate_fleet_size_uniform(hosp_full, hub_coords, drone_params, include_loading, include_charging)
        for cl in hub_coords.keys():
            cluster_df = df_hist[df_hist["Cluster"] == cl]
            n_drones = fleet[cl]
            day_results = []
            for date, day_df in cluster_df.groupby("출고일자"):
                max_time = simulate_day_uniform(day_df, drone_params, n_drones, include_loading, include_charging)
                day_results.append(max_time <= 1440)
            n_total, n_success = len(day_results), sum(day_results)
            rate = (n_success / n_total * 100) if n_total else 0.0
            print(f"  [균일:{drone_name:<15}] Cluster {cl} ({n_drones}대): "
                  f"{n_success}/{n_total}일 성공 ({rate:.2f}%)")
            summary.append({
                "시나리오": scenario_name, "구성": f"균일-{drone_name}", "클러스터": cl,
                "드론대수": n_drones, "성공일수": n_success, "전체일수": n_total, "성공률(%)": round(rate, 2),
            })

    # --- (B) 하이브리드 기단 시뮬레이션 (신규) ---
    hybrid_fleet = calculate_fleet_size_hybrid(hosp_full, hub_coords, drones, include_loading, include_charging)
    for cl in hub_coords.keys():
        cluster_df = df_hist[df_hist["Cluster"] == cl]
        fleet_cl = hybrid_fleet[cl]
        n_total_drones = sum(fleet_cl.values())
        day_results = []
        for date, day_df in cluster_df.groupby("출고일자"):
            max_time = simulate_day_hybrid(day_df, fleet_cl, drones, include_loading, include_charging)
            day_results.append(max_time <= 1440)
        n_total, n_success = len(day_results), sum(day_results)
        rate = (n_success / n_total * 100) if n_total else 0.0
        print(f"  [하이브리드         ] Cluster {cl} "
              f"(Wing{fleet_cl.get('Wingcopter 198', 0)}+DJI{fleet_cl.get('DJI FlyCart30', 0)}={n_total_drones}대): "
              f"{n_success}/{n_total}일 성공 ({rate:.2f}%)")
        summary.append({
            "시나리오": scenario_name, "구성": "하이브리드", "클러스터": cl,
            "드론대수": n_total_drones, "성공일수": n_success, "전체일수": n_total, "성공률(%)": round(rate, 2),
        })

    return summary


all_results = []
for scenario_name, cfg in SCENARIOS.items():
    all_results.extend(
        run_scenario_uniform_and_hybrid(scenario_name, cfg["loading"], cfg["charging"], df_hist, hosp_full, hub_coords)
    )

result_df = pd.DataFrame(all_results)
result_df.to_csv(os.path.join(OUT_DIR, "table12_13_hybrid_final.csv"), index=False, encoding="utf-8-sig")
print("\n\n" + "=" * 70)
print("전체 시나리오 요약 (균일 기단 vs 하이브리드 기단)")
print("=" * 70)
print(result_df.to_string(index=False))
print(f"\n저장 완료: table12_13_hybrid_final.csv\n")


# =====================================================================
# 7. 기존 혈액원 vs 최적 스테이션 거리 비교 - 균일/하이브리드 둘 다 계산
# =====================================================================
existing_centers = {
    0: (37.5617672, 126.8075326, "서울중앙혈액원"),
    1: (37.6479147, 127.0622334, "서울동부혈액원"),
    2: (37.4822675, 127.0489626, "서울남부혈액원"),
}
print("=" * 70)
print("클러스터 <-> 기존 혈액원 최근접 매칭 확인 (매번 재확인 권장)")
print("=" * 70)
for cl, (hlat, hlon) in hub_coords.items():
    dists = {name: haversine_km(hlat, hlon, elat, elon) for _, (elat, elon, name) in existing_centers.items()}
    nearest = min(dists, key=dists.get)
    print(f"Cluster {cl} 최적 스테이션 -> 최근접 기존 혈액원: {nearest} ({dists[nearest]:.2f}km)")

comparison_rows = []

# (A) 균일 기단 기준 비교 (원본 Table 16/17과 동일한 방식)
for drone_name, drone_params in drones.items():
    max_packs = drone_params["MAX_PACKS_PER_TRIP"]
    for cl in hub_coords.keys():
        h = hosp_full[hosp_full["Cluster"] == cl]
        elat, elon, ename = existing_centers[cl]
        hlat, hlon = hub_coords[cl]
        exist_dist = h.apply(lambda row: haversine_km(elat, elon, row[LAT_COL], row[LON_COL]), axis=1)
        opt_dist = h.apply(lambda row: haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL]), axis=1)
        rounds = np.ceil(h[q95_col] / max_packs)
        exist_total = (exist_dist * 2 * rounds).sum()
        opt_total = (opt_dist * 2 * rounds).sum()
        reduction_pct = (exist_total - opt_total) / exist_total * 100 if exist_total > 0 else 0
        comparison_rows.append({
            "구성": f"균일-{drone_name}", "클러스터": cl, "기존혈액원": ename,
            "기존_총이동거리(km)": round(exist_total, 1), "최적_총이동거리(km)": round(opt_total, 1),
            "감소율(%)": round(reduction_pct, 2),
        })

# (B) 하이브리드 기준 비교 (신규) - 병원마다 자신에게 배정된 기종의 적재량을 사용
for cl in hub_coords.keys():
    h = hosp_full[hosp_full["Cluster"] == cl].copy()
    elat, elon, ename = existing_centers[cl]
    hlat, hlon = hub_coords[cl]
    exist_dist = h.apply(lambda row: haversine_km(elat, elon, row[LAT_COL], row[LON_COL]), axis=1)
    opt_dist = h.apply(lambda row: haversine_km(hlat, hlon, row[LAT_COL], row[LON_COL]), axis=1)
    max_packs_series = h["Assigned_Drone"].map(lambda dn: drones[dn]["MAX_PACKS_PER_TRIP"])
    rounds = np.ceil(h[q95_col] / max_packs_series)
    exist_total = (exist_dist * 2 * rounds).sum()
    opt_total = (opt_dist * 2 * rounds).sum()
    reduction_pct = (exist_total - opt_total) / exist_total * 100 if exist_total > 0 else 0
    comparison_rows.append({
        "구성": "하이브리드", "클러스터": cl, "기존혈액원": ename,
        "기존_총이동거리(km)": round(exist_total, 1), "최적_총이동거리(km)": round(opt_total, 1),
        "감소율(%)": round(reduction_pct, 2),
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(os.path.join(OUT_DIR, "table16_17_hybrid_final.csv"), index=False, encoding="utf-8-sig")
print("\n\n" + "=" * 70)
print("기존 vs 최적 위치 이동거리 비교 (균일 기단 vs 하이브리드 기단)")
print("=" * 70)
print(comparison_df.to_string(index=False))
print(f"\n저장 완료: table16_17_hybrid_final.csv")


# =====================================================================
# 8. 최종 요약 (Case 1 기준 총 필요 대수 비교)
# =====================================================================
print("\n\n" + "=" * 70)
print("[최종 요약] Case 1(적재O, 충전O) 기준 총 필요 드론 대수")
print("=" * 70)
case1 = table12_df[table12_df["시나리오"] == "Case 1 (적재O, 충전O)"]
for 구성 in ["균일-Wingcopter 198", "균일-DJI FlyCart30", "하이브리드"]:
    total = case1[case1["구성"] == 구성]["필요대수"].sum()
    print(f"  {구성:<20}: 총 {total}대")

print("\n모든 산출물은 다음 폴더에 저장되었습니다:")
print(f"  {OUT_DIR}")
print("  - hybrid_tier_assignment_summary.csv")
print("  - hospital_drone_tier_assignment.csv")
print("  - table12_hybrid_final.csv")
print("  - table12_13_hybrid_final.csv")
print("  - table16_17_hybrid_final.csv")