# -*- coding: utf-8 -*-
"""
00_fix_table5_hospital_count.py

목적
----
Table 5의 "Hospital Count"가 실제 병원 수가 아니라 dedup 안 된 일별
레코드 수였던 문제만 우선 해결한다. (Elbow/Silhouette/대안 알고리즘 비교는 다음 단계)

사용법
------
VS Code 프로젝트 루트(= data/ 폴더가 있는 위치)에 이 파일을 놓고 실행:

    python 00_fix_table5_hospital_count.py

출력
----
- outputs/table5_corrected.csv
- 콘솔에 Before/After 비교 출력
"""

import glob
import os
import sys

import pandas as pd
from sklearn.cluster import KMeans

DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42


def find_file(patterns):
    for pat in patterns:
        matches = glob.glob(os.path.join(DATA_DIR, pat))
        if matches:
            return matches[0]
    return None


def read_csv_robust(path):
    for enc in ["utf-8", "utf-8-sig", "cp949"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise RuntimeError(f"'{path}' 파일을 utf-8/cp949로 읽지 못했습니다.")


# ------------------------------------------------------------------
# 1. 데이터 로드 (파일명에 "(1)" 등 접미사가 붙어있어도 자동으로 찾음)
# ------------------------------------------------------------------
q95_path = find_file(["*Q95_UPDATED*.csv", "*Q95*UPDATED*.csv", "*WITH_Q95*.csv"])
if q95_path is None:
    sys.exit("❌ data/ 폴더에서 Q95 포함 병원 데이터 파일을 찾지 못했습니다.")
print(f"[로드] {q95_path}")

df_raw = read_csv_robust(q95_path)
df_raw.columns = [c.strip() for c in df_raw.columns]

lon_col, lat_col, name_col = "병원경도", "병원위도", "기관명"
q95_col = [c for c in df_raw.columns if "Q95" in c][0]

print(f"[정보] 원본 행 수 (dedup 전, 일별 레코드): {len(df_raw):,}")

# ------------------------------------------------------------------
# 2. ★ 핵심 수정: 반드시 병원 단위로 먼저 집계(dedup) ★
#    기존 버그: dedup 없이 30,745개 레코드를 그대로 KMeans에 넣어서
#    출고 빈도가 높은 병원에 암묵적 가중치가 걸렸고,
#    "레코드 수"가 "병원 수"로 잘못 표에 들어감.
# ------------------------------------------------------------------
hosp = (
    df_raw.groupby(name_col)
    .agg(
        **{
            lon_col: (lon_col, "first"),
            lat_col: (lat_col, "first"),
            q95_col: (q95_col, "first"),
        }
    )
    .reset_index()
)
n_hospitals = len(hosp)
print(f"[정보] 중복 제거 후 고유 병원 수: {n_hospitals}")

# ------------------------------------------------------------------
# 3. k=3 K-means (dedup된 366개 병원 좌표만 사용)
# ------------------------------------------------------------------
coords = hosp[[lon_col, lat_col]].values
km3 = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit(coords)
hosp["Cluster"] = km3.labels_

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

out_path = os.path.join(OUT_DIR, "table5_corrected.csv")
table5.to_csv(out_path, index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------
# 4. Before/After 비교 출력
# ------------------------------------------------------------------
print("\n=== [Before] 논문에 실린 값 (dedup 없이 계산된 값) ===")
print("Cluster 0: Hospital Count(기재값) 12,491")
print("Cluster 1: Hospital Count(기재값) 9,463")
print("Cluster 2: Hospital Count(기재값) 8,791")

print("\n=== [After] 수정된 Table 5 (실제 병원 수 기준) ===")
print(table5.to_string(index=False))

print(f"\n[저장 완료] {out_path}")
