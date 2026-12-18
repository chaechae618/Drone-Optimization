# -*- coding: utf-8 -*-
"""
11_tableB1_recompute.py
=====================================================================
[목적]
Appendix B의 Table B1만 재계산한다. 08번 전체를 돌리면 후보지 최적화
루프(수천 개 후보 x 5개 지표) 때문에 오래 걸리지만, Table B1은 수요
지표 집계만 하면 되므로 몇 초면 끝난다.

[핵심]
본문(Table 5/10)의 Q95는 다음 절차로 만들어졌다:
    병원-날짜별 출고건수 합산 -> quantile(0.95, linear) -> 올림(ceil)
현재 Table B1의 Mean/Median/Q90/Q99는 이 두 단계(날짜 집계, 올림)가
모두 빠진 옛 파이프라인 값이다. 이 스크립트는 다섯 지표 전부를 본문과
동일한 절차로 다시 계산한다.

[검증]
Q95 열이 2,380 / 1,946 / 3,145 로 나오면 절차가 본문과 일치한다는 뜻이다.
이 값이 안 나오면 결과를 논문에 반영하지 말 것.

[실행]
  py 11_tableB1_recompute.py

[출력]
  콘솔에 붙여넣기용 Table B1 + outputs/table_B1_recomputed.csv
=====================================================================
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LON_COL, LAT_COL, NAME_COL, DATE_COL = "병원경도", "병원위도", "기관명", "출고일자"
RANDOM_STATE, N_CLUSTERS, N_INIT = 42, 3, 10

# 논문 Table 6 최종 확정 좌표 (클러스터 라벨 0/1/2 고정용 앵커)
PAPER_TABLE6_REF = {
    0: (126.922365, 37.546467),
    1: (127.025865, 37.586967),
    2: (127.084365, 37.510467),
}
PAPER_Q95 = {0: 2380, 1: 1946, 2: 3145}   # 본문 Table 10 값


def find_file(patterns):
    if isinstance(patterns, str):
        patterns = [patterns]
    for d in (DATA_DIR, OUT_DIR, ROOT_DIR):
        for pat in patterns:
            m = glob.glob(os.path.join(d, pat))
            if m:
                return m[0]
    return None


def read_csv_robust(path):
    for enc in ["utf-8", "utf-8-sig", "cp949"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise RuntimeError(f"'{path}' 파일을 읽지 못했습니다.")


def fix_cluster_labels(km, ref_coords, n_clusters):
    centroids = km.cluster_centers_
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
# 1. 로드 + 날짜 집계 (본문 4.2절 1단계)
# =====================================================================
path = find_file(["*Q95_UPDATED*.csv", "*WITH_Q95*.csv"])
if path is None:
    sys.exit("❌ Q95 포함 CSV를 찾지 못했습니다. DATA_DIR 경로를 확인하세요.")
print(f"[로드] {os.path.basename(path)}")

df = read_csv_robust(path)
df.columns = [c.strip() for c in df.columns]
release_col = [c for c in df.columns if "출고건수" in c and "Q95" not in c][0]
print(f"  원본: {len(df):,}행, {df[NAME_COL].nunique()}개 병원")

daily = df.groupby([NAME_COL, DATE_COL], as_index=False).agg(
    **{release_col: (release_col, "sum"),
       LON_COL: (LON_COL, "first"),
       LAT_COL: (LAT_COL, "first")}
)
print(f"  날짜 집계 후: {len(daily):,}행 (중복 {len(df) - len(daily)}행 합산됨)\n")


# =====================================================================
# 2. 다섯 지표 계산 (2단계 분위수 + 3단계 올림)
# =====================================================================
metric_funcs = {
    "Mean":   lambda s: np.ceil(s.mean()),
    "Median": lambda s: np.ceil(s.median()),
    "Q90":    lambda s: np.ceil(s.quantile(0.90)),
    "Q95":    lambda s: np.ceil(s.quantile(0.95)),
    "Q99":    lambda s: np.ceil(s.quantile(0.99)),
}
grp = daily.groupby(NAME_COL)[release_col]
demand = grp.agg(list(metric_funcs.values()))
demand.columns = list(metric_funcs.keys())
demand = demand.reset_index()

meta = (
    daily.groupby(NAME_COL)
    .agg(**{LON_COL: (LON_COL, "first"), LAT_COL: (LAT_COL, "first")})
    .reset_index()
)
hosp = meta.merge(demand, on=NAME_COL, how="left")


# =====================================================================
# 3. 클러스터 배정
# =====================================================================
km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT).fit(
    hosp[[LON_COL, LAT_COL]].values
)
hosp["Cluster"] = pd.Series(km.labels_).map(
    fix_cluster_labels(km, PAPER_TABLE6_REF, N_CLUSTERS)
).values
counts = hosp["Cluster"].value_counts().sort_index().to_dict()
print(f"[클러스터] 병원 수: {counts}  (논문: {{0: 121, 1: 100, 2: 145}})")
assert counts == {0: 121, 1: 100, 2: 145}, "❌ 클러스터 병원 수가 논문과 다릅니다."


# =====================================================================
# 4. 검증 — Q95 열이 본문 Table 10과 일치하는가
# =====================================================================
print("\n" + "=" * 62)
print("검증: Q95 열이 본문 Table 10과 일치하는가")
print("=" * 62)
ok = True
for cl in sorted(hosp["Cluster"].unique()):
    got = int(hosp.loc[hosp["Cluster"] == cl, "Q95"].sum())
    exp = PAPER_Q95[cl]
    mark = "✅" if got == exp else "❌"
    if got != exp:
        ok = False
    print(f"  Cluster {cl}: 계산 {got:,}  /  논문 {exp:,}   {mark}")

if not ok:
    print("\n  ❌ 불일치. 이 결과를 논문에 반영하지 마세요.")
    print("     원인 후보: 원자료 파일이 다름 / 병원 목록이 다름 / 클러스터 앵커 좌표")
    sys.exit(1)
print("\n  ✅ 일치 — 아래 표를 그대로 논문에 반영해도 됩니다.")


# =====================================================================
# 5. 붙여넣기용 Table B1
# =====================================================================
rows = []
for cl in sorted(hosp["Cluster"].unique()):
    g = hosp[hosp["Cluster"] == cl]
    row = {"Cluster": cl, "Hospitals": len(g)}
    for m in metric_funcs:
        row[m] = f"{int(g[m].sum()):,} / {g[m].mean():.2f}"
    rows.append(row)
tableB1 = pd.DataFrame(rows)

print("\n" + "=" * 62)
print("Table B1. Cluster-Level Demand by Metric  (논문 붙여넣기용)")
print("=" * 62)
header = f"{'Cluster':<8}{'Hospitals':<11}" + "".join(f"{m + ' (total/avg)':<22}" for m in metric_funcs)
print(header)
for _, r in tableB1.iterrows():
    line = f"{r['Cluster']:<8}{r['Hospitals']:<11}"
    line += "".join(f"{r[m]:<22}" for m in metric_funcs)
    print(line)

tableB1.to_csv(os.path.join(OUT_DIR, "table_B1_recomputed.csv"),
               index=False, encoding="utf-8-sig")
print(f"\n[저장] {os.path.join(OUT_DIR, 'table_B1_recomputed.csv')}")
print("\n※ Table B3(기단 규모)는 후보지 재선정이 필요하므로 08번을 돌려야 합니다.")
print("  08번 수정: (1) 2단계 위에 날짜 집계 추가, (2) metric_funcs 다섯 개를 np.ceil로 감싸기")
