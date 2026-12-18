# -*- coding: utf-8 -*-
"""
10_q95_mismatch_detail.py
=====================================================================
[목적]
09번 진단에서 남은 마지막 미스터리 두 개를 붙여서 해결한다.

  (1) 병원-날짜 중복행 88건이 어느 병원에 몰려 있는가
  (2) 'quantile(linear)+ceil' 규칙으로도 저장된 Q95를 재현하지 못한
      3개 병원(363/366 일치)이 정확히 어디이고, 왜 어긋나는가

가설: 원래 Q95_출고건수 컬럼은 "중복 제거된" 일별 데이터로 계산됐는데,
      현재 CSV에는 중복행 88건이 남아 있어서 재계산 시 분위수 분포가
      달라진다. 그렇다면 중복을 제거하고 ceil을 적용하면 366/366이
      완전히 일치해야 한다.

[실행]
  py 10_q95_mismatch_detail.py

[출력]
  콘솔 로그 + outputs/q95_mismatch_detail.csv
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
PAPER_TABLE6_REF = {
    0: (126.922365, 37.546467),
    1: (127.025865, 37.586967),
    2: (127.084365, 37.510467),
}
PAPER_TABLE10 = {0: 2380, 1: 1946, 2: 3145}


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
# 1. 로드
# =====================================================================
path = find_file(["*Q95_UPDATED*.csv", "*WITH_Q95*.csv"])
df = read_csv_robust(path)
df.columns = [c.strip() for c in df.columns]
q95_col = [c for c in df.columns if "Q95" in c][0]
release_col = [c for c in df.columns if "출고건수" in c and "Q95" not in c][0]
print(f"[로드] {os.path.basename(path)}  ({len(df):,}행, {df[NAME_COL].nunique()}개 병원)\n")

stored = df.groupby(NAME_COL)[q95_col].first()


# =====================================================================
# 2. 중복행 88건의 정체
# =====================================================================
print("=" * 70)
print("2. 병원-날짜 중복행 분석")
print("=" * 70)

dup_mask = df.duplicated(subset=[NAME_COL, DATE_COL], keep=False)
dup_rows = df[dup_mask]
print(f"  중복에 관여한 행: {len(dup_rows)}행 (드롭 대상 {df.duplicated(subset=[NAME_COL, DATE_COL]).sum()}행)")
print(f"  중복이 발생한 병원 수: {dup_rows[NAME_COL].nunique()}개\n")

dup_by_hosp = (
    dup_rows.groupby(NAME_COL)
    .agg(중복관여행수=(DATE_COL, "size"), 중복날짜수=(DATE_COL, "nunique"))
    .sort_values("중복관여행수", ascending=False)
)
print(dup_by_hosp.to_string())

# 완전 동일행인지, 출고건수만 다른지 확인 (완전 동일 = 단순 중복, 다르면 실제 분할 출고일 수 있음)
exact_dup = df.duplicated(keep=False) & dup_mask
print(f"\n  모든 컬럼이 완전히 같은 중복행: {int(exact_dup.sum())}행")
print(f"  같은 병원-날짜인데 출고건수가 다른 행: {int(dup_mask.sum() - exact_dup.sum())}행")
print("    → 후자가 많으면 '단순 중복'이 아니라 '하루 여러 건 출고'라는 뜻이므로,")
print("      제거가 아니라 합산(sum)이 맞는 처리일 수 있음. 아래 3단계에서 둘 다 검증함.\n")


# =====================================================================
# 3. 세 가지 전처리 시나리오로 Q95 재계산 → 저장컬럼 재현율 비교
# =====================================================================
print("=" * 70)
print("3. 전처리 방식별 재현율 (목표: 366/366 일치)")
print("=" * 70)

scenarios = {}

# (A) 현재 상태 그대로 (09번과 동일)
scenarios["A. 원본 그대로 + ceil"] = np.ceil(
    df.groupby(NAME_COL)[release_col].quantile(0.95)
)

# (B) 병원-날짜 중복 제거 (첫 행만 유지) 후 ceil
df_dedup = df.drop_duplicates(subset=[NAME_COL, DATE_COL], keep="first")
scenarios["B. 중복행 제거 + ceil"] = np.ceil(
    df_dedup.groupby(NAME_COL)[release_col].quantile(0.95)
)

# (C) 병원-날짜별 출고건수 합산 후 ceil (하루 여러 건 출고를 하루치로 합침)
df_sum = df.groupby([NAME_COL, DATE_COL], as_index=False)[release_col].sum()
scenarios["C. 병원-날짜 합산 + ceil"] = np.ceil(
    df_sum.groupby(NAME_COL)[release_col].quantile(0.95)
)

rows = []
for name, s in scenarios.items():
    s = pd.Series(s).reindex(stored.index)
    exact = int((s - stored).abs().lt(1e-9).sum())
    rows.append({
        "전처리 시나리오": name,
        "일치 병원수": f"{exact}/{len(stored)}",
        "일치율(%)": round(exact / len(stored) * 100, 1),
        "전체합계": round(float(s.sum()), 1),
        "저장컬럼과의 차": round(float(s.sum() - stored.sum()), 1),
    })
res = pd.DataFrame(rows)
print(res.to_string(index=False))
print(f"\n  [기준] 저장된 Q95 컬럼 합계: {stored.sum():,.0f}  (논문 Table 10 합계 = 7,471)")


# =====================================================================
# 4. 어떤 시나리오에서도 안 맞는 병원 상세
# =====================================================================
print("\n" + "=" * 70)
print("4. 불일치 병원 상세")
print("=" * 70)

detail = pd.DataFrame({"저장된_Q95": stored})
for name, s in scenarios.items():
    detail[name] = pd.Series(s).reindex(stored.index)
detail["출고일수"] = df.groupby(NAME_COL)[release_col].size()
detail["중복관여행수"] = dup_by_hosp["중복관여행수"].reindex(stored.index).fillna(0).astype(int)

mismatch_any = detail[
    ~np.isclose(detail["저장된_Q95"], detail[list(scenarios.keys())[0]])
    | ~np.isclose(detail["저장된_Q95"], detail[list(scenarios.keys())[1]])
    | ~np.isclose(detail["저장된_Q95"], detail[list(scenarios.keys())[2]])
]
if len(mismatch_any) == 0:
    print("  ✅ 세 시나리오 모두에서 전 병원 일치")
else:
    print(f"  하나 이상의 시나리오에서 어긋난 병원: {len(mismatch_any)}개\n")
    print(mismatch_any.sort_values("저장된_Q95", ascending=False).to_string())

detail.to_csv(os.path.join(OUT_DIR, "q95_mismatch_detail.csv"), encoding="utf-8-sig")


# =====================================================================
# 5. 최적 시나리오 기준 클러스터 합계 → 논문 Table 10 재현 여부
# =====================================================================
print("\n" + "=" * 70)
print("5. 클러스터 합계 재현 확인")
print("=" * 70)

hosp = (
    df.groupby(NAME_COL)
    .agg(**{LON_COL: (LON_COL, "first"), LAT_COL: (LAT_COL, "first")})
    .reset_index()
)
km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT).fit(
    hosp[[LON_COL, LAT_COL]].values
)
hosp["Cluster"] = pd.Series(km.labels_).map(
    fix_cluster_labels(km, PAPER_TABLE6_REF, N_CLUSTERS)
).values
hosp["stored"] = hosp[NAME_COL].map(stored)
for name, s in scenarios.items():
    hosp[name] = hosp[NAME_COL].map(pd.Series(s))

out = []
for cl in sorted(hosp["Cluster"].unique()):
    g = hosp[hosp["Cluster"] == cl]
    row = {"Cluster": cl, "병원수": len(g), "논문_Table10": PAPER_TABLE10[cl],
           "저장컬럼": int(g["stored"].sum())}
    for name in scenarios:
        row[name] = round(float(g[name].sum()), 1)
    out.append(row)
print(pd.DataFrame(out).to_string(index=False))
print("\n  → 논문 Table 10과 완전히 같은 열이 있으면, 그 전처리를 08번에 적용하면 끝.")
print(f"\n[저장] {os.path.join(OUT_DIR, 'q95_mismatch_detail.csv')}")
