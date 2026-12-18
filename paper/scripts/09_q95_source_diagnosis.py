# -*- coding: utf-8 -*-
"""
09_q95_source_diagnosis.py
=====================================================================
[목적]
본문 표(Table 5 / 10 / 12 / 14 / 15)와 Appendix B Table B1의 Q95 합계가
서로 다른 원인을 확정한다.

  본문 계열(01/06/07): CSV에 저장된 'Q95_출고건수' 컬럼을 first()로 그대로 사용
                       -> 클러스터 합계 2,380 / 1,946 / 3,145
  부록 계열(08)      : 원자료 '출고건수'에서 quantile(0.95) 재계산 (pandas 기본 linear)
                       -> 클러스터 합계 2,358.6 / 1,922.3 / 3,115.2

이 스크립트는 "저장된 Q95 컬럼이 어떤 계산 규칙으로 만들어졌는지"를
후보 규칙들을 전부 대입해 역추적하고, 클러스터별 합계를 논문 값과
직접 대조한다. 데이터/코드는 전혀 수정하지 않는 읽기 전용 진단이다.

[실행]
  py 09_q95_source_diagnosis.py

[출력]
  콘솔 진단 로그 + outputs/q95_source_diagnosis.csv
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

# ---------------------------------------------------------------------
# 경로 / 상수 (06·07·08과 동일하게 맞춤)
# ---------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LON_COL, LAT_COL, NAME_COL, DATE_COL = "병원경도", "병원위도", "기관명", "출고일자"
RANDOM_STATE, N_CLUSTERS, N_INIT = 42, 3, 10

# 논문 Table 6 최종 확정 좌표 (08과 동일한 최신값 — 07/06의 구버전 앵커 아님)
PAPER_TABLE6_REF = {
    0: (126.922365, 37.546467),
    1: (127.025865, 37.586967),
    2: (127.084365, 37.510467),
}

# 논문에 실린 값 (대조용)
PAPER_MAIN_TOTALS = {0: 2380.0, 1: 1946.0, 2: 3145.0}      # Table 10 (본문)
PAPER_B1_TOTALS = {0: 2358.6, 1: 1922.3, 2: 3115.2}        # Table B1 (부록)


def find_file(patterns, search_dirs=(DATA_DIR, OUT_DIR, ROOT_DIR)):
    if isinstance(patterns, str):
        patterns = [patterns]
    for d in search_dirs:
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
# 1. 데이터 로드
# =====================================================================
path = find_file(["*Q95_UPDATED*.csv", "*WITH_Q95*.csv"])
if path is None:
    sys.exit("❌ Q95 포함 CSV를 찾지 못했습니다. DATA_DIR 경로를 확인하세요.")
print(f"[로드] {path}")

df = read_csv_robust(path)
df.columns = [c.strip() for c in df.columns]

q95_col = [c for c in df.columns if "Q95" in c][0]
release_col = [c for c in df.columns if "출고건수" in c and "Q95" not in c][0]
print(f"  저장된 Q95 컬럼 : '{q95_col}'")
print(f"  일별 출고 컬럼  : '{release_col}'")
print(f"  레코드 수       : {len(df):,},  고유 병원 수: {df[NAME_COL].nunique()}\n")


# =====================================================================
# 2. 사전 점검 — 재계산 결과를 신뢰할 수 있는 조건인지
# =====================================================================
print("=" * 70)
print("2. 사전 점검")
print("=" * 70)

# (a) 병원-날짜 중복행이 있으면 quantile 재계산 자체가 왜곡됨
if DATE_COL in df.columns:
    n_dup = df.duplicated(subset=[NAME_COL, DATE_COL]).sum()
    print(f"  (a) 병원-날짜 중복행: {n_dup}건  "
          f"{'✅ 정상' if n_dup == 0 else '⚠️ 중복 존재 → 재계산 Q95가 왜곡될 수 있음'}")
    years = pd.to_datetime(df[DATE_COL], errors='coerce').dt.year.value_counts().sort_index()
    print(f"  (b) 연도 분포: {years.to_dict()}  "
          f"{'✅ 2023 단일' if len(years) == 1 else '⚠️ 2023 외 연도 포함 → 재계산 범위 확인 필요'}")
else:
    print(f"  (a,b) '{DATE_COL}' 컬럼 없음 → 중복/연도 점검 생략")

# (c) 저장된 Q95가 병원별 고정값인지 (first() 축약의 전제)
n_multi = (df.groupby(NAME_COL)[q95_col].nunique() > 1).sum()
print(f"  (c) Q95가 병원별로 여러 값인 병원: {n_multi}개  "
      f"{'✅ 정상' if n_multi == 0 else '❌ first() 축약이 위험함'}")

# (d) 저장된 Q95가 전부 정수인지 (올림/반올림 정황)
stored = df.groupby(NAME_COL)[q95_col].first()
frac = (stored % 1 != 0).sum()
print(f"  (d) 저장된 Q95 중 소수값을 가진 병원: {frac}/{len(stored)}개  "
      f"{'→ 정수화(올림/반올림) 흔적 있음' if frac == 0 else '→ 소수 그대로 저장됨'}\n")


# =====================================================================
# 3. 후보 규칙 역추적 — 어떤 계산이 저장된 컬럼을 재현하는가
# =====================================================================
print("=" * 70)
print("3. 후보 규칙 역추적 (저장된 Q95 컬럼을 정확히 재현하는 규칙 찾기)")
print("=" * 70)

grp = df.groupby(NAME_COL)[release_col]

candidates = {}
for method in ["linear", "lower", "higher", "nearest", "midpoint"]:
    try:
        candidates[f"quantile(0.95, {method})"] = grp.quantile(0.95, interpolation=method)
    except TypeError:  # pandas 2.x 호환
        candidates[f"quantile(0.95, {method})"] = grp.apply(
            lambda s, m=method: np.percentile(s.values, 95, method=m)
        )

lin = candidates["quantile(0.95, linear)"]
candidates["quantile(linear) + ceil"] = np.ceil(lin)
candidates["quantile(linear) + round"] = np.round(lin)
candidates["quantile(linear) + floor"] = np.floor(lin)

rows = []
for name, series in candidates.items():
    s = pd.Series(series).reindex(stored.index)
    exact = int((s - stored).abs().lt(1e-9).sum())
    rows.append({
        "규칙": name,
        "저장값과_완전일치_병원수": exact,
        "일치율(%)": round(exact / len(stored) * 100, 1),
        "전체합계": round(float(s.sum()), 1),
        "최대절대차": round(float((s - stored).abs().max()), 4),
    })

diag = pd.DataFrame(rows).sort_values("저장값과_완전일치_병원수", ascending=False)
print(diag.to_string(index=False))
print(f"\n  [참고] 저장된 Q95 컬럼 전체합계: {stored.sum():,.1f}")

winner = diag.iloc[0]
if winner["일치율(%)"] == 100.0:
    print(f"\n  ✅ 확정: 저장된 Q95는 '{winner['규칙']}' 규칙으로 생성됨")
else:
    print(f"\n  ⚠️ 100% 일치하는 규칙 없음 (최고 {winner['일치율(%)']}%: {winner['규칙']})")
    print(f"     → 병원 부분집합/날짜 범위 자체가 다를 가능성. 아래 4단계 결과와 함께 판단할 것.")


# =====================================================================
# 4. 클러스터별 합계를 논문 값과 직접 대조
# =====================================================================
print("\n" + "=" * 70)
print("4. 클러스터별 합계 대조 (논문 Table 10 vs Table B1)")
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
print(f"  클러스터별 병원 수: {hosp['Cluster'].value_counts().sort_index().to_dict()}  "
      f"(논문: {{0: 121, 1: 100, 2: 145}})\n")

hosp["stored"] = hosp[NAME_COL].map(stored)
for name, series in candidates.items():
    hosp[name] = hosp[NAME_COL].map(pd.Series(series))

cmp_rows = []
for cl in sorted(hosp["Cluster"].unique()):
    g = hosp[hosp["Cluster"] == cl]
    row = {
        "Cluster": cl,
        "병원수": len(g),
        "저장컬럼(본문계열)": round(g["stored"].sum(), 1),
        "논문_Table10": PAPER_MAIN_TOTALS.get(cl),
        "재계산_linear(부록계열)": round(g["quantile(0.95, linear)"].sum(), 1),
        "논문_TableB1": PAPER_B1_TOTALS.get(cl),
    }
    row["본문_재현여부"] = "✅" if abs(row["저장컬럼(본문계열)"] - row["논문_Table10"]) < 1 else "❌"
    row["부록_재현여부"] = "✅" if abs(row["재계산_linear(부록계열)"] - row["논문_TableB1"]) < 1 else "❌"
    cmp_rows.append(row)

cmp_df = pd.DataFrame(cmp_rows)
print(cmp_df.to_string(index=False))

# =====================================================================
# 5. 통일했을 때 하류 표가 바뀌는지 (왕복횟수 변화 점검)
# =====================================================================
print("\n" + "=" * 70)
print("5. Q95 규칙을 통일하면 왕복횟수(Table 10/14/15)가 바뀌는가")
print("=" * 70)

for drone, P in [("Wingcopter 198", 7), ("DJI FlyCart30", 36)]:
    t_stored = np.ceil(hosp["stored"] / P).sum()
    t_linear = np.ceil(hosp["quantile(0.95, linear)"] / P).sum()
    n_changed = int((np.ceil(hosp["stored"] / P) != np.ceil(hosp["quantile(0.95, linear)"] / P)).sum())
    print(f"  {drone:<16} 저장컬럼 기준 {int(t_stored):>5}회 / 재계산 기준 {int(t_linear):>5}회  "
          f"(왕복횟수가 달라지는 병원 {n_changed}개)")

print("\n  → 왕복횟수가 동일하면 Table 14/15의 총거리·감소율(39.8%/34.0%)은 그대로 유지됨.")
print("    달라지면 07번 스크립트를 재실행해 Table 14/15를 갱신해야 함.")

# =====================================================================
# 6. 저장
# =====================================================================
out_path = os.path.join(OUT_DIR, "q95_source_diagnosis.csv")
diag.to_csv(out_path, index=False, encoding="utf-8-sig")
cmp_df.to_csv(os.path.join(OUT_DIR, "q95_cluster_total_comparison.csv"),
              index=False, encoding="utf-8-sig")
print(f"\n[저장] {out_path}")
print(f"[저장] {os.path.join(OUT_DIR, 'q95_cluster_total_comparison.csv')}")
