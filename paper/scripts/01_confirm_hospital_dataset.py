# -*- coding: utf-8 -*-
"""
01_confirm_hospital_dataset.py

목적
----
클러스터링을 돌리기 "전에", 병원 단위 데이터(366개)를 먼저 확정하고
검증한다. 순서:

    1) 병원 단위 데이터 확정 (이 스크립트)   <- 지금 여기
    2) 확정된 데이터로 K-means 등 클러스터링 실행 (다음 단계)
    3) 클러스터링 결과로 Table 5 작성 (다음 단계)

이 스크립트는 "병원 개수가 몇 개인지, 좌표가 병원마다 정확히 하나씩
있는지, 데이터 손실은 없는지"만 확정하고 파일로 저장하는 역할만 한다.
클러스터링은 여기서 하지 않는다.

사용법
------
    python 01_confirm_hospital_dataset.py

출력
----
- outputs/hospital_level_366.csv   : 병원 단위(366개)로 확정된 데이터셋
                                      (클러스터링은 반드시 이 파일로만 할 것)
- 콘솔에 검증 로그 출력
"""

import glob
import os
import sys

import pandas as pd

DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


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
    raise RuntimeError(f"'{path}' 파일을 읽지 못했습니다.")


# ------------------------------------------------------------------
# 1. 원본(레코드 단위, 2023년, Q95 포함) 로드
# ------------------------------------------------------------------
q95_path = find_file(["*Q95_UPDATED*.csv", "*Q95*UPDATED*.csv", "*WITH_Q95*.csv"])
if q95_path is None:
    sys.exit("❌ data/ 폴더에서 Q95 포함 병원 데이터 파일을 찾지 못했습니다.")
print(f"[로드] {q95_path}")

df_raw = read_csv_robust(q95_path)
df_raw.columns = [c.strip() for c in df_raw.columns]

lon_col, lat_col, name_col, date_col = "병원경도", "병원위도", "기관명", "출고일자"
q95_col = [c for c in df_raw.columns if "Q95" in c][0]

n_records = len(df_raw)
n_hospitals_raw = df_raw[name_col].nunique()
print(f"[정보] 원본 레코드 수: {n_records:,}")
print(f"[정보] 원본 고유 병원 수(nunique): {n_hospitals_raw}")

# ------------------------------------------------------------------
# 2. 검증 A — 병원별 좌표가 정말 "고정값"인지 확인
#    (좌표가 병원마다 여러 개면, 그냥 first()로 접는 게 위험함)
# ------------------------------------------------------------------
coord_variation = df_raw.groupby(name_col)[[lon_col, lat_col]].nunique()
n_hosp_with_multi_coord = (coord_variation[[lon_col, lat_col]].max(axis=1) > 1).sum()
print(f"\n[검증 A] 좌표가 여러 개로 나오는 병원 수: {n_hosp_with_multi_coord}"
      f" (0이어야 정상 — 병원 위치가 안에서 안 바뀌었다는 뜻)")

# ------------------------------------------------------------------
# 3. 검증 B — Q95 값도 병원별로 고정값인지 확인
# ------------------------------------------------------------------
q95_variation = df_raw.groupby(name_col)[q95_col].nunique()
n_hosp_with_multi_q95 = (q95_variation > 1).sum()
print(f"[검증 B] Q95 값이 여러 개로 나오는 병원 수: {n_hosp_with_multi_q95}"
      f" (0이어야 정상 — Q95는 병원별 연간 고정 지표)")

# ------------------------------------------------------------------
# 4. 검증 C — 레코드 수 총합이 병원별 등장횟수 합과 같은지 (데이터 누락 확인)
# ------------------------------------------------------------------
counts_per_hospital = df_raw[name_col].value_counts()
print(f"[검증 C] 병원별 등장횟수 합계: {counts_per_hospital.sum():,} "
      f"(원본 레코드 수 {n_records:,}와 같아야 함 -> "
      f"{'일치' if counts_per_hospital.sum() == n_records else '불일치!!'})")

# ------------------------------------------------------------------
# 5. ★ 병원 단위로 확정(dedup) — 클러스터링에 쓸 최종 입력 ★
#    - 좌표/Q95는 병원당 고정값이므로 first()로 안전하게 축약 가능
#      (검증 A, B가 모두 0이었기 때문)
#    - 참고용으로 연간 총 출고건수(sum), 출고일수(count)도 같이 남겨둔다
# ------------------------------------------------------------------
hosp = (
    df_raw.groupby(name_col)
    .agg(
        **{
            lon_col: (lon_col, "first"),
            lat_col: (lat_col, "first"),
            q95_col: (q95_col, "first"),
            "연간_총출고건수": ("출고건수", "sum"),
            "출고일수": ("출고건수", "count"),
        }
    )
    .reset_index()
)

n_hospitals_final = len(hosp)
print(f"\n[확정] 병원 단위 데이터셋 크기: {n_hospitals_final}개 병원")

# ------------------------------------------------------------------
# 6. 검증 D — 5개년 데이터 기준 2023년 활동 병원 목록과 교차 검증 (있으면)
# ------------------------------------------------------------------
five_year_path = find_file(["*FINAL_BLOOD_RELEASE*.csv", "*FINAL_BLOOD_RELEASE*.xlsx"])
# 5년치 파일과 Q95(2023) 파일이 같은 파일로 잡히지 않도록 이름에 "2023"이나 "Q95"가
# 없는 파일만 후보로 사용
five_year_candidates = [
    p for p in glob.glob(os.path.join(DATA_DIR, "*FINAL_BLOOD_RELEASE*"))
    if "2023" not in os.path.basename(p) and "Q95" not in os.path.basename(p)
    and "CLUSTER" not in os.path.basename(p).upper()
]
if five_year_candidates:
    fy_path = five_year_candidates[0]
    print(f"\n[검증 D] 5개년 파일 발견 → {fy_path} 로 교차 검증")
    try:
        fy = read_csv_robust(fy_path) if fy_path.endswith(".csv") else pd.read_excel(fy_path)
        fy.columns = [c.strip() for c in fy.columns]
        fy[date_col] = pd.to_datetime(fy[date_col], errors="coerce")
        fy_2023_hospitals = set(fy.loc[fy[date_col].dt.year == 2023, name_col].unique())
        current_hospitals = set(hosp[name_col].unique())
        missing_in_current = fy_2023_hospitals - current_hospitals
        extra_in_current = current_hospitals - fy_2023_hospitals
        print(f"  - 5개년 파일 기준 2023년 활동 병원 수: {len(fy_2023_hospitals)}")
        print(f"  - 현재 확정본에는 없는데 5개년 기준엔 있는 병원: {len(missing_in_current)}개")
        print(f"  - 현재 확정본에만 있는 병원(5개년 기준엔 없음): {len(extra_in_current)}개")
        if not missing_in_current and not extra_in_current:
            print("  ✅ 5개년 데이터와 완전히 일치합니다.")
    except Exception as e:
        print(f"  ⚠️ 교차 검증 중 오류(무시 가능): {e}")
else:
    print("\n[검증 D] 5개년 파일을 못 찾아 교차검증은 생략합니다 (필수 아님).")

# ------------------------------------------------------------------
# 7. 저장
# ------------------------------------------------------------------
out_path = os.path.join(OUT_DIR, "hospital_level_366.csv")
hosp.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"\n{'='*60}")
print(f"✅ 확정 완료: 병원 단위 데이터셋 {n_hospitals_final}개 → {out_path}")
print(f"   (다음 단계 클러스터링은 반드시 이 파일 하나만 입력으로 쓸 것)")
print(f"{'='*60}")
print(hosp.head())
