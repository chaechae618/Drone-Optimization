# -*- coding: utf-8 -*-
"""
05_bootstrap_silhouette.py

목적
----
"k=2만 통계적으로 두드러지고, k=3~10은 서로 통계적으로 구분되지 않는다"는
주장을 부트스트랩 신뢰구간으로 뒷받침한다.

방법
----
366개 병원을 복원추출(bootstrap resampling)로 B번 재표본하여, 매번 k=2~10
K-means를 다시 적합하고 Silhouette을 계산한다. 이렇게 하면 각 k에 대해
"단일 값"이 아니라 "값의 분포(신뢰구간)"를 얻을 수 있어서, k들 사이의
차이가 통계적으로 유의미한 차이인지 아니면 리샘플링 잡음 수준인지
판단할 수 있다.

해석 기준: 두 k의 95% 신뢰구간이 겹치면, 그 둘의 실루엣 점수 차이는
통계적으로 유의미하다고 보기 어렵다 (잡음 범위 안에 있다는 뜻).

입력
----
- outputs/hospital_level_366.csv

사용법
------
    python 05_bootstrap_silhouette.py

출력
----
- outputs/bootstrap_silhouette_scores.csv : k별 평균/표준편차/95% CI
- outputs/fig_bootstrap_silhouette.png    : 신뢰구간 오차막대 그래프
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUT_DIR = "outputs"
INPUT_PATH = os.path.join(OUT_DIR, "hospital_level_366.csv")
B = 200                      # 부트스트랩 반복 횟수
K_RANGE = list(range(2, 11))
SEED = 42

if not os.path.exists(INPUT_PATH):
    sys.exit(f"❌ {INPUT_PATH} 가 없습니다. 먼저 01_confirm_hospital_dataset.py 를 실행하세요.")

hosp = pd.read_csv(INPUT_PATH)
coords = hosp[["병원경도", "병원위도"]].values
n = len(coords)
print(f"[로드] {INPUT_PATH} ({n}개 병원)")
print(f"[설정] Bootstrap 반복 횟수 B={B}\n")

np.random.seed(SEED)
results = {k: [] for k in K_RANGE}

for b in range(B):
    idx = np.random.choice(n, size=n, replace=True)  # 복원추출 리샘플링
    sample = coords[idx]
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=b, n_init=5).fit(sample)
        try:
            sil = silhouette_score(sample, km.labels_)
            results[k].append(sil)
        except Exception:
            continue

rows = []
for k in K_RANGE:
    vals = np.array(results[k])
    mean, std = vals.mean(), vals.std()
    ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
    rows.append({"k": k, "mean": mean, "std": std, "ci_low": ci_low, "ci_high": ci_high})

score_df = pd.DataFrame(rows)
score_df.to_csv(os.path.join(OUT_DIR, "bootstrap_silhouette_scores.csv"), index=False)
print(score_df.round(4).to_string(index=False))

# k=2의 신뢰구간과 k=3~10 각각의 신뢰구간이 겹치는지 확인
k2_low, k2_high = score_df.loc[score_df.k == 2, ["ci_low", "ci_high"]].values[0]
print(f"\nk=2 신뢰구간: [{k2_low:.4f}, {k2_high:.4f}]")
overlap_with_k2 = []
for k in K_RANGE:
    if k == 2:
        continue
    lo, hi = score_df.loc[score_df.k == k, ["ci_low", "ci_high"]].values[0]
    overlaps = not (hi < k2_low or lo > k2_high)
    overlap_with_k2.append((k, overlaps))
    print(f"  k={k} 신뢰구간 [{lo:.4f}, {hi:.4f}]  →  k=2와 겹침: {overlaps}")

# k=3의 신뢰구간과 k=4~10 각각이 겹치는지 확인
k3_low, k3_high = score_df.loc[score_df.k == 3, ["ci_low", "ci_high"]].values[0]
print(f"\nk=3 신뢰구간: [{k3_low:.4f}, {k3_high:.4f}]")
for k in K_RANGE:
    if k in (2, 3):
        continue
    lo, hi = score_df.loc[score_df.k == k, ["ci_low", "ci_high"]].values[0]
    overlaps = not (hi < k3_low or lo > k3_high)
    print(f"  k={k} 신뢰구간 [{lo:.4f}, {hi:.4f}]  →  k=3과 겹침: {overlaps}")

# 시각화
means = score_df["mean"].tolist()
ci_low_list = score_df["ci_low"].tolist()
ci_high_list = score_df["ci_high"].tolist()
err_low = [m - l for m, l in zip(means, ci_low_list)]
err_high = [h - m for m, h in zip(means, ci_high_list)]
colors = ["gray" if k == 2 else ("red" if k == 3 else "steelblue") for k in K_RANGE]

plt.figure(figsize=(10, 6))
plt.errorbar(K_RANGE, means, yerr=[err_low, err_high], fmt="none",
             ecolor="black", capsize=5, zorder=1)
plt.scatter(K_RANGE, means, c=colors, s=110, zorder=5, edgecolors="black")
plt.axhspan(min(ci_low_list[1:]), max(ci_high_list[1:]), alpha=0.08, color="blue")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score (bootstrap mean ± 95% CI)")
plt.title(f"Bootstrap Silhouette Score by k (B={B} resamples)\n"
          f"gray=k2, red=k3(adopted), blue=others")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_bootstrap_silhouette.png"), dpi=150)
plt.close()
print(f"\n[저장] {OUT_DIR}/fig_bootstrap_silhouette.png")
print(f"[저장] {OUT_DIR}/bootstrap_silhouette_scores.csv")
