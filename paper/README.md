Paper revision code
===================

Scripts used to rebuild and verify every table of the APJIS paper during review (2026). Each script states at the top what it fixes or checks. Run them from this folder:

    pip install -r requirements.txt
    python scripts/01_confirm_hospital_dataset.py

| Script | What it does | Paper |
| --- | --- | --- |
| `00_fix_table5_hospital_count.py` | Table 5 counted daily records instead of hospitals; deduplicate to hospital level | Table 5 |
| `01_confirm_hospital_dataset.py` | Fix the hospital-level dataset (366 hospitals, one coordinate each) before any clustering | Section 4.2 |
| `03_compare_clustering_models.py` | Compare clustering methods on the 366 hospitals | Section 5.6 |
| `04_k3_justification_viz.py` | Elbow, silhouette and dendrogram for the choice of k | Section 5.6 |
| `05_bootstrap_silhouette.py` | Bootstrap confidence intervals of the silhouette score for k = 2 to 10 | Section 5.6 |
| `refind_optimal_location3.py` | Station per cluster from the masked candidate grid (Han River and city boundary) | Tables 5, 6 |
| `06_hybrid_fleet_sizing.py` | Fleet size per scenario, plus the demand-tiered mixed fleet test | Tables 12, 12a |
| `07_existing_vs_optimal_distance.py` | Existing blood centres against optimal stations, with the two distance bugs fixed | Tables 14, 15 |
| `08_q95_sensitivity_analysis.py` | Mean, median, Q90, Q95, Q99: station shift and fleet size | Appendix B |
| `09_q95_source_diagnosis.py` | Trace which rule produced the stored Q95 column | Appendix B |
| `10_q95_mismatch_detail.py` | Locate the duplicated rows and the 3 unmatched hospitals | Appendix B |
| `11_tableB1_recompute.py` | Recompute Table B1 with the same aggregation as the main text | Table B1 |

`outputs/` holds the aggregate tables and figures the scripts produced. Hospital-level outputs are not included.

Data
----

The blood release records (937,409 rows, 2020 to 2024) were obtained from the Korean Red Cross through a public information disclosure request, and hospital coordinates from the national hospital registry. They are not redistributed here. Place them in `data/` with the file names the scripts search for (`*BLOOD_RELEASE_2023_WITH_Q95*.csv`, `hospital_information*.csv`).

`data/CANDIDATED_RESULTS_OPTIMIZED.csv` is included: the 4,131 grid points with their KDE value and the MCLP and masking result, which contains no hospital data.
