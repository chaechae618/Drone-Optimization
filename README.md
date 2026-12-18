<div align="center">

# 🚁 Drone Blood Delivery for Seoul

### Where to put drone stations for emergency blood, and how many drones it takes on the busiest day

<img src="https://img.shields.io/badge/Paper-APJIS%202026-1D4ED8?style=for-the-badge" alt="Paper APJIS 2026"> <img src="https://img.shields.io/badge/Award-Council%20President-F59E0B?style=for-the-badge" alt="Award Council President"> <img src="https://img.shields.io/badge/Optimisation-KDE%2C%20MCLP%2C%20K--means-059669?style=for-the-badge" alt="Optimisation KDE, MCLP, K-means"> <img src="https://img.shields.io/badge/Python-PuLP-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python PuLP">

[Paper](https://doi.org/10.14329/apjis.2026.36.4.826) &nbsp;|&nbsp; [Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| All of Seoul's blood reaches hospitals by road from three centres, some hospitals 13.73 km away, while demand spikes without warning | A pipeline from 937,409 real release records to peak demand, station placement and fleet size, checked by drone simulation | Delivery distance **-39.8 %** (Wingcopter 198) and **-34.0 %** (DJI FlyCart30)<br>All **366** hospitals in range<br>**15** or **9** drones cover peak days<br>📄 First-author APJIS paper |

| | |
| --- | --- |
| Paper | Lee, C., Lee, C., Jung, H., You, J., Chang, H., Kim, H. L. (2026). *Designing a Decision Support System for Drone-Based Emergency Blood Delivery: A Data-Driven Optimization Framework for Station Placement and Fleet Sizing in Seoul.* Asia Pacific Journal of Information Systems, 36(4), 826–854. [doi:10.14329/apjis.2026.36.4.826](https://doi.org/10.14329/apjis.2026.36.4.826) |
| Context | 2024 CO-Data Station data science competition, team Mustang Spinach (5 students), June to December 2024, then revision into the APJIS paper (accepted September 5, 2026) |
| My role | First author. Data processing and demand modelling, optimisation modelling, drone simulation and fleet sizing, and the full re-verification of every table during review |
| Award | 2024 CO-Data Station, Council President's Award (7th overall) |
| Stack | Python, pandas, SciPy (KDE), PuLP and CBC (MCLP), scikit-learn (K-means), GeoPandas, haversine |

## 📌 Overview

Where should drone stations for emergency blood delivery go in Seoul, and how many drones does each need? This project answers both from five years of real blood release records (937,409 rows from the Korean Red Cross) and 366 Seoul hospitals. Candidate sites come from demand density (KDE) and coverage optimisation (MCLP), hospitals are split into three service regions (K-means), and each region gets the station that minimises peak-demand-weighted distance. Two commercial drones are then simulated with their real range, speed, payload, loading and charging times.

Compared with the three existing blood centres, the optimised stations cut total delivery distance by **39.8 % for the Wingcopter 198 and 34.0 % for the DJI FlyCart30**. All 366 hospitals are within the Wingcopter's range, and **15 Wingcopter 198 or 9 DJI FlyCart30 drones** cover peak daily demand with loading and charging included. The work started as a data science competition entry and became a first-author journal paper.

## 💡 Why this exists

> 🩸 *A trauma patient needs platelets now. The units exist, 10 km away, behind an hour of Seoul traffic.*

Blood is perishable (platelets last seven days), hospital demand spikes without warning, and every unit in Seoul travels by road from three regional blood centres. Drones skip the road, but only if the stations are in the right place and there are enough drones for the worst day.

Two facts from five years of Korean Red Cross data shaped everything:

1. **Demand is extremely skewed.** The mean is 42 packs a day per hospital, the median 5, the maximum 927. Plan for the average and the big hospitals run dry exactly when it matters.
2. **The existing centres were not placed for drones.** A 13.73 km trip is fine for a van and decisive for a battery.

**The question:** if stations were placed for real peak demand and real drone limits, how much shorter would deliveries be, and how many drones would it take?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    A[("🗃️ 937,409 release records<br/>2020 to 2024")]:::store --> B["🏥 366 hospitals<br/>2023 baseline"]:::input
    B --> C["📈 Q95 daily demand<br/>plan for the bad day"]:::rule
    C --> D["🔥 KDE heat map<br/>4,131 grid points"]:::ai
    D --> E["📍 MCLP coverage<br/>4,038 candidate sites"]:::rule
    C --> F["🧩 K-means<br/>3 service regions"]:::ai
    E & F --> G["🏗️ One station per region<br/>min demand x distance"]:::rule
    G --> H["🚁 Flight simulation<br/>Wingcopter 198, DJI FlyCart30"]:::hw
    H --> I["📊 Coverage, distance, fleet size"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

1. **Demand.** Records are aggregated per hospital and date, the 95th percentile of each hospital's daily series is taken, and the result is rounded up to whole packs.
2. **Candidates.** Seoul is covered with a 0.0045° grid (4,131 points). A demand-weighted Gaussian KDE scores each point, and an MCLP selects grid points that cover hospitals within 0.02°. Points with negligible demand, inside the Han River buffer or outside the city are removed, leaving 4,038 candidates.
3. **Regions.** K-means splits the 366 hospitals into Western Seoul (121), Northeastern Seoul (100) and Gangnam/Songpa (145).
4. **Stations.** In each region the candidate minimising the sum of Q95 times distance to its hospitals is chosen.
5. **Fleet.** Each hospital needs `ceil(Q95 / packs per trip)` round trips a day. Flight time, 10 minutes of loading per hospital and charging at 50 % of flight time are summed per region against a 24-hour budget to get the minimum fleet.

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
| --- | --- | --- |
| Hospital demand = 95th percentile of daily releases (Q95) | Mean daily demand | The mean understates peaks at large hospitals and overstates small ones. Q95 is the level a network must handle on a routine bad day |
| 2023 as the baseline year | All five years pooled | 2020 to 2022 were distorted by COVID-19 and 2024 by medical strikes at major hospitals. 2023 is the only clean year |
| Three-stage location: KDE and MCLP for candidates, K-means for regions, demand-weighted distance for the final site | Solve one large facility-location model | Each stage answers one question (where is demand, how to split service, which point serves a region best) and can be checked on its own |
| k = 3 regions | The k with the best silhouette score | Bootstrap intervals show k = 3 is statistically indistinguishable from k = 4 to 10, and it matches the three existing centres, so the comparison is like for like |
| Simulate two real drones with published specs | One generic drone | Range and payload trade off: the Wingcopter 198 flies 75 km with 7 packs, the DJI FlyCart30 16 km with 36 packs. The answer depends on that trade |
| Four operating scenarios (with and without loading and charging time) | One idealised scenario | Ignoring loading and charging gives 5 drones; including them gives 9 to 15. The gap is the operational reality |
| Read the DJI 16 km range conservatively as round trip | Take 16 km as one-way | The manufacturer does not say which. Overstating range in a medical plan is the worse error |

## 🚀 Quick start

    cd paper
    pip install -r requirements.txt
    python scripts/01_confirm_hospital_dataset.py
    python scripts/refind_optimal_location3.py
    python scripts/06_hybrid_fleet_sizing.py
    python scripts/07_existing_vs_optimal_distance.py

The raw release records came from a public information disclosure request and are not redistributed; [paper/README.md](paper/README.md) lists what goes in `paper/data/` and what every script reproduces. The original competition notebooks are in [notebooks/2024_competition](notebooks/2024_competition).

## 📊 Evaluation

> [!IMPORTANT]
> Optimised stations cut total delivery distance by **39.8 %** (Wingcopter 198) and **34.0 %** (DJI FlyCart30) against the three existing blood centres, with every hospital in range.

### Coverage

| Drone | Western (121) | Northeastern (100) | Gangnam/Songpa (145) | All |
| --- | --- | --- | --- | --- |
| Wingcopter 198 (one-way range) | 100 % | 100 % | 100 % | 366 (100 %) |
| DJI FlyCart30 (conservative round trip) | 81.0 % | 87.0 % | 96.6 % | 325 (88.8 %) |

The farthest hospital in any region is 11.24 km from its station: 4.5 minutes one-way for the Wingcopter and 9.4 minutes for the DJI.

### Distance against the existing blood centres

Total round-trip distance needed to meet one day of Q95 demand, with each region served by its nearest existing centre or by its optimised station.

| Drone | Existing centres | Optimised stations | Reduction |
| --- | --- | --- | --- |
| Wingcopter 198 | 18,829.7 km | 11,331.4 km | **39.8 %** |
| DJI FlyCart30 | 7,457.9 km | 4,924.8 km | **34.0 %** |

The reduction is not even: 49.2 % and 45.4 % in the western and northeastern regions, 22.2 % in Gangnam/Songpa, where the existing southern centre is already close to demand.

### Fleet size

| Scenario | Wingcopter 198 | DJI FlyCart30 |
| --- | --- | --- |
| Case 1: loading and charging | 15 | 9 |
| Case 2: loading only | 12 | 8 |
| Case 3: charging only | 5 | 5 |
| Case 4: neither | 5 | 5 |

Every configuration was replayed against all 2020 to 2024 daily demand and completed 100 % of it. The DJI needs fewer drones despite flying at half the speed, because it carries 36 packs instead of 7.

### Robustness checks added during review

| Question | Check | Result |
| --- | --- | --- |
| Is k = 3 an artefact? | Bootstrap silhouette for k = 2 to 10, and six clustering algorithms at k = 3 | k = 3 (0.461, CI 0.436 to 0.483) overlaps every k from 4 to 10; all six algorithms score 0.435 to 0.456 |
| Does Q95 drive the answer? | Repeat everything with mean, median, Q90, Q95, Q99 | Stations barely move (two regions identical, one shifts at most 0.94 km). Fleet changes a lot: Wingcopter 11 to 18, DJI 8 to 10 |
| Would a mixed fleet be smaller? | Small hospitals (Q95 ≤ 7 packs, 266 of them, 13.2 % of demand) on Wingcopters, large ones on DJIs | No. It needs exactly one more drone in every scenario (10 against 9 in Case 1), because each sub-fleet rounds up separately |
| How much is optimisation worth over a simple centroid? | Compare with the demand centroid of each region | Only 2.2 points for the Wingcopter, and the centroid is 1.5 points better for the DJI. Most of the gain comes from moving to demand at all |

### Limitations

- Straight-line flights; no airspace rules, no-fly zones or altitude limits.
- Drones are always available; weather, maintenance and failures are not modelled.
- Demand is checked per day against a 24-hour budget; simultaneous requests within the day and queueing are not modelled.
- 41 hospitals (11.2 %) are outside the DJI's conservative round-trip range and would need a supplementary station or multi-stop routes.
- No validation by blood logistics or emergency medicine practitioners yet.

## 🔭 What came next

1. **Competition (2024).** The first version won the Council President's Award (7th overall) at CO-Data Station. It compared the DJI FlyCart30 with the AIRBILITY AB-0 and used a simpler distance comparison.
2. **Paper (2025 to 2026).** Reviewers pushed on exactly the places where the first version was weakest. Rebuilding every table found real bugs (see [docs/JOURNEY.md](docs/JOURNEY.md)). The corrected 39.8 % replaced the original 67.3 %, and the paper was accepted in APJIS on September 5, 2026.
3. **Roadmap.**
   1. Intra-day demand and queueing: simulate individual requests through the day rather than daily totals.
   2. Real flight paths: add no-fly zones and airspace corridors over Seoul and recompute distances and times.
   3. A second station or relay points for the 41 hospitals outside the DJI's round-trip range.
   4. A planner-facing decision support tool where a blood centre operator changes the drone model, demand percentile and scenario and sees stations and fleet size update.
   5. Expert review with the Korean Red Cross and emergency departments.

## 🗂️ Repository layout

| Path | Contents |
| --- | --- |
| `notebooks/2024_competition/` | EDA, Q95 clustering, KDE candidates and blood release processing from the competition |
| `paper/scripts/` | Revision scripts that rebuild every table of the paper |
| `paper/outputs/` | Aggregate tables and figures from those scripts |
| `paper/data/` | The candidate grid with KDE and MCLP results |
| `docs/JOURNEY.md` | Decision log from the competition to the paper |

## 🧠 What I learned

The optimisation model was the easy part. The answers moved most when the definition of demand changed (mean against Q95), when a hidden aggregation error was fixed (daily records counted as hospitals), and when an ambiguous specification was read honestly (the DJI range). Peer review taught me to rebuild a result from raw data with a script whose only job is to check it, before defending a number. The most striking number in our first version, a 67.3 % distance reduction, turned out to be a bug.
