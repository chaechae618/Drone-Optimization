Engineering journey
===================

How a competition entry became a journal paper, and why its headline number went down on the way.

| Stage | Question | Outcome | Next decision |
| --- | --- | --- | --- |
| 1 | Is there a problem drones can solve? | Some hospitals 10 km or more from their blood centre, demand concentrated | Re-site stations for drones |
| 2 | How should demand be measured? | Mean 42.24 packs, median 5 | Q95 per hospital, 2023 only |
| 3 | Where can stations go? | Demand density and coverage first | KDE, then MCLP candidates |
| 4 | How to split the city? | Three regions match three centres | K-means, k = 3 |
| 5 | Which drones? | A spec we could not verify | Wingcopter 198 and DJI FlyCart30 |
| 6 | Competition result | 59.03 % less distance, 7th overall | Turn it into a paper |
| 7 | First submission | 67.3 % less distance | Review asks to justify every step |
| 8 | Rebuilding every table | Two bugs, one inflated count, one ambiguous spec | Corrected result 39.8 % and 34.0 % |
| 9 | Robustness | k, Q95, mixed fleet, simple centroid | Accepted, roadmap set by the limits |


1. Starting from the map
------------------------

The idea came from a simple overlay: hospitals, their blood demand, and the three blood centres that supply Seoul. Demand was concentrated in a few districts (Gangnam, Songpa and Seocho in the south, Jongno with its university hospitals), and some hospitals sat more than 10 km from their centre, up to 13.73 km. For a delivery van that is a traffic problem; for a drone it decides whether a round trip fits in one battery. The working question became whether re-siting stations around real demand would make drone delivery practical, and at what fleet size.


2. Choosing a demand measure
----------------------------

The first instinct was average daily demand per hospital. The distribution ruled that out: a mean of 42.24 packs against a median of 5, with one day at 927. A few large hospitals dominate, and averaging hides the days a network is built for. We used each hospital's 95th percentile of daily releases (Q95), the level met on a routine bad day.

The year mattered as much as the statistic. 2020 to 2022 carried COVID-19 effects and 2024 carried strikes at major hospitals, both visible as breaks in the series. 2023 was the only undisturbed year, so it became the baseline, and the other years were kept for validating the fleet.


3. Candidates before decisions
------------------------------

Solving one large location model over every point in Seoul would mix several questions into one. We split them. A demand-weighted KDE on a 0.0045° grid shows where demand is. An MCLP keeps the grid points that cover hospitals within 0.02°. Masking removes the Han River and points outside the city. What is left is a candidate pool, not a decision.


4. Three regions
----------------

K-means split hospitals into three service regions, each with one station and its own fleet. Three matched the three existing blood centres, which made the final comparison direct: each region against the centre that serves it today. Whether three was justified, rather than convenient, became a review question (stage 9).


5. Real drones only
-------------------

The competition version compared the DJI FlyCart30 with the AIRBILITY AB-0. For the paper we needed specifications we could cite, and replaced the second drone with the Wingcopter 198, a medical delivery drone whose range (75 km one-way at 6 kg) and payload are published by the manufacturer. The two are a clean trade-off: the Wingcopter is fast with a small load, the DJI slow with a large one.


6. The competition
------------------

The competition version reported a 59.03 % reduction in total drone distance, 87.49 % grid coverage and 84.92 % demand-weighted coverage, and won the Council President's Award (7th overall) at the 2024 CO-Data Station. The feedback was that the problem and the data were strong, which encouraged us to write it up properly.


7. The first submission
-----------------------

The first paper draft reported a 67.3 % distance reduction against the existing centres. It was a striking number, and the review asked us to justify each step: the hospital counts, the choice of k, the Q95 definition, the drone ranges.


8. Rebuilding every table
-------------------------

Instead of answering in prose, I rebuilt each table from raw data with a script whose only job was to check it (`paper/scripts/`). That found four real problems.

1. **Records counted as hospitals.** Table 5 showed an impossible hospital count because the clustering input had one row per hospital per release day, not one per hospital. Busy hospitals were counted hundreds of times, which also gave them extra weight in K-means. Everything was rebuilt on a fixed 366-hospital dataset first (`00`, `01`).
2. **Distances summed per day, not per hospital.** The distance comparison summed over the same daily rows, so hospitals with more release days added their distance again and again (`07`).
3. **Blood centres mapped to the wrong regions.** Centres were matched to clusters by list position. The northeastern region was compared with the southern centre and Gangnam/Songpa with the eastern one, the opposite of reality (`07`). Fixing both bugs turned 67.3 % into **39.8 % for the Wingcopter and 34.0 % for the DJI**.
4. **Two versions of Q95.** The main text and the appendix disagreed slightly on total demand. Testing every quantile rule against the stored column showed it was "aggregate per day, linear percentile, round up", which reproduced 363 of 366 hospitals exactly; the other three were explained by 88 duplicated hospital-date rows. The appendix was recomputed with the same rule (`09`, `10`, `11`).

The DJI range needed a judgement call rather than a fix. DJI states 16 km without saying whether it is one way or round trip. Reading it as one-way would cover every hospital; reading it as round trip leaves 41 out. For a medical plan, overstating range is the worse mistake, so the paper uses the round-trip reading and lists the 41 hospitals as a limitation.


9. Robustness
-------------

Each design choice got its own test.

1. **k = 3.** A bootstrap of the silhouette score showed k = 3 (0.461) is statistically indistinguishable from every k from 4 to 10, and six different clustering algorithms at k = 3 scored within 0.435 to 0.456. Only k = 2, a north–south split along the river, scores clearly higher, and it has no counterpart in how blood is distributed today.
2. **Q95.** Repeating everything with the mean, median, Q90 and Q99 barely moved the stations (at most 0.94 km) but changed the Wingcopter fleet from 11 to 18. The demand measure is a fleet question, not a location question.
3. **A mixed fleet.** Since 266 small hospitals hold only 13.2 % of demand, it seemed obvious that Wingcopters for small hospitals and DJIs for large ones would need fewer drones. It needed one more in every scenario, because two independently sized fleets each round up. The hypothesis was wrong and the paper says so.
4. **Optimisation against a simple centroid.** Placing each station at the demand centroid of its region already gets most of the gain (37.6 % for the Wingcopter against 39.8 % optimised, and slightly better for the DJI). The value is in relocating toward demand at all; the optimiser refines it.

The paper was accepted in the Asia Pacific Journal of Information Systems on September 5, 2026. The limitations that remain (straight-line flights, no intra-day queueing, the 41 hospitals outside DJI round-trip range, no expert validation) set the roadmap in the README.
