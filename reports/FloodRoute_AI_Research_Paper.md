# FloodRoute AI: Machine Learning-Based Urban Flood Susceptibility Mapping and Risk-Aware Emergency Route Optimization in Karachi, Pakistan

*An academic research and decision-support prototype*


## Abstract

Urban flooding in Karachi Division, Pakistan, causes recurrent disruption, yet fine-grained, data-driven flood susceptibility and risk-aware routing tools remain scarce. This paper presents FloodRoute AI, an integrated geospatial and machine-learning system that combines Sentinel-1 SAR context, CHIRPS rainfall, SRTM elevation, Dynamic World land cover, JRC Global Surface Water occurrence, historical flood-event labels, and OpenStreetMap road networks. A 100 m analysis grid (EPSG:32642; 929 x 998) is used to train four classifiers (Logistic Regression, Random Forest, Extra Trees, and Hist Gradient Boosting) with spatially separated validation. Hist Gradient Boosting achieves the best PR-AUC (0.2264) and ROC-AUC (0.8532) on the imbalanced event-occurrence target. Model estimates are mapped as flood probability and relative-risk classes, propagated to road segments, and used to compare shortest-distance and risk-penalized emergency routes. FloodRoute AI is a research prototype: its probabilities are model estimates associated with 2022 event labels, not forecasts of future flooding, and its routes are modeled alternatives, not guaranteed safe paths.

**Keywords:** flood susceptibility; machine learning; geospatial intelligence; OpenStreetMap; route optimization; Karachi; remote sensing; SHAP


## Introduction

Karachi is a coastal megacity exposed to intense monsoon rainfall, storm surges, and pluvial flooding. Rapid, uneven urbanization increases impervious surfaces and strains drainage, while road networks are the lifelines for emergency response. Anticipating which areas are relatively more flood-prone, and which roads are exposed, can support planning and preparedness. This work develops a reproducible pipeline that turns open satellite and crowd-sourced data into flood susceptibility maps and risk-aware route alternatives, delivered through an interactive dashboard.


## Problem Statement

Existing flood information for Karachi is fragmented and rarely aligned to a common spatial grid. Emergency routing typically minimizes distance or time and ignores modeled flood exposure. There is a need for an integrated, transparent, and honest decision-support prototype that (i) maps relative flood susceptibility from multi-source geospatial data, (ii) quantifies road exposure, and (iii) compares conventional and risk-aware routes while clearly stating scientific limitations.


## Research Objectives

- Build an aligned 100 m multi-source feature stack for Karachi Division.
- Derive historical flood-event labels and train four machine-learning classifiers with spatial validation.
- Generate flood probability and relative-risk maps from the best model.
- Reconstruct the OSM road network and estimate segment-level flood exposure.
- Compare shortest-distance and flood-risk-penalized routes for emergency planning.
- Deliver an interactive dashboard and reproducible documentation.


## Study Area

The study area is Karachi Division, Pakistan. The analysis grid uses EPSG:32642 (WGS 84 / UTM zone 42N) at 100 m resolution with 929 x 998 cells and approximately 354,638 boundary pixels. The July-August 2022 period is used for the satellite and rainfall analysis.


## Related Work

Machine-learning flood susceptibility mapping has been widely studied using topographic, hydrologic, and remote-sensing predictors and tree-ensemble classifiers. Global flood-risk frameworks and surface-water archives provide large-scale context, while crowd-sourced road data enables network-level exposure analysis. FloodRoute AI differs by integrating these layers into a single, transparent pipeline for Karachi and by explicitly separating modeled event-label probability from real-world hazard, with route optimization presented as a research prototype rather than a navigation service.


## Dataset Description

| Source | Dataset | Role |
|---|---|---|
| Sentinel-1 SAR | COPERNICUS/S1_GRD | Surface-water context (VV/VH excluded from model) |
| Rainfall | UCSB-CHG/CHIRPS/DAILY | Rainfall predictor |
| Elevation | USGS/SRTMGL1_003 | Elevation and slope predictors |
| Land cover | GOOGLE/DYNAMICWORLD/V1 | Land-cover predictor |
| Surface water | JRC/GSW1_4/GlobalSurfaceWater | Water-occurrence predictor |
| Historical floods | TU Wien (record zvvmh-nan78) | Event-occurrence labels |
| Roads | OpenStreetMap (cached) | Road exposure and routing |


## Data Preprocessing

All predictors are resampled and aligned to the 100 m EPSG:32642 grid. Valid predictor pixels number 333,445 (about 94.0% of boundary coverage). Sentinel-1 VV/VH are retained for context but excluded from the model to reduce circular validation, because the historical flood masks are themselves Sentinel-1-derived. NoData values are masked and categorical land cover is one-hot encoded.


## Methodology

The workflow (Figure 1) proceeds from data collection and preprocessing through event labeling, feature engineering, model training, probability and risk mapping, road exposure, and route optimization.

![Figure 1. FloodRoute AI workflow.](outputs/graphs/workflow_diagram.png or outputs/maps/workflow_diagram.png)

*Figure 1. FloodRoute AI workflow.*


## Feature Engineering

Five predictors are used: rainfall, elevation, slope, land-cover class, and water occurrence. Land cover is treated as categorical and one-hot encoded; the remaining predictors are continuous. Slope is derived from the SRTM elevation. The final model feature matrix matches the exact training column order at inference time.


## Machine Learning Models

Four classifiers are compared: Logistic Regression (standardized, class-balanced), Random Forest (150 trees, depth 20, balanced sub-sampling), Extra Trees (spatially tuned), and Hist Gradient Boosting (150 iterations, learning rate 0.08, 15 leaves, L2 regularization, balanced sample weights). Given the ~1.74% flood prevalence, PR-AUC is treated as the primary metric.


## Hyperparameter Tuning

Extra Trees hyperparameters (n_estimators, max_features, min_samples_leaf) are selected by an inner spatially separated validation split maximizing PR-AUC. Hist Gradient Boosting and Random Forest use fixed, documented configurations. Class imbalance is handled through balanced class or sample weights.


## Experimental Setup

Validation uses geographically separated 3000 m spatial blocks (GroupShuffleSplit) so that nearby pixels do not appear in both training and testing, reducing spatial leakage. Metrics reported are accuracy, precision, recall, F1, PR-AUC, and ROC-AUC.


## Results and Evaluation

Table I reports the four-model comparison on the spatial holdout. Hist Gradient Boosting achieves the highest PR-AUC and ROC-AUC, while tree ensembles achieve high accuracy due to the dominant no-flood class. Logistic Regression yields the highest recall but low precision.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| Hist Gradient Boosting | 0.9372 | 0.1357 | 0.5653 | 0.2188 | 0.2264 | 0.8532 |
| Extra Trees | 0.9804 | 0.2614 | 0.1419 | 0.1839 | 0.1628 | 0.7844 |
| Random Forest | 0.9777 | 0.2340 | 0.1892 | 0.2092 | 0.1587 | 0.8011 |
| Logistic Regression | 0.8315 | 0.0520 | 0.5698 | 0.0953 | 0.0708 | 0.7153 |

*Table I. Model comparison on the spatial holdout (2022 event labels).*

![Figure 2. Model performance comparison.](outputs/graphs/ml_model_comparison.png or outputs/maps/ml_model_comparison.png)

*Figure 2. Model performance comparison.*

![Figure 3. Confusion matrix of the best model.](outputs/graphs/best_model_confusion_matrix.png or outputs/maps/best_model_confusion_matrix.png)

*Figure 3. Confusion matrix of the best model.*


## Flood Susceptibility Mapping

The best model is applied to all valid pixels to produce a flood probability surface (minimum 0.0021, mean 0.1908, median 0.1535, maximum 0.9929). Relative-risk classes are spatial quartiles (Q25 = 0.0790, Q50 = 0.1535, Q75 = 0.2391) and are not calibrated absolute danger thresholds.

![Figure 4. Modeled 2022 flood-label probability.](outputs/graphs/karachi_flood_probability_map.png or outputs/maps/karachi_flood_probability_map.png)

*Figure 4. Modeled 2022 flood-label probability.*

![Figure 5. Relative-risk quartile classes.](outputs/graphs/karachi_relative_flood_risk_map.png or outputs/maps/karachi_relative_flood_risk_map.png)

*Figure 5. Relative-risk quartile classes.*


## Road Flood Exposure Analysis

Road geometries are reconstructed from cached OSM nodes and ways, clipped to Karachi Division, transformed to EPSG:32642, and sampled against the probability raster. Each segment receives a mean modeled probability and a relative-risk class. The analysis yields 242,829 valid segments; 7,849 lie outside the boundary and 7,024 lack valid probability. The risk score is a model-derived heuristic, not a verified closure or water depth.

![Figure 6. Road flood exposure by relative-risk class.](outputs/graphs/karachi_road_flood_exposure.png or outputs/maps/karachi_road_flood_exposure.png)

*Figure 6. Road flood exposure by relative-risk class.*


## Emergency Route Optimization

Two objectives are solved with Dijkstra's algorithm on the reconstructed graph: minimum length, and minimum risk-weighted cost defined as length multiplied by (1 + 5 x probability). Points are snapped to the largest connected component and snap distances are reported. Table II summarizes two connected scenarios; the risk-aware route is slightly longer but reduces modeled exposure.

| Scenario | Objective | Length (m) | Mean prob. | High-risk share |
|---|---|---|---|---|
| Gulshan to Clifton | Shortest | 15828.2 | 0.1343 | 0.1919 |
| Gulshan to Clifton | Risk-aware | 15964.5 | 0.1237 | 0.1670 |
| Saddar to Malir | Shortest | 14518.5 | 0.1540 | 0.1732 |
| Saddar to Malir | Risk-aware | 14830.6 | 0.1427 | 0.1559 |

*Table II. Route comparison for connected scenarios.*

![Figure 7. Shortest vs. risk-aware route comparison.](outputs/graphs/emergency_route_comparison.png or outputs/maps/emergency_route_comparison.png)

*Figure 7. Shortest vs. risk-aware route comparison.*

The risk-weighted cost is a distance penalty, not travel time. One-way restrictions are respected, so some directed origin-destination pairs are genuinely unreachable and are reported as such rather than fabricated.


## Discussion

The results demonstrate that open, multi-source geospatial data can produce transparent relative flood-susceptibility surfaces and plausible risk-aware route alternatives. Explainability (permutation importance and SHAP) shows water occurrence, elevation, and rainfall as the dominant correlates, consistent with physical expectations, but these are associational, not causal.


## Limitations

- Probabilities are model estimates of 2022 event labels, not forecasts of future flooding.
- Class 0 denotes flood not detected in available observations, not confirmed dry ground.
- Predictions outside label coverage are spatial extrapolations.
- Relative-risk classes are quartiles, not calibrated absolute thresholds.
- Road risk is a heuristic; no live traffic, closures, or water depth are used.
- Spatial validation reduces but does not eliminate spatial autocorrelation.


## Future Work

- Incorporate additional flood events and independent ground validation.
- Add calibrated probability thresholds and uncertainty quantification.
- Integrate live or forecast rainfall and traffic data where available.
- Extend routing to multi-modal and time-dependent scenarios.


## Conclusion

FloodRoute AI integrates remote sensing, machine learning, and geospatial network analysis into a reproducible prototype for Karachi. It produces honest, well-documented relative flood-susceptibility maps and risk-aware route comparisons, and it states its limitations explicitly. It is a decision-support and research tool, not a certified emergency system.


## References

[1] European Space Agency, Copernicus Sentinel-1 (COPERNICUS/S1_GRD).
[2] Funk et al., "The climate hazards infrared precipitation with stations (CHIRPS)," Scientific Data, 2015.
[3] Farr et al., "Elevation data from the Shuttle Radar Topography Mission," Reviews of Geophysics, 2007.
[4] Pekel et al., "High-resolution mapping of global surface water and its long-term changes," Nature, 2016.
[5] Brown et al., "Dynamic World, near real-time global 10 m land use land cover dataset," NeurIPS Datasets, 2022.
[6] OpenStreetMap contributors, OpenStreetMap data (ODbL).
[7] L. Breiman, "Random Forests," Machine Learning, 2001.
[8] P. Geurts, D. Ernst, L. Wehenkel, "Extremely randomized trees," Machine Learning, 2006.
[9] J. H. Friedman, "Greedy function approximation: a gradient boosting machine," Annals of Statistics, 2001.
[10] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," NeurIPS, 2017.
[11] F. Pedregosa et al., "Scikit-learn: machine learning in Python," JMLR, 2011.
