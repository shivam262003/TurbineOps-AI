# Interview guide: explain TurbineOps AI clearly

## 60-second project explanation

"I built TurbineOps AI, an end-to-end industrial ML demo using the UCI gas-turbine dataset. It estimates turbine energy yield and CO/NOx concentrations from eight sensor inputs. I also built dataset-relative high-emission classifiers, sensor anomaly screening, prediction intervals, model explanations, drift checks, a FastAPI service, a Streamlit dashboard and prediction history. The key engineering decision was to avoid random splitting: I selected models using 2011-2012 training and 2013 validation, calibrated uncertainty on 2014, and evaluated on a locked 2015 period. I clearly separate anomaly detection from failure prediction because the dataset has no verified failure or maintenance labels."

## Questions you should be ready to answer

1. **Why not random train/test split?** The data is chronologically ordered. Random splitting can make future-period performance look more optimistic and does not mimic deployment on later observations.
2. **Why do you keep the year out of the sensor features?** Year is split metadata, not a physical sensor. Including it could let a model learn a calendar shortcut that may not transfer.
3. **Why compare a dummy model?** It establishes a simple baseline. A sophisticated model should demonstrate measurable improvement over predicting the training mean.
4. **What do MAE, RMSE and R² tell you?** MAE is average absolute error, RMSE penalises large misses more, and R² compares against a mean baseline. None alone describes all risks.
5. **What is data leakage?** Using information during training or preprocessing that would not be available at prediction time, or letting evaluation-period information influence model selection.
6. **What does the 90% interval mean?** It is an interval formed from absolute residuals in the 2014 calibration period. Temporal shift can change its realised coverage, so coverage is measured on 2015 and should be monitored.
7. **Does high-emission risk mean a legal violation?** No. It means the classifier predicts a value above the training-period 95th percentile. It is not based on a regulatory permit threshold.
8. **Does Isolation Forest predict turbine failure?** No. It detects unusual sensor combinations. Verified failure and maintenance labels are needed for failure prediction.
9. **What is PSI?** A metric that measures differences between expected and observed feature distributions. It is a warning signal, not proof of model performance loss.
10. **Is permutation importance causal?** No. It measures the drop in predictive performance when a feature is shuffled. Correlated inputs can affect the interpretation.
11. **Why FastAPI?** It gives a typed, documented interface between the trained model and the user-facing application.
12. **How would you improve the project with real plant data?** Add timestamps, turbine IDs, maintenance work orders, alarm/failure labels, plant metadata, sensor calibration history and emissions measurement context; then validate across time and equipment.

## Never claim

- "98% accurate" for a regression model unless you define and justify that metric.
- "Predicts turbine failure" when you only have anomaly labels.
- "Ensures emissions compliance" when your target threshold is dataset-relative.
- "Real-time industrial AI" when the demo replays historical public data.
