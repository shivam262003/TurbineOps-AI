# Evaluation and monitoring guide

The raw UCI dataset is supplied as separate annual files for 2011, 2012, 2013, 2014 and 2015. Its rows are ordered chronologically within each year, but exact timestamps are not published. TurbineOps must not invent hourly timestamps. It records the year and row number only.

The project uses 2011-2012 to fit candidate regression models, 2013 to select among candidates, 2011-2013 to fit the selected final models, 2014 to calibrate 90% absolute-residual prediction intervals, and 2015 as a locked future-period test. This is a forward-only evaluation design. The 2015 results are not used to choose models.

MAE measures average absolute error. RMSE penalises larger errors more strongly. R-squared compares model performance with a mean-prediction baseline but can be negative on future data. For high-emission classification, precision measures how many flagged records are truly above the training-period threshold; recall measures how many such records were found; average precision summarises the precision-recall trade-off.

Population Stability Index (PSI) compares feature distributions between a training reference and a new batch. It is a screening signal, not proof that predictive accuracy has degraded. Actual model-performance monitoring requires new ground-truth target values.
