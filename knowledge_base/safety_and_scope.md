# Safety, scope and limitations

TurbineOps AI is a portfolio and research demonstration trained on historical public data. It is not connected to a live power plant, turbine controller, safety instrumented system, or continuous emissions monitoring system. Do not use its predictions to control equipment, change setpoints, or make compliance decisions.

The anomaly module detects sensor combinations that differ from the training distribution. The dataset does not contain verified failure labels, maintenance work orders, or repair outcomes. Therefore, the anomaly model is not a turbine-failure predictor and cannot estimate remaining useful life.

The high-emission risk classifier marks records likely to exceed the 95th percentile of the training-period target distribution. This is a dataset-relative ranking threshold, not an emissions permit limit or legal threshold. Regulatory assessment requires the applicable permit, measurement basis, correction rules, approved instrumentation, and qualified review.

Permutation importance and one-feature-at-a-time sensitivity analysis describe model behaviour. They do not prove that a sensor physically causes a change in yield or emissions. Correlated sensor variables can make feature attributions unstable.

Prediction intervals are calibrated using 2014 absolute residuals. The nominal level is not a guarantee under temporal distribution shift. Coverage must be measured on later data and monitored after deployment.
