# Learning path: understand the code without getting overwhelmed

Read the code in this order. You do not need to understand every library on the first pass.

1. **`config.py`** — Learn how the project stores feature names, target names, paths and default sensor values.
2. **`data.py`** — Learn how CSV files become a DataFrame, how columns are checked and why data validation happens before training.
3. **`modeling.py`** — Follow one target (`TEY`) from candidate models to validation, calibration, final testing and saved artifacts. Then compare the CO and NOX classifier sections.
4. **`service.py`** — Learn what happens when one sensor reading is sent to a trained model. This is inference, not training.
5. **`schemas.py`** — Learn how Pydantic checks incoming API data before it reaches the model.
6. **`api.py`** — Follow one HTTP request from route to prediction function and then to prediction-history storage.
7. **`database.py`** — Learn how SQLAlchemy saves and reads prediction records.
8. **`monitoring.py`** — Learn the PSI calculation and why a drift signal does not automatically mean the model is inaccurate.
9. **`dashboard/app.py`** — Learn how a user interacts with the API from a Streamlit dashboard.
10. **`knowledge.py`** — Learn TF-IDF retrieval and how a local Ollama model can optionally generate an answer from retrieved notes.

## Concepts to retain

- A **feature** is an input the model can use. A **target** is the value it learns to predict.
- A **training set** fits model parameters. A **validation set** helps choose among models. A **test set** estimates performance on data not used for model decisions.
- **Data leakage** occurs when training or evaluation uses information that would not be available at prediction time, or when test information influences model choices.
- **Regression** predicts a number. **Classification** predicts a class or class probability.
- **Anomaly detection** finds unusual records. It is not the same as supervised failure prediction.
- **Calibration** uses a separate set of residuals to create prediction intervals. Temporal change can make future coverage different from the nominal level.
- **An API** lets other software call your model through a stable interface.
- **Monitoring** checks inputs and outputs after deployment. It does not automatically fix the model.
- **Explainability** describes how a model behaves; it does not prove physical cause and effect.

## A good first code-reading exercise

Open `modeling.py` and trace only these lines of thought:

1. Where are the 2011 and 2012 rows selected?
2. Where is 2013 used to compare candidate models?
3. Where is the chosen model refit using 2011–2013?
4. Where are 2014 residuals used to calibrate the interval?
5. Where is the 2015 test score calculated?
6. Where is the final bundle saved?

Once you can explain these six decisions in your own words, you understand the core ML lifecycle of this project.
