# Sensor guide

The public gas-turbine dataset contains hourly aggregated measurements from a gas turbine in north-western Turkey. The eight sensor inputs used by the TurbineOps API are AT (ambient temperature, degrees Celsius), AP (ambient pressure, mbar), AH (ambient humidity, percent), AFDP (air-filter differential pressure, mbar), GTEP (gas-turbine exhaust pressure, mbar), TIT (turbine inlet temperature, degrees Celsius), TAT (turbine after temperature, degrees Celsius), and CDP (compressor discharge pressure, reported in the dataset in bar).

The target variables are TEY (turbine energy yield, MWh), CO (carbon monoxide concentration, mg/m³), and NOX (nitrogen oxides concentration, mg/m³). TurbineOps deliberately uses the same eight input features for all three prediction models so that the inference interface is consistent. No target column is used as an input feature.

A high AFDP value may be worth investigating as an air-filter condition signal, but the model cannot diagnose filter blockage. Any investigation or operating response belongs to a qualified plant engineer using site-specific procedures.
