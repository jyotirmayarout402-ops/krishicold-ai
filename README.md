# KrishiCold AI
Simulation-based proof of concept: solar-aware predictive cooling for vegetable cold storage.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## How it works
Physics model (cold room) -> linear regression learns room temperature change -> predictive controller looks 6 hours ahead -> compared with thermostat and solar-timer baselines.

## Limitations
Simulated data only. No humidity or crop-specific respiration. One vegetable at a time.
