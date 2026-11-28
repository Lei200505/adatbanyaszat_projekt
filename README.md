# Cukorbetegség előrejelzése gépi tanulással

## Adatok

Az adatfájlokat a Kaggle-ről kell letölteni, és a `data/` mappába kell helyezni:

**Dataset:** [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)  
**Forrás:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015

Szükséges fájlok:
- `data/diabetes_binary_health_indicators_BRFSS2015.csv`
- `data/diabetes_012_health_indicators_BRFSS2015.csv`

## Telepítés

```bash
pip install -r requirements.txt
```

## Futtatás

```bash
python adatb_projekt.py
```

Az eredmény ábrák a `results/` mappába kerülnek (automatikusan létrejön).
