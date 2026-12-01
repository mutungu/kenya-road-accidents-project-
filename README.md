# Kenya Road Accident Prediction and Hotspot Analysis

A machine learning project that finds where and when reported road crashes concentrate in Nairobi, and ranks grid cells by their risk of a high-crash week. It covers the whole workflow: data cleaning, exploration, hotspot clustering, predictive modelling and a bias audit.

**Author:** Wilson Gitau (GitHub: [@mutungu](https://github.com/mutungu)) · Machine Learning, 671863

> **Read this first.** The results in this repository come from a **synthetic practice dataset** that copies the layout of the World Bank *Kenya Road Traffic Crashes 2012-2023* data and has errors injected on purpose, so the cleaning stage has real work to do. It exists to build and test the pipeline. Locations and times in it were generated independently, so **the numbers say nothing about Kenyan roads**. To get real findings, download the real data (see [Using the real data](#using-the-real-data)) and re-run the pipeline.

## Contents
1. [What the project does](#what-the-project-does)
2. [Pipeline stages](#pipeline-stages)
3. [How outliers, variance and bias are handled](#how-outliers-variance-and-bias-are-handled)
4. [Results on the practice data](#results-on-the-practice-data)
5. [Project structure](#project-structure)
6. [How to run](#how-to-run)
7. [Using the real data](#using-the-real-data)
8. [Limitations](#limitations)
9. [Roadmap](#roadmap)

## What the project does
- **Hotspots:** groups nearby crash reports into hotspots with K-Means, compared against DBSCAN and a Gaussian Mixture.
- **Prediction:** divides Nairobi into about 550 m grid cells and time into weeks, then predicts whether a cell will have a *high* crash week next week from its location, calendar and past crash counts. Four algorithms are compared: Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
- **Honest evaluation:** time-ordered train/validation/test split, no future information in the features, confidence intervals, and an audit of whether the model works equally well across areas and periods.

It does **not** predict whether a particular driver will crash, and it cannot show what causes crashes.

## Pipeline stages
Each notebook starts with a short note on what its stage is for.

| # | Stage | What it does and why | Where |
|---|-------|----------------------|-------|
| 1 | **Data understanding** | Reads every column as text and counts missing values, impossible values and duplicates, so each cleaning rule is justified by evidence. | `notebooks/01_to_04_data_pipeline.ipynb` (Part 1) |
| 2 | **Cleaning** | Fixes types, dates, coordinates and flags; compares five outlier techniques; removes exact and near duplicates; proves the result with validation checks. | same notebook (Part 2) |
| 3 | **Exploration** | Charts by hour, month, weekday and map, plus checks for reporting bias before any model is trained. | same notebook (Part 3) |
| 4 | **Feature engineering** | Turns point reports into a grid-cell by week table with past-crash features, a future label, a chronological split, and variance checks. | same notebook (Part 4) |
| 5 | **Spatial analysis** | Chooses the number of hotspots with four scores, tests stability, handles spatial outliers, compares three clustering methods, and checks the ranking over time. | `notebooks/05_hotspot_clustering.ipynb` |
| 6 | **Predictive modelling** | Compares outlier transforms, feature sets and imbalance strategies, tunes four models on validation data, and measures variance with seeds and time-based cross-validation. | `notebooks/06_model_training.ipynb` |
| 7 | **Evaluation** | Scores the models once on untouched test weeks, adds bootstrap confidence intervals and calibration, and audits bias by hotspot and period. | `notebooks/07_model_evaluation.ipynb` |
| 8 | **Dashboard** | Power BI dashboard on the exported CSVs (planned, see [Roadmap](#roadmap)). | `powerbi/` |
| 9 | **Documentation** | This README, tests and a one-command rebuild. | `run_all.sh`, `tests/` |

## How outliers, variance and bias are handled

| Concern | Technique | Finding on the practice data |
|---------|-----------|------------------------------|
| **Outliers in report counts** | Compared a domain rule, IQR, z-score, modified z-score (MAD) and percentile cut-offs. | IQR wrongly flagged 685 valid counts; z-score missed 59 of 91 impossible values because the extremes inflate the standard deviation (masking); MAD flagged nothing. The domain rule (1 to 50 reports) was used. |
| **Outliers in weekly counts** | Kept (a busy cell is a real hotspot); compared no treatment, winsorising and log transform for Logistic Regression. | Neither transform beat the untreated model by the pre-declared margin, so none was applied. |
| **Spatial outliers** | Distance-to-centre IQR fence compared with DBSCAN noise; refit without them. | 7.8% flagged; centres moved 711 m on average. Kept in the data, excluded from fitting the hotspot centres. |
| **Variance: clustering** | 20 random starts and 30 subsamples, measured with Adjusted Rand Index. | A single start is unstable (ARI 0.77, std 0.14), so the final model uses best-of-10 starts. |
| **Variance: models** | Five random seeds, plus 4-fold expanding-window cross-validation. | Seed spread is tiny (0.0006), but spread across time folds is large (std about 0.01 against a PR-AUC around 0.045), so model differences are small relative to time-to-time variation. |
| **Bias-variance trade-off** | Training vs validation curve over tree depth. | Best depth 6; deeper trees stop helping. |
| **Class imbalance** | Compared no treatment, class weights, random oversampling, SMOTE and undersampling. | With no treatment the forest never predicts a high week at the default cut-off; class weights were chosen (simplest competitive option). |
| **Reporting bias** | Reports per year; concentration curve; hotspot ranking in early vs late halves. | Reports grew about 4.6 times from 2012-2015 to 2020-2023; the top 10% of cells hold 47% of reports; hotspot ranks were stable (Spearman 0.95). |
| **Temporal drift** | Ablation of `year` and cumulative counts, which only grow over time. | Both dropped; neither helped enough to justify the risk. |
| **Calibration bias** | Isotonic regression fitted on validation scores. | Class weights inflated scores to a mean of 0.49 against a true rate of 0.04; calibration corrected this, so raw scores are used only as rankings. |
| **Fairness across places and periods** | Per-hotspot and per-half-year precision, recall and selection rate. | See below. |

## Results on the practice data
Remember: these test the pipeline, not Kenyan road safety.

**Cleaning:** 6,300 raw rows with 18 kinds of injected error became 5,318 clean rows; all validation checks pass (coordinates in the study area, valid dates, unique IDs, numeric counts, boolean flags).

**Hotspots:** K-Means with 9 clusters (silhouette 0.447) agrees closely with the Gaussian Mixture (ARI 0.94). DBSCAN needed tuning and still collapsed the city into 2 large clusters, so its higher silhouette is not comparable.

**Models on the held-out test weeks** (high weeks are 3.96% of rows, so a model must beat that):

| Model | PR-AUC (95% interval) | Lift | Recall | Precision | F1 |
|-------|----------------------|------|--------|-----------|----|
| Random Forest | 0.053 (0.047 to 0.060) | 1.35 | 0.42 | 0.058 | 0.101 |
| Gradient Boosting | 0.052 (0.047 to 0.058) | 1.32 | 0.45 | 0.056 | 0.099 |
| Decision Tree | 0.050 (0.044 to 0.054) | 1.26 | 0.50 | 0.052 | 0.094 |
| Logistic Regression | 0.048 (0.042 to 0.053) | 1.20 | 0.28 | 0.051 | 0.086 |
| Persistence rule (crash in last 4 weeks) | 0.042 (0.038 to 0.045) | 1.06 | 0.19 | 0.051 | 0.081 |
| Always predict low | 0.040 | 1.00 | 0.00 | 0.000 | 0.000 |

The "always low" model is 96% accurate and useless, which is why accuracy is not used to rank models. The Random Forest beats the persistence rule with confidence (difference 0.012, interval 0.007 to 0.017), but its lift is modest. Permutation importance shows it uses mainly the cell coordinates: it has learned **where**, not **when**, which is expected because the practice data has no time patterns.

**Bias audit finding:** the model flags the busiest hotspots almost constantly (52.8% of weeks in the top hotspot against a true 5.1%) while barely flagging a quieter one (1.5% against a true 2.9%). Recall ranges from 0.06 to 0.62 across hotspots, a 35-fold difference in how often areas are flagged. Used naively, such a model would concentrate attention where reports are already densest and could create a feedback loop. Its scores should be treated as a ranking aid, not a verdict.

<p align="center">
  <img src="outputs/charts/03_crash_heatmap.png" width="42%" alt="Crash report heatmap">
  <img src="outputs/charts/11_hotspot_clusters.png" width="42%" alt="K-Means hotspots">
</p>
<p align="center">
  <img src="outputs/charts/17_bootstrap_ci.png" width="42%" alt="Test PR-AUC with bootstrap intervals">
  <img src="outputs/charts/19_bias_audit.png" width="52%" alt="Bias audit by hotspot and period">
</p>

An interactive hotspot map is saved at `outputs/hotspot_map.html` (open it in a browser).

## Project structure
```
Kenya_Road_Accident_ML_Project/
├── data/
│   ├── raw/          practice file, injected-error answer key
│   ├── processed/    cleaned data, clustered data, ML table
│   └── external/     WHO context figures (add your own)
├── notebooks/        01_to_04 (combined), 05, 06, 07: executed, with outputs
├── src/              config, preprocessing, feature_engineering, train_model, predict, generate_practice_data
├── models/           hotspot_model.pkl, accident_classifier.pkl, all_models.pkl
├── outputs/          charts, model comparisons, hotspots, predictions, bias audit, map
├── tests/            checks that src/ matches the notebooks and that cleaning works
├── powerbi/          dashboard (planned)
├── run_all.sh        rebuild everything from scratch
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/mutungu/Kenya_Road_Accident_ML_Project.git
cd Kenya_Road_Accident_ML_Project
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

./run_all.sh            # regenerates the practice data, runs notebooks 01-07 in order, runs the tests
```
Or step by step with the command-line tools:
```bash
python src/preprocessing.py                 # clean the raw file
python src/feature_engineering.py           # build the grid-cell by week table
python src/train_model.py                   # train and save the four models
python src/predict.py --week 2023-07-24     # top-risk cells for a target week (a Monday)
python -m pytest -q tests                   # 4 tests: matches the notebooks, no leakage, valid cleaning
```
Everything is seeded, so repeated runs give the same numbers.

## Using the real data
1. Download the *Geocoded Road Traffic Crashes in Nairobi, Kenya Derived from Crowdsourced Reports [2012 - 2023]* from the [World Bank Microdata Library](https://microdata.worldbank.org/catalog/6249), subject to its terms of use. The algorithm-coded version has about 31,000 records; the manually coded version (about 2,600 records, July 2017 to June 2018) uses a different method, so do not merge them without checking for duplicates.
2. Save it as `data/raw/kenya_road_crashes.csv` and change `RAW_PATH` in `src/config.py` and in the first code cell of notebook 01 to 04.
3. Check that the column names match: `crash_id, crash_datetime, crash_date, latitude, longitude, n_crash_reports, contains_fatality_words, contains_pedestrian_words, contains_matatu_words, contains_motorcycle_words`.
4. Re-run `./run_all.sh` (skip the first line that regenerates practice data). Then re-read every decision table: outlier method, feature set, imbalance strategy and the audit. They were chosen on the practice data and should be re-confirmed, and the hard-coded `BEST_PARAMS` and `FEATURES` in `src/config.py` should be updated from notebook 06.

The data stops at 2023: the source was collected from the Ma3Route Twitter account, and updates are not planned.

## Limitations
- **Synthetic practice data.** The reported scores demonstrate the method only.
- **Reported crashes are not all crashes.** Crowdsourced reports favour busy, connected areas; WHO estimated 14,926 road deaths in Kenya in 2021 against 4,579 officially reported.
- **No exposure data.** A hotspot shows where reports concentrate, not where driving is most dangerous per vehicle.
- **Coverage.** Only grid cells with at least 5 crashes in the training period get predictions.
- **No causes, no individuals.** The model estimates relative crash concentration for cells and weeks only.

## Roadmap
- [ ] Run the full pipeline on the real World Bank data and update this README with real results
- [ ] Power BI dashboard (overview, geography, time, road users, predictions, insights) built on `cleaned_with_clusters.csv`, `predictions.csv`, `hotspots.csv`, `top_risk_cells.csv`, `bias_audit.csv` and `model_comparison.csv`
- [ ] Add traffic-volume and road-type data to separate hotspots from busy roads
- [ ] Request official NTSA or police crash records for 2024 onward

## License
MIT. See [LICENSE](LICENSE).

## Explainability (notebook 08)

`notebooks/08_explainability.ipynb` explains the Random Forest with SHAP and LIME (single prediction, global importance, a false negative) and tests replacing the grid coordinates with 26/52-week crash history. Figures and tables are in `outputs/xai/`.

## Dashboard

A static dashboard (map, trends, model comparison, fairness audit) is in `dashboard/`. Run it locally:

```bash
cd dashboard && python -m http.server 8000   # then open http://localhost:8000
```
