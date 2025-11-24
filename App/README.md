# Customer Satisfaction App

The app surfaces exploratory insights for the customer satisfaction datasets stored under the repository `Data` directory. All runtime dependencies live in `App/requirements.txt`, while the code entry point is `App/drug_app.py`.

## Metadata

| Field            | Value                        |
| ---------------- | ---------------------------- |
| App version      | 0.1.0                        |
| Metadata version | 2025.11.24                   |
| SDK version      | 1.3.0                        |
| Primary color    | `#0b7285`                    |
| Accent color     | `#ffd166`                    |
| Entry point      | `App/drug_app.py`            |
| Data source      | `Data/Invistico_Airline.csv` |
| License          | MIT                          |

Update the table whenever you change the SDK, UI theme, or dataset so downstream consumers can sync configuration without digging through the codebase. Treat the metadata version as a calendar tag (`YYYY.MM.DD`) so dashboards can programmatically pick up the latest configuration.

## Local Usage

1. `cd App`
2. `pip install -r requirements.txt`
3. `python drug_app.py`

The script automatically reads from `../Data/Invistico_Airline.csv`, which stores the customer satisfaction survey output exported from GitHub Actions workflows. Drop new datasets in `Data/` and add them to the `DATASETS` mapping in `drug_app.py` to keep the metadata and pipeline aligned. Update the metadata table above whenever you need to point to a different data file, adjust theme colors, bump the SDK, or adopt a new license.
