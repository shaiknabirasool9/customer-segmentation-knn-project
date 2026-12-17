# Customer Segmentation with K-NN

A customer segmentation project that uses a K-Nearest Neighbors classifier to categorize customers by value.

## Power BI Dashboard

[View the Customer Segmentation dashboard in Power BI](https://app.powerbi.com/groups/me/reports/0b921cf4-9243-43bf-a9d4-98674511ffce/4db8fcd70057a7c6e735?experience=power-bi)

## Architecture

![Customer Segmentation Architecture](docs/architecture.svg)

For the complete project explanation, see [Project Explanation](docs/PROJECT_EXPLANATION.md).

## Project Structure

```text
.
|-- app.py                  # Streamlit web application
|-- data/
|   `-- customer_segmentation_knn_dataset.csv
|-- docs/
|   |-- Customer_Segmentation_KNN_Project_Documentation.docx
|   |-- PROJECT_EXPLANATION.md
|   `-- architecture.svg
|-- models/
|   |-- gender_encoder.pkl
|   |-- knn_customer_model.pkl
|   `-- scaler.pkl
|-- powerbi/
|   `-- Customer_segmentation.pbix
|-- src/
|   |-- eda.py
|   |-- predict.py
|   `-- train.py
|-- requirements.txt
`-- README.md
```

## Setup

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -r requirements.txt
```

## Usage

Train or retrain the model:

```powershell
py src/train.py
```

Run a command-line prediction:

```powershell
py src/predict.py
```

Run the Streamlit application:

```powershell
py -m streamlit run app.py
```

Open `http://localhost:8501` when prompted.
