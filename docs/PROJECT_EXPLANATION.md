# Customer Segmentation Using K-NN

## Project Name

Customer Segmentation Using K-Nearest Neighbors (K-NN)

## Problem Statement

Businesses need to divide customers into meaningful groups so they can design targeted marketing, sales, and retention strategies. This project predicts a customer's value segment from gender, age, annual income, and spending score.

The application assigns each customer to one of three segments:

- Low Value Customer
- Medium Value Customer
- High Value Customer

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- K-Nearest Neighbors classifier
- StandardScaler
- LabelEncoder
- Joblib
- Streamlit
- Matplotlib
- Power BI
- Git and GitHub

## Architecture/Workflow

![Customer Segmentation Architecture](architecture.svg)

1. Load the customer dataset.
2. Encode gender and separate features from the target segment.
3. Split the dataset into training and testing sets.
4. Standardize features using `StandardScaler`.
5. Train the K-NN classifier.
6. Evaluate the model using accuracy, confusion matrix, and classification report.
7. Save the model, scaler, and encoder with Joblib.
8. Accept customer inputs through Streamlit or the command-line prediction script.
9. Apply preprocessing and produce the predicted segment.
10. Present the project data and insights through Power BI.

## Key Features

- Exploratory data analysis for age, income, spending score, and segment distribution
- Automated model training and evaluation
- Reusable saved machine-learning artifacts
- Interactive customer-segment prediction
- Command-line prediction support
- Power BI dashboard for visual reporting
- Organized project structure for source code, data, models, documentation, and reports

## Your Contribution

- Organized raw data and machine-learning resources into a maintainable project structure
- Implemented and trained the K-NN model
- Added preprocessing for categorical and numerical features
- Prepared separate training and prediction workflows
- Created an interactive Streamlit interface
- Added model artifact loading with project-relative paths
- Integrated Power BI reporting with the project deliverables
- Documented setup, execution, architecture, and results

## Challenges Faced

- Preparing categorical and numerical features consistently during training and prediction
- Preventing mismatches between the labels used in training and prediction
- Applying feature scaling without changing the original customer data
- Keeping model, scaler, encoder, and dataset paths valid from different scripts
- Organizing the original project files while preserving the trained artifacts
- Ensuring that the application provides a clear and reliable result for each prediction

## Outcomes/Result

The project produces a trained K-NN classification model and an interactive application that identifies customer segments from four input values. The model evaluation metrics and saved artifacts enable testing, reuse, and deployment, while the Power BI dashboard provides a visual summary of customer behavior and segment distribution.

## Future Enhancements

- Compare K-NN with additional classification algorithms
- Tune the number of neighbors and preprocessing strategy
- Add cross-validation and model performance monitoring
- Improve the Streamlit interface with probability scores and data visualizations
- Store predictions and user inputs in a database
- Deploy the application through a cloud platform
- Add user authentication and role-based access
- Refresh Power BI reporting automatically when new customer data arrives
