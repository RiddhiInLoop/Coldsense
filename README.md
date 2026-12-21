# Fruit and Vegetable Demand & Supply Prediction

## Project Status: Halted at Data Verification Phase

**Primary Objective:** Train and evaluate a machine-learning forecasting system using verified real banana data. Focus on the US banana market.

### Current Status
Per the project instructions, a rigorous data audit was conducted on all provided CSV files to verify the presence of real, US-specific banana demand and supply data. 

**Result of Audit:** No verified real US banana demand or supply datasets were found in the provided files. The provided files contain synthetic data, data measured in Indian Rupees (INR), Indonesian inventory data, and UK wholesale prices.

As explicitly instructed: *"If no verified real banana dataset is available, stop model training and report exactly what data is missing."* Model training has been halted.

### Project Structure Setup
The project structure has been initialized:
- `data/raw/` - For storing verified real datasets (currently empty)
- `data/processed/` - For cleaned datasets
- `notebooks/` - For EDA
- `src/` - For pipeline scripts
- `models/` - For saved models
- `reports/` - Contains the Data Audit Report

### Next Steps
To proceed with this project, we require authentic US banana data. Please review `reports/data_audit_report.md` for a detailed breakdown of the missing datasets and potential sources to acquire them.
