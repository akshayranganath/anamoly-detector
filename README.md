# Usage Anomaly Detection Dashboard

A Streamlit web application for detecting anomalies in usage data using ARIMA (AutoRegressive Integrated Moving Average) time series analysis.

## Features

- 📁 **File Upload**: Upload your CSV data file
- 📅 **Date Range Selection**: Automatically detects min/max dates and allows custom range selection
- 📊 **Multiple Metrics**: Toggle between different columns (HITS_IMAGE, BW_VIDEO, BW_IMAGE, etc.)
- 🎯 **Adjustable Sensitivity**: Control anomaly detection threshold
- 📈 **Interactive Charts**: 
  - ARIMA prediction vs actual values
  - Residuals analysis
  - Highlighted anomalies
- 📋 **Anomaly Report**: Detailed table of detected anomalies

## Installation

1. Make sure you have Python 3.8+ installed

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Streamlit app:
```bash
streamlit run app.py
```

2. The app will open in your default web browser (usually at http://localhost:8501)

3. **Login** with the following credentials:
   - Use the **🚪 Logout** button in the sidebar to logout anytime

4. Upload your CSV file with the following format:
   - A date column named `REPORT_DATE`
   - One or more numeric columns to analyze

5. Configure your analysis:
   - Select date range
   - Choose metric to analyze
   - Adjust anomaly threshold (default: 2.5σ)

6. Click "Detect Anomalies" to see results

## CSV File Format

Your CSV file should look like this:

```csv
REPORT_DATE,HITS_IMAGE,BW_VIDEO,BW_IMAGE
2025-06-15,81568685,3810925299656,4452009275863
2025-06-16,67890123,2987654321098,3456789012345
2025-06-17,55678901,2345678901234,2987654321098
...
```

## How It Works

The application uses ARIMA(1,1,1) model to:
1. Learn patterns in your time series data
2. Predict expected values
3. Calculate residuals (actual - predicted)
4. Flag data points that deviate beyond the threshold as anomalies

**Threshold Setting:**
- Lower values (1.5-2.0σ): More sensitive, detects more anomalies
- Medium values (2.5σ): Balanced (default)
- Higher values (3.0-4.0σ): Less sensitive, only extreme anomalies

## Troubleshooting

**Issue**: "No numeric columns found"
- **Solution**: Make sure your CSV has at least one numeric column

**Issue**: Charts not displaying
- **Solution**: Check browser console for errors, try refreshing the page

**Issue**: "Start date must be before end date"
- **Solution**: Adjust your date range selection

## Security

The application includes basic authentication to protect access.

**Note**: For production use, consider implementing:
- Environment variables for credentials
- HTTPS/SSL encryption
- More robust authentication (OAuth, SSO, etc.)
- Session timeout
- Password hashing

## Technical Details

- **Model**: ARIMA(1, 1, 1)
- **Anomaly Detection**: Statistical threshold based on residual standard deviation
- **First-day handling**: Automatically excludes initial observations where predictions are unreliable
- **Authentication**: Session-based with in-memory credential checking

