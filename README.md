# ⚡ SalesPredict AI - Complete Sales Forecasting System

An end-to-end Machine Learning Sales Forecasting and Analytics application built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, **Django**, **Matplotlib**, **HTML/CSS/JavaScript**, and **SQLite**.

---

## 🌟 Features & Highlights

- **Historical Sales CSV Upload**: Upload any historical transactions CSV to clean and preprocess raw data.
- **Date Feature Engineering**: Automatically extracts `Year`, `Month`, `Day`, `DayOfWeek`, `Quarter`, `Is_Weekend`, `Is_Month_Start`, `Is_Month_End`, lag features (`Sales_Lag_1`, `Sales_Lag_7`, `Sales_Lag_30`), and rolling window statistics (`Rolling_Mean_7`, `Rolling_Mean_30`, `Rolling_Std_7`).
- **Model Training & Selection**: Trains both **Linear Regression** and **Decision Tree Regression** models on an 80/20 chronological train/test split.
- **Evaluation Metrics**: Calculates **MAE**, **RMSE**, and **R²** score for each model, dynamically selects the best performer, and saves the trained pipeline using **Joblib**.
- **Multi-Step Future Forecasting**: Multi-horizon future sales forecasting (7, 14, 30, 60, 90 days out).
- **Matplotlib Visualizations**: Renders 4 high-resolution charts:
  1. Historical Sales Trends (Daily & 30-Day Moving Average)
  2. Actual vs Predicted Sales on Evaluation Test Set
  3. Future Sales Forecast Trajectory
  4. Model Performance Metrics Comparison (Bar Chart)
- **Glassmorphic Interactive Dashboard**: Dark-themed responsive web UI with glassmorphic cards, KPI widgets, forecast workspace, and model comparison overview.
- **RESTful API Service**: JSON endpoints for sales list, CSV upload, model evaluation metrics, future forecasts, custom target date prediction, and customer segmentation.
- **Customer RFM K-Means Segmentation**: Standalone customer segmentation module using Recency, Frequency, and Monetary value clustering (completely separated from time-series forecasting).

---

## 🛠️ Project Architecture & Tech Stack

```
Sales-Forecasting-System/
├── manage.py                      # Django management script
├── requirements.txt               # Dependencies list
├── sample_sales_data.csv          # Built-in 2-year sample sales dataset
├── generate_data.py               # Sample data generator script
├── seed_db.py                     # Database initializer and pipeline trigger
├── sales_project/                 # Django core configuration (settings, urls, wsgi)
├── sales_app/                     # Main Django application (models, views, api_views, forms, templates)
│   ├── models.py                  # SalesData, ModelMetric, ForecastResult, CustomerSegment
│   ├── views.py                   # Web dashboard & UI view functions
│   ├── api_views.py               # REST API endpoints
│   ├── tests.py                   # Automated test suite
│   ├── templates/sales_app/       # Responsive glassmorphic HTML5 templates
│   └── static/                    # Custom CSS & JS assets
├── ml_engine/                     # Decoupled Standalone Machine Learning Core
│   ├── preprocessor.py            # Data cleaning & feature extraction
│   ├── model_trainer.py           # Linear Reg & Decision Tree training & Joblib export
│   ├── forecaster.py              # Multi-step future forecast synthesis
│   ├── visualizer.py              # Matplotlib PNG chart generator
│   └── segmentation.py            # K-Means customer RFM segmentation
└── media/                         # Persistent model artifacts and generated charts
    ├── trained_models/            # best_model.joblib & feature_scaler.joblib
    └── generated_charts/          # Matplotlib chart images
```

---

## 💻 How to Run in VS Code (Step-by-Step)

### Option 1: Quick Launch via VS Code Terminal

1. **Open Project Folder in VS Code**:
   - Open VS Code.
   - Click `File` -> `Open Folder...` (or press `Ctrl+K Ctrl+O`).
   - Select the `Sales-Forecasting-System` folder.

2. **Open Integrated Terminal in VS Code**:
   - Press `Ctrl + ~` (or select `Terminal` -> `New Terminal` from top menu).

3. **(Optional) Create and Activate Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```

4. **Install Required Packages**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Apply Database Migrations**:
   ```bash
   python manage.py migrate
   ```

6. **Seed Database with Sample Data & Train Models**:
   ```bash
   python seed_db.py
   ```

7. **Start the Django Development Server**:
   ```bash
   python manage.py runserver
   ```

8. **Open in Browser**:
   - Navigate to `http://127.0.0.1:8000/` in your web browser!

---

### Option 2: Run via VS Code `launch.json` Debugger

Create `.vscode/launch.json` in VS Code with the following configuration to run directly using `F5`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Django: Runserver",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/manage.py",
            "args": [
                "runserver",
                "127.0.0.1:8000"
            ],
            "django": true,
            "justMyCode": true
        }
    ]
}
```

Simply press `F5` in VS Code to launch the server!

---

## 📡 REST API Documentation

| Endpoint | Method | Description |
|---|---|---|
| `/api/sales/` | `GET` | Retrieve historical sales records (`?limit=100&start_date=2024-01-01`) |
| `/api/sales/upload/` | `POST` | Upload a historical CSV file programmatically |
| `/api/metrics/` | `GET` | Get evaluation metrics (MAE, RMSE, R²) for trained models |
| `/api/forecast/` | `GET` | Retrieve future sales predictions (`?days=30`) |
| `/api/predict/` | `POST` | Custom single date prediction payload (`{"date": "2026-09-15"}`) |
| `/api/segmentation/` | `GET` | Retrieve K-Means customer RFM clusters |

### Example custom prediction request via `curl`:
```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
     -H "Content-Type: application/json" \
     -d '{"date": "2026-10-01"}'
```

---

## 🧪 Running Automated Tests

Run the full Django unit test suite:

```bash
python manage.py test sales_app
```

---

## 🚀 Deployment Checklist

1. Set `DEBUG = False` in `sales_project/settings.py`.
2. Configure `ALLOWED_HOSTS = ['yourdomain.com', 'localhost']`.
3. Collect static files: `python manage.py collectstatic`.
4. Deploy using Gunicorn or WSGI server:
   ```bash
   gunicorn sales_project.wsgi:application --bind 0.0.0.0:8000
   ```
