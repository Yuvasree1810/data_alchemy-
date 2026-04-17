# 🚀 Smart ETL Pipeline

An **AI-powered Extract-Transform-Load (ETL) pipeline** with anomaly detection, real-time dashboarding, and automated reporting. Built with Python, Pandas, SQLAlchemy, and Streamlit.

## ✨ Features

- **Data Extraction**: Load data from multiple sources (CSV, databases, APIs)
- **Data Transformation**: Clean, validate, and normalize data with configurable rules
- **Data Loading**: Write processed data to target destinations (databases, data warehouses)
- **Anomaly Detection**: AI-powered outlier detection using Z-score and IQR ensemble methods
- **Real-time Dashboard**: Interactive Streamlit frontend with live metrics and visualizations
- **Automated Reporting**: Generate HTML reports with insights and data quality metrics
- **Logging & Monitoring**: Comprehensive execution logs and error handling
- **Configuration Management**: YAML-based config for environment-specific settings

## 📁 Project Structure

```
smart_etl_pipeline/
├── main.py                 # Pipeline orchestrator (entry point)
├── app.py                  # Streamlit dashboard frontend
├── extract.py              # Data extraction module
├── transform.py            # Data transformation module
├── load.py                 # Data loading module
├── anomaly.py              # Anomaly detection module
├── visualize.py            # Visualization utilities
├── report.py               # Report generation module
├── utils.py                # Shared utilities and helpers
├── requirements.txt        # Python dependencies
├── config/
│   └── config.yaml         # Configuration file
├── data/
│   ├── sample_data.csv     # Sample input data
│   ├── processed_output.csv # Pipeline output
│   └── quarantine_*/       # Flagged anomalies
├── charts/                 # Generated visualizations (HTML)
├── reports/                # Generated reports (HTML)
├── templates/
│   └── report_template.html # Report HTML template
├── logs/                   # Execution logs
└── tests/                  # Unit tests
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone or navigate to the project:**
```bash
cd smart_etl_pipeline
```

2. **Create a virtual environment (optional but recommended):**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure settings:**
   - Edit `config/config.yaml` for your environment
   - Set database credentials and data source locations

## 🚀 Usage

### Run Full Pipeline
Execute the complete ETL pipeline:
```bash
python main.py
```

This will:
1. Extract data from configured sources
2. Transform and validate data
3. Detect anomalies
4. Load processed data to destinations
5. Generate reports and visualizations

### Run Streamlit Dashboard
Launch the interactive web dashboard:
```bash
streamlit run app.py
```
The dashboard will open at `http://localhost:8501`

## 📊 Pipeline Stages

### 1. **Extract** (`extract.py`)
- Reads data from CSV, databases, or APIs
- Performs initial data validation
- Returns raw DataFrame

### 2. **Transform** (`transform.py`)
- Cleans and standardizes data
- Handles missing values
- Type conversions and normalizations
- Business logic transformations

### 3. **Anomaly Detection** (`anomaly.py`)
- Uses Z-score and IQR ensemble methods
- Flags suspicious records
- Exports anomalies to quarantine folder

### 4. **Load** (`load.py`)
- Writes clean data to databases or files
- Updates target data warehouse
- Logs load statistics

### 5. **Reporting** (`report.py`)
- Generates HTML reports with visualizations
- Includes data quality metrics
- Logs execution summary

### 6. **Visualization** (`visualize.py`)
- Creates interactive charts (Plotly)
- Generates anomaly score distributions
- Produces dashboard widgets

## 🔧 Configuration

Edit `config/config.yaml`:

```yaml
pipeline:
  batch_size: 1000
  timeout_seconds: 300

extract:
  source: "data/sample_data.csv"
  delimiter: ","

transform:
  enable_validation: true
  handle_missing: "mean"

anomaly_detection:
  z_score_threshold: 3.0
  iqr_multiplier: 1.5

load:
  destination: "data/processed_output.csv"
```

## 📈 Outputs

### Generated Files

- **Reports**: `reports/report_YYYYMMDD_HHMMSS.html`
- **Charts**: `charts/anomaly_scores.html`
- **Processed Data**: `data/processed_output.csv`
- **Quarantined Data**: `data/quarantine_YYYYMMDD_HHMMSS.csv`
- **Logs**: `logs/pipeline.log`

## 📊 Dashboard Features

The Streamlit dashboard provides:

- **KPIs**: Total records, processed count, anomalies detected
- **Data Quality Metrics**: Completeness, validity, timeliness
- **Anomaly Analysis**: Distribution charts, outlier details
- **Processing Timeline**: Execution duration per stage
- **Data Preview**: Sample of processed records
- **Download Options**: Export reports and data

## 🧪 Testing

Run unit tests:
```bash
pytest tests/
```

## 📝 Logging

Logs are written to `logs/pipeline.log` with levels:
- `DEBUG`: Detailed execution trace
- `INFO`: Pipeline milestones
- `WARNING`: Non-critical issues
- `ERROR`: Failures and exceptions

## 🐛 Troubleshooting

### Pipeline fails at extraction
- Check data source path in `config.yaml`
- Verify file permissions and format
- Review logs: `logs/pipeline.log`

### Streamlit dashboard won't load
- Ensure all dependencies are installed
- Try: `streamlit cache clear`
- Check port 8501 is available

### Memory issues with large datasets
- Reduce `batch_size` in config
- Enable data filtering in extraction
- Use chunked processing

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | 2.1.4 | Data manipulation |
| numpy | 1.26.2 | Numerical computing |
| sqlalchemy | 2.0.25 | Database ORM |
| scipy | 1.11.4 | Statistical analysis |
| plotly | | Interactive visualizations |
| streamlit | | Web dashboard framework |
| pyyaml | 6.0.1 | Configuration parsing |
| schedule | 1.2.1 | Task scheduling |

See `requirements.txt` for complete list.

## 🚀 Future Enhancements

- [ ] Machine learning-based anomaly detection
- [ ] Incremental/streaming data processing
- [ ] Multi-source data federation
- [ ] Advanced scheduling and orchestration
- [ ] Data lineage tracking
- [ ] Performance optimization

## 📄 License

[Add your license here]

## 👥 Contributing

Contributions welcome! Please:
1. Create a feature branch
2. Make your changes
3. Add tests
4. Submit a pull request

## 📧 Support

For issues or questions, please open a GitHub issue or contact the maintainers.

---

**Built with ❤️ for data-driven organizations**
