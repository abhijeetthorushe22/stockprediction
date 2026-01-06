# Stock Price Prediction Using Transformer and Time2Vec

A deep learning project for predicting stock prices using Transformer architecture with Time2Vec temporal encoding. This project includes a complete web application with Flask backend, HTML/CSS/JavaScript frontend, and SQLite database.

## 🎯 Project Overview

This project implements a hybrid deep learning model that combines:

- **Time2Vec Encoding**: Temporal encoding with sine/cosine transformations for periodic patterns
- **Transformer Architecture**: Multi-head self-attention mechanism with 6 encoder layers
- **End-to-End Pipeline**: Data fetching → Preprocessing → Model Training → Prediction → Web Interface

## 📋 Features

- **Real-time Data Fetching**: Fetches stock data from Yahoo Finance API
- **Advanced ML Model**: Transformer with Time2Vec encoding for temporal feature extraction
- **Web Interface**: User-friendly Flask web application
- **Interactive Charts**: Plotly-based visualization of stock prices and predictions
- **Database Storage**: SQLite database for storing predictions and historical data
- **RESTful API**: Flask API endpoints for predictions and data retrieval

## 🛠️ Tech Stack

### Backend

- **Flask** (Python) - Web framework
- **PyTorch** - Deep learning framework
- **NumPy, Pandas** - Data processing
- **Scikit-learn** - Data preprocessing
- **yfinance** - Yahoo Finance API integration
- **SQLite** - Database

### Frontend

- **HTML, CSS, JavaScript** - Web interface
- **Plotly** - Interactive charts

### ML Libraries

- **PyTorch** - Neural network implementation
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation
- **Scikit-learn** - Data scaling and preprocessing

## 📁 Project Structure

```
stockprediction/
├── app.py                      # Flask backend application
├── train.py                    # Model training script
├── config.py                   # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── data/                       # Data storage directory
├── models/                     # Trained models directory
├── logs/                       # Training logs directory
├── results/                    # Results directory
├── templates/                  # HTML templates
│   └── index.html             # Main web page
├── static/                     # Static files
│   ├── style.css              # CSS styles
│   └── script.js              # JavaScript code
├── src/                        # Source code
│   ├── models/                # ML models
│   │   ├── __init__.py
│   │   ├── time2vec.py        # Time2Vec implementation
│   │   └── transformer.py     # Transformer model
│   ├── data/                  # Data processing
│   │   ├── __init__.py
│   │   └── data_loader.py     # Data loading and preprocessing
│   ├── services/              # Services
│   │   ├── __init__.py
│   │   └── predictor.py       # Prediction service
│   └── database/              # Database utilities
│       ├── __init__.py
│       └── db.py              # SQLite database operations
└── stock_predictions.db       # SQLite database file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd stockprediction
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train the Model

Before using the web application, you need to train a model for your desired stock ticker:

```bash
python train.py AAPL
```

Replace `AAPL` with your desired stock ticker symbol (e.g., GOOGL, MSFT, TSLA).

The training process will:

- Fetch historical data from Yahoo Finance
- Preprocess and normalize the data
- Train the Transformer model with Time2Vec encoding
- Save the trained model and scaler to the `models/` directory

### Step 4: Run the Flask Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## 📖 Usage

### Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Enter a stock ticker symbol (e.g., AAPL, GOOGL, MSFT)
3. Click "Predict Price" to get the next day's price prediction
4. Click "Load History" to view historical stock data
5. View interactive charts showing stock prices and predictions

### API Endpoints

#### 1. Predict Stock Price

```bash
POST /api/predict
Content-Type: application/json

{
    "ticker": "AAPL"
}
```

Response:

```json
{
  "success": true,
  "ticker": "AAPL",
  "predicted_price": 150.25,
  "current_price": 148.5,
  "prediction_date": "2024-01-15",
  "price_change": 1.75,
  "price_change_percent": 1.18
}
```

#### 2. Get Historical Data

```bash
GET /api/history?ticker=AAPL&days=60
```

#### 3. Get Predictions

```bash
GET /api/predictions?ticker=AAPL&limit=10
```

#### 4. Health Check

```bash
GET /api/health
```

## 🔧 Configuration

Edit `config.py` to customize:

- **Model Parameters**: `D_MODEL`, `N_HEAD`, `N_LAYER`, etc.
- **Training Parameters**: `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS`
- **Data Parameters**: `SEQUENCE_LENGTH`, `FEATURES`
- **Flask Configuration**: `FLASK_HOST`, `FLASK_PORT`

## 📊 Model Architecture

### Time2Vec Encoding

- Encodes temporal information using sine/cosine transformations
- Captures periodic patterns in time series data
- Learnable parameters for adaptive temporal encoding

### Transformer Encoder

- 6 encoder layers with multi-head self-attention
- 8 attention heads per layer
- Feedforward network with GELU activation
- Residual connections and layer normalization

### Output Layer

- Fully connected layers for price prediction
- Single output value (next day's closing price)

## 🎯 Input/Output

### Input

- Historical stock price data (past 60 days)
- Features: Opening Price, Closing Price, High Price, Low Price, Trading Volume
- Date/Timestamp in sequential time-series format

### Output

- Predicted stock price for the next day (closing price)
- Single numerical value

## 📈 Performance Metrics

The model is evaluated using:

- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)
- **RMSE** (Root Mean Square Error)

## 🔄 Project Flow

1. **User Input** → Stock Ticker (Frontend)
2. **Flask Backend** → Receives request
3. **Yahoo Finance API** → Fetches historical data
4. **Data Preprocessing** → Normalization + Sequencing (60 days)
5. **Time2Vec Encoding** → Periodic embedding
6. **Transformer Model** → Self-attention mechanism
7. **Price Prediction** → Next day closing price
8. **SQLite Database** → Store prediction result
9. **Backend Response** → Return prediction
10. **Frontend Display** → Chart + Prediction

## 🗄️ Database Schema

### predictions table

- `id`: Primary key
- `ticker`: Stock ticker symbol
- `prediction_date`: Date of prediction
- `predicted_price`: Predicted price
- `actual_price`: Actual price (if available)
- `created_at`: Timestamp
- `model_version`: Model version
- `metadata`: Additional metadata (JSON)

### historical_data table

- `id`: Primary key
- `ticker`: Stock ticker symbol
- `date`: Date
- `open_price`, `high_price`, `low_price`, `close_price`: OHLC data
- `volume`: Trading volume
- `created_at`: Timestamp

## 🐛 Troubleshooting

### Model Not Found Error

If you get a "Model not found" error, make sure to train the model first:

```bash
python train.py <TICKER>
```

### Yahoo Finance API Issues

If data fetching fails, check your internet connection and try again. Yahoo Finance API may have rate limits.

### Port Already in Use

If port 5000 is already in use, change it in `config.py`:

```python
FLASK_PORT = 5001  # or any other available port
```

## 📝 License

This project is open source and available under the MIT License.

## 👥 Authors

- Jae Yoo Lee
- Seong Joon Yoo

## 🙏 Acknowledgments

- Based on research paper: "Stock Price Prediction Using Transformer and Time2Vec"
- Yahoo Finance for providing stock data API
- PyTorch community for excellent deep learning framework

## 📧 Contact

For questions or issues, please open an issue on the GitHub repository.

---

**Note**: Stock price predictions are for educational purposes only. Always do your own research before making investment decisions.
