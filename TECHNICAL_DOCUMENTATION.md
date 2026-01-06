# Technical Documentation

## Stock Price Prediction Using Transformer and Time2Vec

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Technology Stack](#technology-stack)
3. [Architecture](#architecture)
4. [Implementation Details](#implementation-details)
5. [Machine Learning Model](#machine-learning-model)
6. [Deployment](#deployment)
7. [Challenges and Solutions](#challenges-and-solutions)
8. [Future Improvements](#future-improvements)
9. [Line-by-Line Code Explanation](#line-by-line-code-explanation)
10. [Appendix](#appendix)

---

## Project Overview

### Purpose

The Stock Price Prediction system is a deep learning-based web application that predicts next-day stock closing prices using advanced Transformer architecture combined with Time2Vec temporal encoding. The system provides real-time predictions through an intuitive web interface and RESTful API.

### Goals

- **Accurate Predictions**: Leverage state-of-the-art deep learning techniques to predict stock prices with improved accuracy
- **User-Friendly Interface**: Provide an accessible web interface for non-technical users
- **Scalability**: Support multiple stock tickers with individual trained models
- **Real-Time Data**: Integrate with Yahoo Finance API for up-to-date market data
- **Educational Value**: Demonstrate the application of Transformer architecture to financial time series

### Target Users

- **Financial Analysts**: Professionals seeking AI-powered price predictions
- **Researchers**: Academics studying time series forecasting and Transformer models
- **Developers**: Software engineers learning deep learning and web application development
- **Investors**: Individual investors exploring predictive analytics (for educational purposes)

---

## Technology Stack

### Backend Technologies

- **Python 3.8+**: Core programming language
- **Flask 2.3.0+**: Lightweight web framework for RESTful API and web server
- **Flask-CORS 4.0.0+**: Cross-origin resource sharing support
- **PyTorch 2.0.0+**: Deep learning framework for model implementation and training
- **NumPy 1.24.0+**: Numerical computing and array operations
- **Pandas 2.0.0+**: Data manipulation and analysis
- **Scikit-learn 1.3.0+**: Data preprocessing (MinMaxScaler) and utilities
- **yfinance 0.2.0+**: Yahoo Finance API integration for stock data fetching
- **SQLite3**: Built-in Python database for storing predictions and historical data

### Frontend Technologies

- **HTML5**: Structure and semantic markup
- **CSS3**: Styling and responsive design
- **JavaScript (ES6+)**: Client-side interactivity and API communication
- **Plotly.js**: Interactive data visualization and charting library

### Machine Learning Libraries

- **PyTorch**: Neural network implementation, training, and inference
- **NumPy**: Numerical computations and tensor operations
- **Pandas**: Time series data manipulation
- **Scikit-learn**: Data normalization and preprocessing

### Development Tools

- **Git**: Version control
- **Python Virtual Environment**: Dependency isolation
- **tqdm**: Progress bars for training visualization

---

## Architecture

### System Architecture Overview

The application follows a **three-tier architecture**:

```
┌─────────────────────────────────────────────────────────────┐
│                        Client Layer                         │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Web Browser (HTML/CSS/JavaScript)                  │  │
│  │  - User Interface                                    │  │
│  │  - Plotly Charts                                     │  │
│  │  - API Communication                                 │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ↕ HTTP/REST API
┌─────────────────────────────────────────────────────────────┐
│                      Application Layer                      │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Flask Backend (app.py)                              │  │
│  │  ├── API Endpoints                                   │  │
│  │  ├── Request Handling                                │  │
│  │  └── Response Formatting                             │  │
│  └──────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Service Layer                                       │  │
│  │  ├── StockPredictor (prediction service)            │  │
│  │  ├── StockDataLoader (data fetching/preprocessing)  │  │
│  │  └── StockPredictionDB (database operations)        │  │
│  └──────────────────────────────────────────────────────┘  │
┌─────────────────────────────────────────────────────────────┐
│                        Data Layer                            │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Machine Learning Model                             │  │
│  │  ├── StockTransformer (Transformer architecture)   │  │
│  │  ├── Time2Vec (Temporal encoding)                   │  │
│  │  └── Trained Models (.pth files)                    │  │
│  └──────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  External APIs                                       │  │
│  │  └── Yahoo Finance API (yfinance)                    │  │
│  └──────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Database                                             │  │
│  │  └── SQLite (stock_predictions.db)                    │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Component Architecture

#### 1. **Frontend Components**

- **index.html**: Main user interface with input forms and result display
- **script.js**: Client-side logic for API communication and chart rendering
- **style.css**: Responsive styling and UI design

#### 2. **Backend Services**

- **app.py**: Flask application with route handlers
- **predictor.py**: Prediction service that loads models and makes forecasts
- **data_loader.py**: Data fetching, preprocessing, and feature engineering
- **db.py**: Database operations for storing predictions

#### 3. **ML Model Components**

- **transformer.py**: Transformer encoder architecture
- **time2vec.py**: Time2Vec temporal encoding implementation

### Data Flow Architecture

```
User Input (Ticker)
    ↓
Flask API Endpoint (/api/predict)
    ↓
StockPredictor Service
    ↓
StockDataLoader → Yahoo Finance API
    ↓
Data Preprocessing (Normalization, Sequencing)
    ↓
Trained Model Inference (Transformer + Time2Vec)
    ↓
Post-processing (Inverse Transform, Bias Correction)
    ↓
Database Storage (SQLite)
    ↓
JSON Response → Frontend
    ↓
Chart Visualization (Plotly)
```

---

## Implementation Details

### Backend Setup and APIs

#### Flask Application Initialization

```python
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from config import Config
from src.database.db import StockPredictionDB

app = Flask(__name__,
            template_folder=Config.TEMPLATES_DIR,
            static_folder=Config.STATIC_DIR)
CORS(app)  # Enable cross-origin requests

# Initialize database connection
db = StockPredictionDB()
```

#### API Endpoints

##### 1. **GET /** - Web Interface

- **Purpose**: Serve the main HTML page
- **Response**: Rendered HTML template

```python
@app.route('/')
def index():
    return render_template('index.html')
```

##### 2. **POST /api/predict** - Price Prediction

- **Purpose**: Predict next-day stock price
- **Request Body**:

```json
{
  "ticker": "AAPL"
}
```

- **Response**:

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

**Implementation**:

```python
@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    ticker = data.get('ticker', '').upper()

    # Lazy import to avoid heavy dependencies at startup
    from src.services.predictor import StockPredictor
    predictor = StockPredictor(ticker)
    result = predictor.predict()

    # Save to database
    db.save_prediction(
        ticker=ticker,
        predicted_price=result['predicted_price'],
        prediction_date=result['prediction_date'],
        model_version='1.0',
        metadata=result
    )

    return jsonify({'success': True, **result})
```

##### 3. **GET /api/history** - Historical Data

- **Purpose**: Retrieve historical stock price data
- **Query Parameters**: `ticker` (required), `days` (optional, default: 60)
- **Response**: Array of historical price records

##### 4. **GET /api/predictions** - Past Predictions

- **Purpose**: Retrieve stored predictions from database
- **Query Parameters**: `ticker` (required), `limit` (optional, default: 10)

##### 5. **POST /api/train** - Model Training

- **Purpose**: Train a new model for a stock ticker (runs in background thread)
- **Request Body**: `{"ticker": "AAPL"}`
- **Response**: Training status message

##### 6. **GET /api/health** - Health Check

- **Purpose**: Server health monitoring
- **Response**: Status and timestamp

##### 7. **GET /api/stocks** - Available Stocks

- **Purpose**: List all supported stocks and their training status
- **Response**: Array of stock objects with model availability flags

### Frontend Components and Routing

#### HTML Structure (`templates/index.html`)

The frontend is a single-page application (SPA) with the following structure:

```html
<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <title>Stock Price Prediction</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  </head>
  <body>
    <div class="container">
      <!-- Input Section -->
      <div class="input-section">
        <select id="ticker-select">
          ...
        </select>
        <input id="ticker-input" type="text" />
        <button id="predict-btn">Predict Price</button>
        <button id="load-history-btn">Load History</button>
        <button id="train-btn">Train Model</button>
      </div>

      <!-- Prediction Results -->
      <div id="prediction-result">...</div>

      <!-- Chart Container -->
      <div id="chart-container">
        <div id="stock-chart"></div>
      </div>
    </div>
    <script src="{{ url_for('static', filename='script.js') }}"></script>
  </body>
</html>
```

#### JavaScript Implementation (`static/script.js`)

**Key Functions**:

1. **API Communication**:

```javascript
const API_BASE_URL = "http://localhost:5000/api";

async function handlePredict() {
  const ticker = tickerInput.value.trim().toUpperCase();
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticker: ticker }),
  });
  const data = await response.json();
  displayPrediction(data);
}
```

2. **Chart Rendering with Plotly**:

```javascript
function displayChart(historyData, ticker) {
  const traces = [
    {
      x: dates,
      y: closes,
      type: "scatter",
      mode: "lines",
      name: "Closing Price",
    },
    // ... additional traces
  ];

  Plotly.newPlot("stock-chart", traces, layout, {
    responsive: true,
    displayModeBar: true,
  });
}
```

3. **Dynamic Stock Loading**:

```javascript
async function loadStocks() {
  const response = await fetch(`${API_BASE_URL}/stocks`);
  const data = await response.json();
  // Populate dropdown with available stocks
}
```

### Database Schema and Integration

#### SQLite Database Schema

The application uses SQLite with two main tables:

##### 1. **predictions** Table

```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    prediction_date TEXT NOT NULL,
    predicted_price REAL NOT NULL,
    actual_price REAL,
    created_at TEXT NOT NULL,
    model_version TEXT,
    metadata TEXT
);
```

**Fields**:

- `id`: Primary key (auto-increment)
- `ticker`: Stock ticker symbol (e.g., "AAPL")
- `prediction_date`: Date for which prediction was made
- `predicted_price`: Model's predicted price
- `actual_price`: Actual price (updated later for accuracy tracking)
- `created_at`: Timestamp of prediction
- `model_version`: Model version identifier
- `metadata`: JSON string with additional prediction details

##### 2. **historical_data** Table

```sql
CREATE TABLE IF NOT EXISTS historical_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open_price REAL,
    high_price REAL,
    low_price REAL,
    close_price REAL,
    volume INTEGER,
    created_at TEXT NOT NULL,
    UNIQUE(ticker, date)
);
```

**Fields**:

- `id`: Primary key
- `ticker`: Stock ticker symbol
- `date`: Trading date
- `open_price`, `high_price`, `low_price`, `close_price`: OHLC data
- `volume`: Trading volume
- `created_at`: Record creation timestamp
- **Unique Constraint**: `(ticker, date)` prevents duplicate entries

#### Database Operations (`src/database/db.py`)

**Key Methods**:

```python
class StockPredictionDB:
    def __init__(self, db_path=None):
        self.db_path = db_path or os.path.join(Config.BASE_DIR, Config.DB_NAME)
        self.init_database()

    def save_prediction(self, ticker, predicted_price, actual_price=None,
                       prediction_date=None, model_version=None, metadata=None):
        """Save prediction to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions
            (ticker, prediction_date, predicted_price, actual_price,
             created_at, model_version, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (ticker, prediction_date, predicted_price, actual_price,
              datetime.now().isoformat(), model_version,
              json.dumps(metadata) if metadata else None))
        conn.commit()
        conn.close()

    def get_predictions(self, ticker, limit=10):
        """Retrieve recent predictions for a ticker"""
        # Implementation...

    def save_historical_data(self, ticker, data):
        """Save historical stock data"""
        # Implementation...
```

### Authentication and Authorization Mechanisms

**Current Status**: The application does not implement authentication or authorization. All endpoints are publicly accessible.

**Future Implementation Considerations**:

- API key authentication for production deployments
- User session management for web interface
- Role-based access control (admin, user, guest)
- Rate limiting to prevent API abuse

### Real-Time Features

The application includes the following real-time capabilities:

1. **Real-Time Data Fetching**:

   - Yahoo Finance API integration for live stock data
   - Automatic data refresh on prediction requests

2. **Background Training**:

   - Model training runs in background threads
   - Non-blocking API responses during training

3. **Dynamic Chart Updates**:
   - Plotly charts update in real-time with new predictions
   - Interactive chart features (zoom, pan, hover)

---

## Machine Learning Model

### Model Type

**Regression Model**: The model predicts a continuous numerical value (next-day closing stock price). This is a **time series forecasting** problem using **supervised learning**.

### Model Architecture: Transformer with Time2Vec

The model combines two key components:

1. **Time2Vec Encoding**: Temporal feature extraction
2. **Transformer Encoder**: Self-attention mechanism for sequence modeling

#### Architecture Diagram

```
Input: (batch_size, seq_len=90, n_features=15)
    ↓
Feature Embedding: Linear(n_features → d_model - time2vec_dim)
    ↓
Time2Vec Encoding: (seq_len → time2vec_dim)
    ↓
Concatenate: [Feature Embedding, Time2Vec] → (batch_size, seq_len, d_model=256)
    ↓
Positional Encoding: Sinusoidal positional encoding
    ↓
Transformer Encoder (8 layers):
    ├── Multi-Head Self-Attention (8 heads)
    ├── Feedforward Network (d_ff=1024)
    ├── Residual Connections
    └── Layer Normalization
    ↓
Attention Pooling: Multi-head attention on last timestep
    ↓
Fully Connected Layers:
    ├── Linear(d_model → d_ff)
    ├── GELU Activation
    ├── Dropout (0.15)
    ├── Linear(d_ff → d_ff/2)
    ├── GELU Activation
    ├── Dropout (0.15)
    ├── Linear(d_ff/2 → d_ff/4)
    ├── GELU Activation
    ├── Dropout (0.15)
    └── Linear(d_ff/4 → 1)
    ↓
Output: (batch_size, 1) - Predicted closing price
```

### Time2Vec Implementation

**Time2Vec** encodes temporal information using learnable periodic functions:

```python
class Time2Vec(nn.Module):
    def __init__(self, embed_dim):
        super(Time2Vec, self).__init__()
        self.embed_dim = embed_dim
        # Linear term: ω₀ * τ + φ₀
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.randn(1))
        # Periodic terms: sin(ωᵢ * τ + φᵢ) for i=1 to k
        self.w = nn.Parameter(torch.randn(embed_dim - 1))
        self.b = nn.Parameter(torch.randn(embed_dim - 1))

    def forward(self, x):
        # Linear term
        linear = self.w0 * x + self.b0
        # Periodic terms
        periodic = torch.sin(x.unsqueeze(-1) * self.w + self.b)
        # Concatenate
        return torch.cat([linear.unsqueeze(-1), periodic], dim=-1)
```

**Formula**:

```
t2v(τ)[i] = {
    ω₀ * τ + φ₀,           if i = 0
    sin(ωᵢ * τ + φᵢ),       if 1 ≤ i ≤ k
}
```

Where:

- `τ`: Time index
- `k`: Dimension of periodic encoding (time2vec_dim - 1)
- `ωᵢ, φᵢ`: Learnable parameters

### Transformer Encoder Implementation

```python
class StockTransformer(nn.Module):
    def __init__(self, n_features, d_model=256, n_head=8, n_layers=8,
                 d_ff=1024, dropout=0.15, seq_len=90, time2vec_dim=128):
        super(StockTransformer, self).__init__()

        # Feature embedding
        self.feature_embedding = nn.Linear(n_features, d_model - time2vec_dim)

        # Time2Vec encoding
        self.time2vec = Time2Vec(embed_dim=time2vec_dim)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, seq_len)

        # Transformer encoder layers
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=n_layers
        )

        # Attention pooling
        self.attention_pool = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )

        # Output layers
        self.fc_layers = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, d_ff // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 4, 1)
        )
```

### Dataset Used and Preprocessing Steps

#### Data Source

- **Yahoo Finance API** via `yfinance` library
- **Date Range**: 2010-01-01 to present (configurable)
- **Frequency**: Daily stock prices

#### Input Features

**Base Features** (5):

1. Open Price
2. High Price
3. Low Price
4. Close Price
5. Volume

**Technical Indicators** (10, if enabled):

1. RSI (Relative Strength Index) - 14 period
2. MACD (Moving Average Convergence Divergence)
3. MACD Signal
4. MACD Histogram
5. MA_Short (10-day Moving Average)
6. MA_Long (30-day Moving Average)
7. Price_Change (Percentage change)
8. High_Low_Ratio
9. Volume_Ratio (Volume to 20-day average)
10. BB_Width (Bollinger Bands width)

**Total Features**: 15 (5 base + 10 technical indicators)

#### Preprocessing Pipeline

```python
class StockDataLoader:
    def fetch_data(self):
        """Fetch data from Yahoo Finance"""
        stock = yf.Ticker(self.ticker)
        df = stock.history(start=self.start_date, end=self.end_date)
        return df

    def preprocess_data(self, df):
        """Preprocess and normalize data"""
        # 1. Add technical indicators
        if Config.USE_TECHNICAL_INDICATORS:
            df = self._add_technical_indicators(df)

        # 2. Extract features
        features = df[feature_cols].values

        # 3. Normalize using MinMaxScaler
        features_normalized = self.feature_scaler.fit_transform(features)

        # 4. Create sequences (sliding window)
        X, y = self._create_sequences(features_normalized, seq_len=90)

        return X, y, self.feature_scaler
```

**Preprocessing Steps**:

1. **Data Fetching**: Retrieve historical data from Yahoo Finance
2. **Technical Indicators**: Calculate RSI, MACD, moving averages, etc.
3. **Normalization**: MinMaxScaler scales all features to [0, 1] range
4. **Sequence Creation**: Create sliding windows of 90 days
5. **Target Extraction**: Extract next day's closing price as target
6. **Train/Val/Test Split**: 80% train, 10% validation, 10% test

**Sequence Creation**:

```python
def _create_sequences(self, data, seq_len):
    X, y = [], []
    close_idx = Config.FEATURES.index('Close')

    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])  # Past 90 days
        y.append(data[i, close_idx])  # Next day's close price

    return np.array(X), np.array(y)
```

### Training Process

#### Training Configuration (`config.py`)

```python
# Model Configuration
D_MODEL = 256              # Model dimension
N_HEAD = 8                 # Attention heads
N_LAYER = 8                # Transformer layers
D_FF = 1024                # Feedforward dimension
DROPOUT = 0.15             # Dropout rate
SEQUENCE_LENGTH = 90       # Input sequence length
TIME2VEC_DIM = 128         # Time2Vec encoding dimension

# Training Configuration
BATCH_SIZE = 64            # Batch size
LEARNING_RATE = 3e-5       # Learning rate
EPOCHS = 150               # Maximum epochs
PATIENCE = 15              # Early stopping patience
WEIGHT_DECAY = 1e-4        # L2 regularization
GRADIENT_CLIP = 1.0        # Gradient clipping threshold

# Loss Function
USE_WEIGHTED_LOSS = True
UNDERESTIMATION_PENALTY = 2.5  # Penalty for underestimation
```

#### Loss Function

**Weighted MSE Loss with Underestimation Penalty**:

```python
def weighted_loss(pred, target):
    base = nn.MSELoss()(pred, target)
    # Penalty for underestimation
    underestimation = torch.clamp(target - pred, min=0)
    penalty = Config.UNDERESTIMATION_PENALTY * torch.mean(underestimation ** 2)
    return base + penalty
```

**Rationale**: Stock price underestimation is penalized more heavily to encourage conservative predictions.

#### Training Loop

```python
def train_model(ticker, save_model=True):
    # 1. Load and preprocess data
    data_loader = StockDataLoader(ticker)
    df = data_loader.fetch_data()
    X, y, scaler = data_loader.preprocess_data(df)

    # 2. Split data
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)

    # 3. Initialize model
    model = StockTransformer(
        n_features=n_features,
        d_model=Config.D_MODEL,
        n_head=Config.N_HEAD,
        n_layers=Config.N_LAYER,
        d_ff=Config.D_FF,
        dropout=Config.DROPOUT,
        seq_len=Config.SEQUENCE_LENGTH,
        time2vec_dim=Config.TIME2VEC_DIM
    ).to(Config.DEVICE)

    # 4. Setup optimizer and scheduler
    optimizer = optim.Adam(model.parameters(),
                          lr=Config.LEARNING_RATE,
                          weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # 5. Training loop
    for epoch in range(Config.EPOCHS):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRADIENT_CLIP)
            optimizer.step()

        # Validation
        model.eval()
        val_loss = evaluate(val_loader)
        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch)
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                break
```

#### Training Features

1. **Resume Training**: Checkpoint system allows resuming from saved state
2. **Early Stopping**: Prevents overfitting by stopping when validation loss plateaus
3. **Learning Rate Scheduling**: Reduces learning rate when validation loss plateaus
4. **Gradient Clipping**: Prevents exploding gradients
5. **Model Checkpointing**: Saves best model based on validation loss

### Evaluation Metrics

The model is evaluated using three metrics:

1. **MAE (Mean Absolute Error)**:

   ```
   MAE = (1/n) * Σ|y_pred - y_actual|
   ```

   Measures average prediction error in dollars.

2. **MAPE (Mean Absolute Percentage Error)**:

   ```
   MAPE = (1/n) * Σ|(y_pred - y_actual) / y_actual| * 100
   ```

   Measures average percentage error.

3. **RMSE (Root Mean Square Error)**:
   ```
   RMSE = √[(1/n) * Σ(y_pred - y_actual)²]
   ```
   Penalizes larger errors more heavily.

**Example Output**:

```
Test Results:
Test Loss: 0.001234
MAE: $2.45
MAPE: 1.65%
RMSE: $3.12
```

### Model Integration into Application

#### Prediction Pipeline

```python
class StockPredictor:
    def __init__(self, ticker):
        self.ticker = ticker
        self._load_model()  # Load trained model and scaler

    def predict(self):
        # 1. Fetch latest data
        data_loader = StockDataLoader(self.ticker)
        data_loader.feature_scaler = self.scaler
        df = data_loader.fetch_data()

        # 2. Prepare prediction sequence (last 90 days)
        sequence = data_loader.prepare_prediction_data(df, seq_len=90)

        # 3. Convert to tensor
        X = torch.FloatTensor(sequence).to(self.device)

        # 4. Model inference
        with torch.no_grad():
            prediction_normalized = self.model(X).cpu().numpy()[0, 0]

        # 5. Inverse transform to original scale
        predicted_price = data_loader.inverse_transform(prediction_normalized)

        # 6. Bias correction
        recent_trend = calculate_trend(df['Close'].tail(10))
        predicted_price = predicted_price * (1 + recent_trend * 0.4)

        # 7. Calibration (if prediction is too low)
        if predicted_price < latest_price * 0.95:
            calibration_factor = 1.02 + min(0.01, ...)
            predicted_price = predicted_price * calibration_factor

        return {
            'predicted_price': predicted_price,
            'current_price': latest_price,
            'price_change': predicted_price - latest_price,
            'price_change_percent': ((predicted_price - latest_price) / latest_price) * 100
        }
```

#### Model Loading

```python
def _load_model(self):
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=self.device)

    # Initialize model with saved configuration
    self.model = StockTransformer(**checkpoint['config']).to(self.device)

    # Load weights
    self.model.load_state_dict(checkpoint['model_state_dict'])
    self.model.eval()

    # Load scaler
    data_loader = StockDataLoader(self.ticker)
    data_loader.load_scaler(scaler_path)
    self.scaler = data_loader.feature_scaler
```

---

## Deployment

### Current Deployment Status

The application is designed for **local development** and can be deployed to production with minimal modifications.

### Deployment Options

#### 1. **Local Development**

```bash
# Activate virtual environment
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Run Flask app
python app.py
# or
python run.py
```

**Access**: `http://localhost:5000`

#### 2. **Production Deployment (Recommended)**

##### Option A: Cloud Platforms

**Heroku**:

```bash
# Add Procfile
web: gunicorn app:app

# Deploy
git push heroku main
```

**AWS EC2 / Google Cloud / Azure**:

- Use Gunicorn or uWSGI as WSGI server
- Configure Nginx as reverse proxy
- Set up SSL certificates
- Use process manager (systemd, supervisor)

**Docker Deployment**:

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
```

##### Option B: WSGI Server (Gunicorn)

```bash
# Install Gunicorn
pip install gunicorn

# Run with Gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

**Configuration**:

- `-w 4`: 4 worker processes
- `-b 0.0.0.0:5000`: Bind to all interfaces on port 5000

##### Option C: Nginx Reverse Proxy

**Nginx Configuration** (`/etc/nginx/sites-available/stockprediction`):

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Environment Variables

Create `.env` file for production:

```env
FLASK_ENV=production
FLASK_DEBUG=False
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
DATABASE_URL=sqlite:///stock_predictions.db
```

### Database Migration

For production, consider migrating from SQLite to:

- **PostgreSQL**: Better for concurrent access
- **MySQL**: Widely supported
- **MongoDB**: Document-based alternative

### Model Storage

- **Local Storage**: Models stored in `models/` directory
- **Cloud Storage**: Consider AWS S3, Google Cloud Storage for model files
- **CDN**: Serve model files via CDN for faster access

### Monitoring and Logging

**Recommended Tools**:

- **Application Monitoring**: Sentry, New Relic
- **Logging**: Python logging module, ELK Stack
- **Performance**: APM tools for response time tracking

---

## Challenges and Solutions

### Challenge 1: Model Underestimation

**Problem**: Initial models consistently predicted lower prices than actual values.

**Root Causes**:

- MSE loss function favors conservative predictions
- Inverse transform using dummy arrays caused scaling issues
- Lack of bias correction

**Solutions Implemented**:

1. **Improved Inverse Transform**:

```python
# Before: Using dummy array
dummy = np.zeros((1, n_features))
dummy[0, close_idx] = scaled_value
original = scaler.inverse_transform(dummy)[0, close_idx]

# After: Direct calculation
scaler_min = self.feature_scaler.data_min_[close_idx]
scaler_max = self.feature_scaler.data_max_[close_idx]
original = scaler_min + scaled_value * (scaler_max - scaler_min)
```

2. **Weighted Loss Function**:

```python
def weighted_loss(pred, target):
    base = nn.MSELoss()(pred, target)
    underestimation = torch.clamp(target - pred, min=0)
    penalty = 2.5 * torch.mean(underestimation ** 2)
    return base + penalty
```

3. **Bias Correction**:

```python
# Trend-based adjustment
recent_trend = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
trend_adjustment = recent_trend * 0.4
predicted_price = predicted_price * (1 + trend_adjustment)

# Calibration for systematic underestimation
if predicted_price < latest_price * 0.95:
    calibration_factor = 1.02 + min(0.01, ...)
    predicted_price = predicted_price * calibration_factor
```

**Result**: Predictions are now closer to actual prices with reduced systematic bias.

### Challenge 2: Heavy Dependencies at Startup

**Problem**: Importing PyTorch and other heavy libraries at application startup caused slow startup times.

**Solution**: Lazy imports in API endpoints

```python
@app.route('/api/predict', methods=['POST'])
def predict():
    # Lazy import - only loads when endpoint is called
    from src.services.predictor import StockPredictor
    predictor = StockPredictor(ticker)
    # ...
```

**Result**: Flask server starts quickly, dependencies load only when needed.

### Challenge 3: Model Architecture Compatibility

**Problem**: Old models used flattening, new models use attention pooling. Need backward compatibility.

**Solution**: Architecture detection and conditional loading

```python
# Detect architecture from checkpoint
state_dict_keys = checkpoint['model_state_dict'].keys()
use_attention_pool = any('attention_pool' in key for key in state_dict_keys)

# Initialize model with appropriate architecture
model = StockTransformer(
    ...,
    use_attention_pool=use_attention_pool
)
```

**Result**: System supports both old and new model architectures seamlessly.

### Challenge 4: Data Preprocessing Consistency

**Problem**: Training and prediction must use identical preprocessing to ensure model accuracy.

**Solution**:

- Save scaler with model checkpoint
- Load same scaler during prediction
- Ensure feature order matches exactly

```python
# Save scaler during training
data_loader.save_scaler(scaler_path)

# Load scaler during prediction
data_loader.load_scaler(scaler_path)
self.scaler = data_loader.feature_scaler
```

**Result**: Consistent preprocessing between training and inference.

### Challenge 5: Long Training Times

**Problem**: Training a single model takes 10-30 minutes, making batch training time-consuming.

**Solutions**:

1. **Resume Training**: Checkpoint system allows resuming from last epoch
2. **Background Training**: Training runs in background threads
3. **Early Stopping**: Reduces unnecessary training epochs
4. **GPU Support**: Automatic CUDA detection for faster training

```python
# Resume from checkpoint
if resume and os.path.exists(model_path):
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
```

**Result**: Training can be interrupted and resumed, reducing wasted computation.

---

## Future Improvements

### Short-Term Enhancements

1. **User Authentication**

   - Implement JWT-based authentication
   - User accounts for personalized predictions
   - API key management for programmatic access

2. **Enhanced Visualization**

   - Multiple chart types (candlestick, line, volume)
   - Technical indicator overlays
   - Prediction confidence intervals

3. **Model Performance Tracking**

   - Automatic accuracy calculation when actual prices are available
   - Model performance dashboard
   - A/B testing between model versions

4. **API Rate Limiting**
   - Implement rate limiting to prevent abuse
   - Usage quotas for different user tiers

### Medium-Term Enhancements

1. **Multi-Stock Portfolio Predictions**

   - Predict multiple stocks simultaneously
   - Portfolio-level analytics
   - Correlation analysis

2. **Advanced Features**

   - Sentiment analysis integration (news, social media)
   - Economic indicators integration
   - Sector and market trend analysis

3. **Real-Time Updates**

   - WebSocket support for live price updates
   - Push notifications for significant price movements
   - Real-time prediction updates

4. **Model Ensembles**
   - Combine multiple models for improved accuracy
   - Voting or weighted averaging of predictions
   - Model selection based on market conditions

### Long-Term Enhancements

1. **Scalability Improvements**

   - Microservices architecture
   - Distributed training with multiple GPUs
   - Model serving with TensorFlow Serving or TorchServe
   - Database migration to PostgreSQL or distributed database

2. **Advanced ML Techniques**

   - Reinforcement learning for trading strategies
   - Graph Neural Networks for market relationship modeling
   - Transformer variants (BERT, GPT-style) for financial text analysis
   - Transfer learning from other financial markets

3. **Production Features**

   - Kubernetes deployment for auto-scaling
   - CI/CD pipeline for automated testing and deployment
   - Comprehensive monitoring and alerting
   - Automated model retraining pipeline

4. **Research and Development**
   - Experiment with different architectures (LSTM, GRU, CNN-LSTM)
   - Hyperparameter optimization (Optuna, Ray Tune)
   - Feature engineering automation
   - Explainable AI for prediction interpretability

### Performance Optimizations

1. **Caching**

   - Cache historical data to reduce API calls
   - Redis for prediction caching
   - Model prediction caching for frequently requested tickers

2. **Database Optimization**

   - Index optimization for faster queries
   - Database connection pooling
   - Read replicas for scaling

3. **Model Optimization**
   - Model quantization for faster inference
   - ONNX conversion for cross-platform deployment
   - TensorRT optimization for NVIDIA GPUs

---

## Line-by-Line Code Explanation

This section provides a comprehensive, line-by-line explanation of the key code files in the project. This is essential for understanding how each component works and is perfect for presentations and code reviews.

---

### 1. Flask Backend Application (`app.py`)

#### File Overview

The Flask backend serves as the web server and API gateway, handling HTTP requests and coordinating between the frontend, ML models, and database.

#### Line-by-Line Breakdown

```python
# Lines 1-12: Imports and Setup
from flask import Flask, request, jsonify, render_template
# Flask: Web framework for creating the application
# request: Access incoming HTTP request data
# jsonify: Convert Python dictionaries to JSON responses
# render_template: Render HTML templates

from flask_cors import CORS
# CORS: Enable Cross-Origin Resource Sharing (allows frontend to call API)

import os, traceback, datetime
# os: File system operations
# traceback: Error stack traces
# datetime: Date/time handling

from config import Config
# Import project configuration (model params, paths, etc.)

from src.database.db import StockPredictionDB
# Import database class for storing predictions
```

```python
# Lines 14-20: Flask Application Initialization
app = Flask(__name__,
            template_folder=Config.TEMPLATES_DIR,
            static_folder=Config.STATIC_DIR)
# Create Flask app instance
# template_folder: Where HTML templates are stored (templates/)
# static_folder: Where static files are stored (static/)

CORS(app)
# Enable CORS for all routes (allows frontend from different origins)

db = StockPredictionDB()
# Initialize database connection (creates SQLite database if needed)
```

```python
# Lines 23-26: Home Route
@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')
# @app.route('/'): Decorator maps URL '/' to this function
# When user visits http://localhost:5000/, this function runs
# render_template: Loads and returns index.html from templates/
```

```python
# Lines 29-89: Prediction API Endpoint
@app.route('/api/predict', methods=['POST'])
# Route decorator: URL is '/api/predict', only accepts POST requests
# POST: Used for sending data (ticker symbol) to server

def predict():
    try:
        # Lines 51-52: Extract ticker from request
        data = request.get_json()
        # request.get_json(): Parse JSON body from HTTP request
        # Example: {"ticker": "AAPL"}

        ticker = data.get('ticker', '').upper()
        # .get('ticker', ''): Get 'ticker' key, default to empty string
        # .upper(): Convert to uppercase (AAPL, aapl, Apple all become "AAPL")

        # Lines 54-55: Validation
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400
        # If ticker is empty, return error with HTTP status 400 (Bad Request)

        # Lines 57-60: Lazy Import and Prediction
        from src.services.predictor import StockPredictor
        # Lazy import: Only import when needed (avoids loading PyTorch at startup)
        # This makes server start faster

        predictor = StockPredictor(ticker)
        # Create predictor instance (loads model and scaler)

        result = predictor.predict()
        # Call predict() method to get price prediction

        # Lines 65-73: Save to Database
        db.save_prediction(
            ticker=ticker,
            predicted_price=result['predicted_price'],
            actual_price=None,  # Will be updated later when actual price is known
            prediction_date=result['prediction_date'],
            model_version='1.0',
            metadata=result  # Store full result as JSON
        )
        # Save prediction to SQLite database for historical tracking

        # Line 75: Return Success Response
        return jsonify({'success': True, **result})
        # **result: Unpack dictionary (spreads all keys from result)
        # Returns: {"success": true, "ticker": "AAPL", "predicted_price": 150.25, ...}

    except FileNotFoundError as e:
        # Lines 77-82: Handle Missing Model
        return jsonify({
            'success': False,
            'error': f'Model not found for {ticker}. Please train the model first.',
            'message': str(e)
        }), 404
        # HTTP 404: Resource not found (model file doesn't exist)

    except Exception as e:
        # Lines 84-89: Handle Any Other Errors
        traceback.print_exc()  # Print full error to console for debugging
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
        # HTTP 500: Internal server error
```

```python
# Lines 92-150: Historical Data Endpoint
@app.route('/api/history', methods=['GET'])
# GET request: Retrieve data (no body, uses query parameters)

def get_history():
    try:
        # Lines 109-110: Get Query Parameters
        ticker = request.args.get('ticker', '').upper()
        # request.args: Access URL query parameters
        # Example: /api/history?ticker=AAPL&days=60
        # request.args.get('ticker'): Get 'ticker' parameter

        days = int(request.args.get('days', 60))
        # Get 'days' parameter, default to 60 if not provided
        # int(): Convert string to integer

        # Lines 112-113: Validation
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400

        # Lines 115-119: Fetch Data
        from src.data.data_loader import StockDataLoader
        data_loader = StockDataLoader(ticker)
        df = data_loader.fetch_data()
        # Create data loader and fetch from Yahoo Finance

        # Line 122: Get Last N Days
        df = df.tail(days)
        # .tail(days): Get last N rows (most recent days)

        # Lines 124-134: Convert to JSON Format
        history = []
        for _, row in df.iterrows():
            # df.iterrows(): Iterate over DataFrame rows
            # _: Ignore index (we don't need it)
            # row: Contains data for one day

            history.append({
                'date': row['Date'].strftime('%Y-%m-%d'),
                # .strftime(): Format date as string "2024-01-15"
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': int(row['Volume'])
                # Convert to Python native types (JSON serializable)
            })

        # Line 137: Save to Database
        db.save_historical_data(ticker, df)

        # Lines 139-143: Return Response
        return jsonify({
            'success': True,
            'ticker': ticker,
            'data': history  # List of dictionaries
        })
```

```python
# Lines 192-242: Training Endpoint
@app.route('/api/train', methods=['POST'])
def train():
    try:
        import threading
        # threading: Run training in background thread (non-blocking)

        # Lines 210-214: Get Ticker
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400

        # Lines 216-223: Background Training Function
        from train import train_model

        def train_in_background():
            try:
                train_model(ticker=ticker, save_model=True)
                # Call training function
            except Exception as e:
                print(f"Training error for {ticker}: {str(e)}")
                # Print error (won't crash main server)

        # Lines 225-228: Start Background Thread
        thread = threading.Thread(target=train_in_background)
        # Create thread object (don't run yet)
        thread.daemon = True
        # daemon=True: Thread dies when main program exits
        thread.start()
        # Start thread (training runs in background)

        # Lines 230-235: Return Immediately
        return jsonify({
            'success': True,
            'message': f'Training started for {ticker}. This may take 10-30 minutes.',
            'ticker': ticker,
            'note': 'Training is running in the background. Check back later.'
        })
        # Return immediately (don't wait for training to finish)
```

```python
# Lines 299-301: Application Entry Point
if __name__ == '__main__':
    print(f"Starting Flask server on {Config.FLASK_HOST}:{Config.FLASK_PORT}")
    app.run(host=Config.FLASK_HOST, port=Config.FLASK_PORT, debug=Config.FLASK_DEBUG)
    # if __name__ == '__main__': Only run when script is executed directly
    # app.run(): Start Flask development server
    # host='0.0.0.0': Listen on all network interfaces
    # port=5000: Listen on port 5000
    # debug=True: Enable debug mode (auto-reload on code changes)
```

---

### 2. Model Training Script (`train.py`)

#### File Overview

This script handles the complete training pipeline: data loading, model initialization, training loop, and model saving.

#### Line-by-Line Breakdown

```python
# Lines 1-16: Imports
import torch, torch.nn as nn, torch.optim as optim
# torch: PyTorch library (tensors, neural networks)
# torch.nn: Neural network layers and modules
# torch.optim: Optimizers (Adam, SGD, etc.)

from torch.utils.data import Dataset, DataLoader
# Dataset: Base class for custom datasets
# DataLoader: Batch data loading and shuffling

import numpy as np
from tqdm import tqdm
# numpy: Numerical computing
# tqdm: Progress bars for training visualization
```

```python
# Lines 19-30: Custom Dataset Class
class StockDataset(Dataset):
    """Dataset class for stock price data."""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        # Convert numpy array to PyTorch tensor (float32)
        # X: Input sequences (batch, seq_len, features)
        self.y = torch.FloatTensor(y)
        # y: Target prices (batch,)

    def __len__(self):
        return len(self.X)
        # Return number of samples (required by Dataset)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
        # Return one sample (X[idx], y[idx])
        # PyTorch DataLoader calls this automatically
```

```python
# Lines 33-48: Training Function Setup
def train_model(ticker=Config.DEFAULT_TICKER, save_model=True, resume=True):
    print(f"Training model for {ticker}...")
    print(f"Device: {Config.DEVICE}")  # 'cuda' or 'cpu'

    # Lines 45-48: Checkpoint Paths
    model_path = os.path.join(Config.MODEL_DIR, f"{ticker}_model.pth")
    # Build path: models/AAPL_model.pth
    start_epoch = 0  # Start from epoch 0 (unless resuming)
    resume_training = False  # Flag to track if resuming
```

```python
# Lines 50-58: Data Loading and Preprocessing
data_loader = StockDataLoader(ticker, Config.START_DATE, Config.END_DATE)
# Create data loader (handles Yahoo Finance API)

df = data_loader.fetch_data()
# Fetch historical stock data (pandas DataFrame)

X, y, scaler = data_loader.preprocess_data(df)
# X: Input sequences (n_samples, seq_len=90, n_features=15)
# y: Target prices (n_samples,)
# scaler: MinMaxScaler object (needed for inverse transform)

# Lines 55-58: Data Splitting
X_train, y_train, X_val, y_val, X_test, y_test = split_data(
    X, y, Config.TRAIN_SPLIT, Config.VAL_SPLIT
)
# Split into 80% train, 10% validation, 10% test
```

```python
# Lines 64-72: Create PyTorch Datasets and DataLoaders
train_dataset = StockDataset(X_train, y_train)
val_dataset = StockDataset(X_val, y_val)
test_dataset = StockDataset(X_test, y_test)
# Convert numpy arrays to PyTorch Dataset objects

train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
# DataLoader: Handles batching and shuffling
# batch_size=64: Process 64 samples at once
# shuffle=True: Randomize order each epoch (prevents overfitting)

val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
# Validation/test: No shuffling (deterministic)
```

```python
# Lines 74-93: Model Initialization
feature_cols = Config.FEATURES.copy()  # Start with base features
if Config.USE_TECHNICAL_INDICATORS:
    tech_indicators = ['RSI', 'MACD', 'MACD_Signal', ...]
    feature_cols.extend([col for col in tech_indicators if col in df.columns])
    # Add technical indicators if they exist
n_features = len(feature_cols)  # Total features (5 or 15)

model = StockTransformer(
    n_features=n_features,      # 15 features
    d_model=Config.D_MODEL,     # 256 dimensions
    n_head=Config.N_HEAD,       # 8 attention heads
    n_layers=Config.N_LAYER,    # 8 transformer layers
    d_ff=Config.D_FF,           # 1024 feedforward dimension
    dropout=Config.DROPOUT,     # 0.15 dropout rate
    seq_len=Config.SEQUENCE_LENGTH,  # 90 days
    time2vec_dim=Config.TIME2VEC_DIM,  # 128 dimensions
    use_attention_pool=True     # Use attention pooling
).to(Config.DEVICE)
# .to(Config.DEVICE): Move model to GPU if available
```

```python
# Lines 95-111: Loss Function Setup
if Config.USE_HUBER_LOSS:
    base_criterion = nn.HuberLoss(delta=Config.HUBER_DELTA)
else:
    base_criterion = nn.MSELoss()
# Choose base loss function

if Config.USE_WEIGHTED_LOSS:
    def weighted_loss(pred, target):
        base = base_criterion(pred, target)
        # Standard MSE loss

        underestimation = torch.clamp(target - pred, min=0)
        # torch.clamp(..., min=0): Only keep positive values
        # underestimation: How much we predicted below actual (0 if overestimated)

        penalty = Config.UNDERESTIMATION_PENALTY * torch.mean(underestimation ** 2)
        # Penalty = 2.5 * mean(underestimation²)
        # Penalizes predictions that are too low

        return base + penalty
        # Total loss = MSE + Penalty
    criterion = weighted_loss
else:
    criterion = base_criterion
```

```python
# Lines 113-114: Optimizer and Scheduler
optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
# Adam optimizer: Adaptive learning rate
# lr=3e-5: Learning rate (small for fine-tuning)
# weight_decay=1e-4: L2 regularization (prevents overfitting)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
# Learning rate scheduler: Reduces LR when validation loss plateaus
# mode='min': Reduce when metric stops decreasing
# factor=0.5: Multiply LR by 0.5 (halve it)
# patience=5: Wait 5 epochs before reducing
```

```python
# Lines 172-194: Training Loop
for epoch in range(start_epoch, Config.EPOCHS):
    # Loop through epochs (0 to 149)

    model.train()  # Set model to training mode (enables dropout, batch norm)
    train_loss = 0

    for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}"):
        # tqdm: Progress bar showing training progress
        # X_batch: (batch_size=64, seq_len=90, n_features=15)
        # y_batch: (batch_size=64,)

        X_batch = X_batch.to(Config.DEVICE)
        y_batch = y_batch.to(Config.DEVICE)
        # Move tensors to GPU if available

        optimizer.zero_grad()
        # Clear gradients from previous iteration

        outputs = model(X_batch)
        # Forward pass: model predicts prices
        # outputs: (batch_size=64, 1)

        loss = criterion(outputs.squeeze(), y_batch)
        # Calculate loss
        # .squeeze(): Remove dimension (64, 1) -> (64,)

        loss.backward()
        # Backward pass: Calculate gradients

        if Config.GRADIENT_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRADIENT_CLIP)
        # Gradient clipping: Prevent exploding gradients
        # Clips gradients to max norm of 1.0

        optimizer.step()
        # Update model weights using gradients

        train_loss += loss.item()
        # Accumulate loss (for averaging later)

    train_loss /= len(train_loader)
    # Average loss over all batches
    train_losses.append(train_loss)
```

```python
# Lines 196-209: Validation Phase
model.eval()  # Set to evaluation mode (disables dropout, batch norm)
val_loss = 0

with torch.no_grad():
    # torch.no_grad(): Disable gradient computation (saves memory, faster)
    for X_batch, y_batch in val_loader:
        X_batch = X_batch.to(Config.DEVICE)
        y_batch = y_batch.to(Config.DEVICE)

        outputs = model(X_batch)
        loss = criterion(outputs.squeeze(), y_batch)
        val_loss += loss.item()
        # No backward pass (no training, just evaluation)

val_loss /= len(val_loader)
val_losses.append(val_loss)

scheduler.step(val_loss)
# Update learning rate based on validation loss
```

```python
# Lines 215-254: Early Stopping and Model Saving
if val_loss < best_val_loss:
    # If validation loss improved
    best_val_loss = val_loss
    patience_counter = 0  # Reset patience counter

    if save_model:
        # Save model checkpoint
        torch.save({
            'model_state_dict': model.state_dict(),
            # model.state_dict(): All model weights and biases
            'optimizer_state_dict': optimizer.state_dict(),
            # Optimizer state (for resuming training)
            'scheduler_state_dict': scheduler.state_dict(),
            # Scheduler state
            'epoch': epoch,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'patience_counter': patience_counter,
            'config': {
                # Model configuration (needed to recreate model)
                'd_model': Config.D_MODEL,
                'n_head': Config.N_HEAD,
                # ... etc
            }
        }, model_path)

        data_loader.save_scaler(scaler_path)
        # Save scaler (needed for inverse transform during prediction)
else:
    patience_counter += 1
    if patience_counter >= Config.PATIENCE:
        print(f"Early stopping at epoch {epoch+1}")
        break
        # Stop training if no improvement for 15 epochs
```

```python
# Lines 256-294: Test Evaluation
model.eval()
test_loss = 0
predictions = []
actuals = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        loss = criterion(outputs.squeeze(), y_batch)
        test_loss += loss.item()

        predictions.extend(outputs.squeeze().cpu().numpy())
        # .cpu(): Move to CPU
        # .numpy(): Convert tensor to numpy array
        actuals.extend(y_batch.cpu().numpy())

# Calculate metrics
predictions_original = np.array([data_loader.inverse_transform(p) for p in predictions])
# Inverse transform: Convert normalized predictions back to dollar amounts
actuals_original = np.array([data_loader.inverse_transform(a) for a in actuals])

mae = np.mean(np.abs(predictions_original - actuals_original))
# Mean Absolute Error: Average prediction error in dollars

mape = np.mean(np.abs((predictions_original - actuals_original) / actuals_original)) * 100
# Mean Absolute Percentage Error: Average percentage error

rmse = np.sqrt(np.mean((predictions_original - actuals_original) ** 2))
# Root Mean Square Error: Penalizes larger errors more
```

---

### 3. Prediction Service (`src/services/predictor.py`)

#### File Overview

This service loads trained models and makes predictions on new data.

#### Line-by-Line Breakdown

```python
# Lines 17-29: Initialization
def __init__(self, ticker):
    self.ticker = ticker.upper()  # Convert to uppercase
    self.model = None  # Will hold loaded model
    self.scaler = None  # Will hold loaded scaler
    self.model_config = None  # Model configuration from checkpoint
    self.device = torch.device(Config.DEVICE)  # 'cuda' or 'cpu'
    self._load_model()  # Load model and scaler immediately
```

```python
# Lines 31-82: Model Loading
def _load_model(self):
    model_path = os.path.join(Config.MODEL_DIR, f"{self.ticker}_model.pth")
    scaler_path = os.path.join(Config.MODEL_DIR, f"{self.ticker}_scaler.pkl")

    # Lines 36-40: Check Files Exist
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found for {self.ticker}...")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found for {self.ticker}...")

    # Lines 42-44: Load Checkpoint
    checkpoint = torch.load(model_path, map_location=self.device)
    # Load PyTorch checkpoint file
    # map_location: Move to CPU/GPU as needed

    self.model_config = checkpoint['config']
    # Extract model configuration

    # Lines 46-50: Determine Feature Configuration
    self.use_technical_indicators = self.model_config.get('use_technical_indicators',
                                                           self.model_config['n_features'] > 5)
    # Check if model uses technical indicators
    # Old models: 5 features (no indicators)
    # New models: 15 features (with indicators)

    self.expected_n_features = self.model_config['n_features']

    # Lines 52-57: Determine Architecture Version
    state_dict_keys = checkpoint['model_state_dict'].keys()
    use_attention_pool = any('attention_pool' in key for key in state_dict_keys)
    # Check if model uses attention pooling (new) or flattening (old)
    # 'attention_pool' in keys means new architecture

    use_attention_pool = self.model_config.get('use_attention_pool', use_attention_pool)

    # Lines 59-70: Initialize Model
    self.model = StockTransformer(
        n_features=self.model_config['n_features'],
        d_model=self.model_config['d_model'],
        # ... all config parameters
        use_attention_pool=use_attention_pool
    ).to(self.device)
    # Create model with same architecture as training

    # Lines 72-74: Load Weights
    self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    # Load trained weights into model
    # strict=False: Ignore missing/extra keys (for compatibility)

    self.model.eval()
    # Set to evaluation mode (no dropout, no gradient computation)

    # Lines 76-79: Load Scaler
    data_loader = StockDataLoader(self.ticker)
    data_loader.load_scaler(scaler_path)
    self.scaler = data_loader.feature_scaler
    # Load the same scaler used during training (critical for correct predictions)
```

```python
# Lines 84-159: Prediction Method
def predict(self, data_loader=None):
    # Lines 94-101: Configure for Model
    original_use_tech = Config.USE_TECHNICAL_INDICATORS
    original_seq_len = Config.SEQUENCE_LENGTH
    # Save original config values

    try:
        Config.USE_TECHNICAL_INDICATORS = self.use_technical_indicators
        Config.SEQUENCE_LENGTH = self.model_config.get('seq_len', Config.SEQUENCE_LENGTH)
        # Temporarily override config to match model's training configuration

        # Lines 103-109: Fetch Data
        if data_loader is None:
            data_loader = StockDataLoader(self.ticker)
            data_loader.feature_scaler = self.scaler
            # Use the loaded scaler (same as training)

        df = data_loader.fetch_data()
        # Fetch latest stock data from Yahoo Finance

        # Lines 111-115: Prepare Input
        sequence = data_loader.prepare_prediction_data(df, Config.SEQUENCE_LENGTH)
        # Get last 90 days of data, normalized
        # Returns: (1, seq_len=90, n_features=15)

        X = torch.FloatTensor(sequence).to(self.device)
        # Convert to PyTorch tensor, move to GPU if available

        # Lines 117-119: Make Prediction
        with torch.no_grad():
            # Disable gradient computation (faster, less memory)
            prediction_normalized = self.model(X).cpu().numpy()[0, 0]
            # model(X): Forward pass through neural network
            # .cpu(): Move to CPU
            # .numpy(): Convert to numpy
            # [0, 0]: Extract single value (batch=1, output=1)
            # prediction_normalized: Value between 0 and 1 (normalized)

        # Lines 121-122: Inverse Transform
        predicted_price = data_loader.inverse_transform(prediction_normalized)
        # Convert normalized value back to dollar amount
        # Example: 0.5 (normalized) -> $150.00 (actual price)

        # Lines 124-126: Get Current Price
        latest_price = df['Close'].iloc[-1]
        latest_date = df['Date'].iloc[-1]
        # Get most recent closing price and date

        # Lines 128-136: Bias Correction (Trend Adjustment)
        recent_prices = df['Close'].tail(10).values
        # Get last 10 days of prices
        if len(recent_prices) >= 5:
            recent_trend = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
            # Calculate trend: (latest - oldest) / oldest
            # Example: (150 - 145) / 145 = 0.034 (3.4% increase)

            trend_adjustment = recent_trend * 0.4
            # Apply 40% of trend to prediction
            # If trend is +3.4%, adjust prediction by +1.36%

            predicted_price = predicted_price * (1 + trend_adjustment)
            # Adjust prediction: price * (1 + 0.0136) = price * 1.0136

        # Lines 138-143: Calibration (Prevent Underestimation)
        if predicted_price < latest_price * 0.95:
            # If prediction is 5%+ lower than current price
            calibration_factor = 1.02 + min(0.01, (latest_price - predicted_price) / latest_price * 0.5)
            # Calculate calibration: 1.02 + (up to 0.01)
            # Minimum 2% boost, up to 3% boost

            predicted_price = predicted_price * calibration_factor
            # Apply calibration to prevent systematic underestimation

        # Lines 145-153: Build Result Dictionary
        result = {
            'ticker': self.ticker,
            'predicted_price': float(predicted_price),
            'current_price': float(latest_price),
            'prediction_date': latest_date.strftime('%Y-%m-%d'),
            'price_change': float(predicted_price - latest_price),
            'price_change_percent': float((predicted_price - latest_price) / latest_price * 100),
            'sequence_length': Config.SEQUENCE_LENGTH
        }
        return result

    finally:
        # Lines 156-159: Restore Config
        Config.USE_TECHNICAL_INDICATORS = original_use_tech
        Config.SEQUENCE_LENGTH = original_seq_len
        # Restore original config values (cleanup)
```

---

### 4. Transformer Model (`src/models/transformer.py`)

#### File Overview

This file implements the core neural network architecture combining Time2Vec encoding with Transformer encoder.

#### Line-by-Line Breakdown

```python
# Lines 17-39: Model Initialization
def __init__(self, n_features, d_model=256, n_head=8, n_layers=8,
             d_ff=1024, dropout=0.15, seq_len=90, time2vec_dim=128, use_attention_pool=True):
    super(StockTransformer, self).__init__()
    # Call parent class (nn.Module) constructor

    # Store parameters
    self.n_features = n_features  # 15 features
    self.d_model = d_model  # 256 dimensions
    self.seq_len = seq_len  # 90 days
    self.time2vec_dim = time2vec_dim  # 128 dimensions

    # Line 42: Feature Embedding
    self.feature_embedding = nn.Linear(n_features, d_model - time2vec_dim)
    # Linear layer: (15 features) -> (256 - 128 = 128 dimensions)
    # Projects stock features (OHLCV + indicators) to embedding space

    # Line 45: Time2Vec Encoding
    self.time2vec = Time2Vec(embed_dim=time2vec_dim)
    # Time2Vec: Encodes temporal information (day 1, day 2, ..., day 90)
    # Output: (128 dimensions) per timestep

    # Line 48: Positional Encoding
    self.pos_encoder = PositionalEncoding(d_model, dropout, seq_len)
    # Sinusoidal positional encoding (from original Transformer paper)
    # Adds position information to embeddings

    # Lines 50-59: Transformer Encoder
    encoder_layers = nn.TransformerEncoderLayer(
        d_model=d_model,  # 256
        nhead=n_head,  # 8 attention heads
        dim_feedforward=d_ff,  # 1024
        dropout=dropout,  # 0.15
        activation='gelu',  # GELU activation (better than ReLU for transformers)
        batch_first=True  # Input format: (batch, seq, features) instead of (seq, batch, features)
    )
    self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
    # Stack 8 encoder layers
    # Each layer: Self-attention + Feedforward + Residual connections
```

```python
# Lines 62-76: Output Layers (New Architecture)
if use_attention_pool:
    # Attention Pooling: Better than simple flattening
    self.attention_pool = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
    # Multi-head attention for pooling sequence to single vector

    self.fc_layers = nn.Sequential(
        nn.Linear(d_model, d_ff),  # 256 -> 1024
        nn.GELU(),  # Activation
        nn.Dropout(dropout),  # Regularization
        nn.Linear(d_ff, d_ff // 2),  # 1024 -> 512
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff // 2, d_ff // 4),  # 512 -> 256
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff // 4, 1)  # 256 -> 1 (predicted price)
    )
```

```python
# Lines 92-143: Forward Pass
def forward(self, x, time_indices=None):
    # x: Input tensor (batch_size, seq_len=90, n_features=15)
    batch_size, seq_len, n_features = x.shape

    # Lines 106-109: Generate Time Indices
    if time_indices is None:
        time_indices = torch.arange(seq_len, dtype=torch.float32, device=x.device)
        # Create array: [0, 1, 2, ..., 89] (day indices)
        time_indices = time_indices.unsqueeze(0).repeat(batch_size, 1)
        # Expand to batch: (batch_size, 90)

    # Line 112: Feature Embedding
    feature_emb = self.feature_embedding(x)
    # (batch, 90, 15) -> (batch, 90, 128)
    # Embed stock features

    # Line 115: Time2Vec Encoding
    time_emb = self.time2vec(time_indices)
    # (batch, 90) -> (batch, 90, 128)
    # Encode temporal information

    # Line 118: Concatenate Embeddings
    x = torch.cat([feature_emb, time_emb], dim=-1)
    # Concatenate along last dimension
    # (batch, 90, 128) + (batch, 90, 128) -> (batch, 90, 256)
    # Now each timestep has both feature and time information

    # Lines 120-123: Positional Encoding
    x = x.transpose(0, 1)  # (90, batch, 256) - swap batch and seq
    x = self.pos_encoder(x)  # Add positional encoding
    x = x.transpose(0, 1)  # (batch, 90, 256) - swap back

    # Line 126: Dropout
    x = self.dropout(x)  # Regularization

    # Line 129: Transformer Encoder
    x = self.transformer_encoder(x)
    # (batch, 90, 256) -> (batch, 90, 256)
    # Self-attention learns relationships between all timesteps
    # Each timestep now has context from all other timesteps

    # Lines 131-137: Output Processing (Attention Pooling)
    if self.use_attention_pool:
        last_timestep = x[:, -1:, :]  # (batch, 1, 256) - last day
        pooled, _ = self.attention_pool(last_timestep, x, x)
        # Attention pooling: Use last timestep as query, all timesteps as keys/values
        # Result: Weighted combination of all timesteps
        # pooled: (batch, 1, 256)
        pooled = pooled.squeeze(1)  # (batch, 256)
        output = self.fc_layers(pooled)  # (batch, 1) - predicted price
    else:
        # Old architecture: Flatten
        x = self.flatten(x)  # (batch, 90*256 = 23040)
        output = self.fc_layers(x)  # (batch, 1)

    return output  # (batch, 1) - predicted price
```

---

### 5. Time2Vec Implementation (`src/models/time2vec.py`)

#### File Overview

Time2Vec encodes temporal information using learnable periodic functions.

#### Line-by-Line Breakdown

```python
# Lines 26-41: Time2Vec Initialization
def __init__(self, embed_dim):
    super(Time2Vec, self).__init__()
    self.embed_dim = embed_dim  # 128 dimensions

    # Line 36-37: Linear Term Parameters
    self.w0 = nn.Parameter(torch.randn(1))
    self.b0 = nn.Parameter(torch.randn(1))
    # Learnable parameters for linear term: ω₀ * τ + φ₀
    # nn.Parameter: These are trainable (updated during backpropagation)

    # Lines 40-41: Periodic Term Parameters
    self.w = nn.Parameter(torch.randn(embed_dim - 1))
    self.b = nn.Parameter(torch.randn(embed_dim - 1))
    # Learnable parameters for periodic terms
    # embed_dim - 1: 127 periodic dimensions (1 for linear, 127 for periodic)
```

```python
# Lines 43-69: Forward Pass
def forward(self, x):
    # x: Time indices (batch_size, seq_len) or (batch_size, seq_len, 1)
    # Example: [[0, 1, 2, ..., 89], [0, 1, 2, ..., 89], ...]

    # Line 54-55: Ensure 2D Shape
    if x.dim() == 3:
        x = x.squeeze(-1)  # Remove last dimension if present
    batch_size, seq_len = x.shape  # (batch, 90)

    # Lines 59-60: Linear Term
    linear = self.w0 * x + self.b0
    # ω₀ * τ + φ₀
    # (1,) * (batch, 90) + (1,) -> (batch, 90)
    # Captures linear/non-periodic trends

    # Lines 62-64: Periodic Terms
    periodic = torch.sin(x.unsqueeze(-1) * self.w.unsqueeze(0).unsqueeze(0) +
                        self.b.unsqueeze(0).unsqueeze(0))
    # sin(ωᵢ * τ + φᵢ) for i = 1 to k
    # x.unsqueeze(-1): (batch, 90) -> (batch, 90, 1)
    # self.w.unsqueeze(0).unsqueeze(0): (127,) -> (1, 1, 127)
    # Broadcasting: (batch, 90, 1) * (1, 1, 127) -> (batch, 90, 127)
    # Result: (batch, 90, 127) - periodic encoding for each timestep

    # Lines 66-67: Concatenate
    output = torch.cat([linear.unsqueeze(-1), periodic], dim=-1)
    # linear.unsqueeze(-1): (batch, 90) -> (batch, 90, 1)
    # Concatenate: (batch, 90, 1) + (batch, 90, 127) -> (batch, 90, 128)
    # Final output: Each timestep has 128-dimensional time encoding

    return output
```

**Time2Vec Formula Explanation**:

- **Linear term (i=0)**: `ω₀ * τ + φ₀` captures non-periodic trends
- **Periodic terms (i=1 to k)**: `sin(ωᵢ * τ + φᵢ)` captures periodic patterns
- **Learnable**: Parameters ω and φ are learned during training
- **Result**: Rich temporal encoding that captures both trends and cycles

---

### 6. Data Loader (`src/data/data_loader.py`)

#### Key Methods Explanation

```python
# Lines 33-68: Fetch Data from Yahoo Finance
def fetch_data(self):
    stock = yf.Ticker(self.ticker)
    # Create yfinance Ticker object

    df = stock.history(start=self.start_date, end=self.end_date)
    # Fetch historical data (OHLCV)
    # Returns pandas DataFrame with Date as index

    df.reset_index(inplace=True)
    # Move Date from index to column

    df['Date'] = pd.to_datetime(df['Date'])
    # Convert to datetime format

    required_cols = ['Date'] + Config.FEATURES
    df = df[required_cols]
    # Select only needed columns: Date, Open, High, Low, Close, Volume

    if Config.USE_TECHNICAL_INDICATORS:
        df = self._add_technical_indicators(df)
    # Add RSI, MACD, moving averages, etc.

    df = df.dropna()
    # Remove rows with missing values (from indicator calculations)

    return df
```

```python
# Lines 113-165: Preprocess Data
def preprocess_data(self, df):
    # Get feature columns
    feature_cols = Config.FEATURES.copy()  # ['Open', 'High', 'Low', 'Close', 'Volume']
    if Config.USE_TECHNICAL_INDICATORS:
        tech_indicators = ['RSI', 'MACD', ...]
        feature_cols.extend([col for col in tech_indicators if col in df.columns])
    # Total: 15 features

    # Extract features
    features = df[feature_cols].values
    # Convert to numpy array: (n_days, 15)

    # Normalize
    features_normalized = self.feature_scaler.fit_transform(features)
    # MinMaxScaler: Scales each feature to [0, 1] range
    # fit_transform: Learn min/max, then transform
    # Result: (n_days, 15) with values between 0 and 1

    # Create sequences
    X, y = self._create_sequences(features_normalized, Config.SEQUENCE_LENGTH)
    # X: (n_sequences, seq_len=90, n_features=15)
    # y: (n_sequences,) - next day's closing price

    return X, y, self.feature_scaler
```

```python
# Lines 144-165: Create Sequences
def _create_sequences(self, data, seq_len):
    X, y = [], []
    close_idx = Config.FEATURES.index('Close')  # Index of Close price (3)

    for i in range(seq_len, len(data)):
        # Start from index 90 (need 90 days before first prediction)
        X.append(data[i-seq_len:i])
        # Sliding window: days [i-90] to [i-1] (90 days)
        # Example: i=90 -> days 0-89, i=91 -> days 1-90

        y.append(data[i, close_idx])
        # Target: Close price at day i (next day after sequence)
        # Example: If sequence is days 0-89, target is day 90

    return np.array(X), np.array(y)
    # X: (n_samples, 90, 15)
    # y: (n_samples,)
```

```python
# Lines 202-228: Inverse Transform
def inverse_transform(self, scaled_value):
    # scaled_value: Normalized value (0 to 1)
    # Need to convert back to actual dollar amount

    close_idx = Config.FEATURES.index('Close')

    # Get scaler's min and max for Close price
    scaler_min = self.feature_scaler.data_min_[close_idx]
    scaler_max = self.feature_scaler.data_max_[close_idx]
    # Example: min=$50, max=$200

    # Direct inverse transform
    original = scaler_min + scaled_value * (scaler_max - scaler_min)
    # Formula: x = min + scaled * (max - min)
    # Example: 0.5 -> $50 + 0.5 * ($200 - $50) = $50 + $75 = $125

    original = max(0, original)  # Ensure non-negative
    return original
```

---

### Summary for Presentation

**Key Points to Emphasize**:

1. **Architecture Flow**:

   - Data → Preprocessing → Time2Vec + Transformer → Prediction → Post-processing

2. **Time2Vec Innovation**:

   - Encodes temporal patterns using learnable periodic functions
   - Captures both linear trends and cyclical patterns

3. **Transformer Benefits**:

   - Self-attention mechanism learns relationships between all timesteps
   - Better than RNN/LSTM for long sequences

4. **Training Process**:

   - Weighted loss prevents underestimation
   - Early stopping prevents overfitting
   - Checkpoint system allows resuming

5. **Prediction Pipeline**:

   - Fetch latest data → Normalize → Model inference → Inverse transform → Bias correction

6. **Bias Correction**:
   - Trend adjustment: Accounts for recent momentum
   - Calibration: Prevents systematic underestimation

---

## Appendix

### A. Project Structure

```
stockprediction/
├── app.py                      # Flask backend application
├── run.py                      # Alternative entry point
├── train.py                    # Model training script
├── train_batch.py              # Batch training script
├── config.py                   # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── QUICKSTART.md               # Quick start guide
├── TECHNICAL_DOCUMENTATION.md  # This file
├── ACCURACY_IMPROVEMENTS.md   # Accuracy improvement notes
├── MODEL_IMPROVEMENTS.md       # Model architecture improvements
├── data/                       # Data storage directory
├── models/                      # Trained models directory
│   ├── {TICKER}_model.pth     # Model checkpoints
│   └── {TICKER}_scaler.pkl    # Feature scalers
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

### B. Configuration Reference

Key configuration parameters in `config.py`:

| Parameter                 | Default | Description                            |
| ------------------------- | ------- | -------------------------------------- |
| `D_MODEL`                 | 256     | Model dimension                        |
| `N_HEAD`                  | 8       | Number of attention heads              |
| `N_LAYER`                 | 8       | Number of transformer layers           |
| `D_FF`                    | 1024    | Feedforward network dimension          |
| `DROPOUT`                 | 0.15    | Dropout rate                           |
| `SEQUENCE_LENGTH`         | 90      | Input sequence length (days)           |
| `TIME2VEC_DIM`            | 128     | Time2Vec encoding dimension            |
| `BATCH_SIZE`              | 64      | Training batch size                    |
| `LEARNING_RATE`           | 3e-5    | Learning rate                          |
| `EPOCHS`                  | 150     | Maximum training epochs                |
| `PATIENCE`                | 15      | Early stopping patience                |
| `UNDERESTIMATION_PENALTY` | 2.5     | Penalty multiplier for underestimation |

### C. API Reference

#### Endpoints Summary

| Method | Endpoint           | Description            |
| ------ | ------------------ | ---------------------- |
| GET    | `/`                | Web interface          |
| POST   | `/api/predict`     | Predict stock price    |
| GET    | `/api/history`     | Get historical data    |
| GET    | `/api/predictions` | Get stored predictions |
| POST   | `/api/train`       | Train model            |
| GET    | `/api/health`      | Health check           |
| GET    | `/api/stocks`      | List available stocks  |

### D. Code Examples

#### Training a Model

```bash
python train.py AAPL
```

#### Making a Prediction via API

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL"}'
```

#### Getting Historical Data

```bash
curl http://localhost:5000/api/history?ticker=AAPL&days=60
```

### E. References and Resources

1. **Research Papers**:

   - "Attention Is All You Need" (Vaswani et al., 2017) - Transformer architecture
   - "Time2Vec: Learning a Vector Representation of Time" (Kazemi et al., 2019) - Time2Vec encoding
   - "Stock Price Prediction Using Transformer and Time2Vec" - Project basis

2. **Libraries and Frameworks**:

   - [PyTorch Documentation](https://pytorch.org/docs/)
   - [Flask Documentation](https://flask.palletsprojects.com/)
   - [Plotly.js Documentation](https://plotly.com/javascript/)

3. **Data Sources**:

   - [Yahoo Finance](https://finance.yahoo.com/) - Stock data API
   - [yfinance Library](https://github.com/ranaroussi/yfinance)

4. **Best Practices**:
   - [PyTorch Best Practices](https://pytorch.org/tutorials/beginner/introyt/trainingyt.html)
   - [Flask Production Deployment](https://flask.palletsprojects.com/en/2.3.x/deploying/)

### F. Live Project and Source Code

**Note**: Update these sections with your actual repository and deployment URLs.

- **Source Code Repository**: [GitHub Repository URL]
- **Live Application**: [Deployment URL]
- **Documentation**: [Documentation URL]
- **Issue Tracker**: [Issues URL]

### G. Contact and Support

- **Project Maintainers**: [Your Name/Team]
- **Email**: [Contact Email]
- **GitHub Issues**: [Issues URL]

### H. License

This project is open source. Please refer to the LICENSE file for details.

---

**Document Version**: 1.0  
**Last Updated**: 2024  
**Maintained By**: [Your Name/Team]

---

_This documentation is maintained as part of the Stock Price Prediction project. For updates or corrections, please submit a pull request or open an issue._
