"""
Configuration file for Stock Price Prediction using Transformer and Time2Vec
"""

import os

class Config:
    # Data configuration
    DEFAULT_TICKER = "AAPL"  # Default stock ticker symbol
    START_DATE = "2010-01-01"
    END_DATE = None  # None means current date
    SEQUENCE_LENGTH = 90  # Number of days to look back (increased from 60 for more context)
    PREDICTION_HORIZON = 1  # Number of days to predict ahead (next day closing price)
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.1
    
    # Popular stocks dataset
    POPULAR_STOCKS = [
        {"ticker": "AAPL", "name": "Apple Inc."},
        {"ticker": "GOOGL", "name": "Alphabet Inc."},
        {"ticker": "MSFT", "name": "Microsoft Corporation"},
        {"ticker": "AMZN", "name": "Amazon.com Inc."},
        {"ticker": "TSLA", "name": "Tesla Inc."},
        {"ticker": "META", "name": "Meta Platforms Inc."},
        {"ticker": "NVDA", "name": "NVIDIA Corporation"},
        {"ticker": "JPM", "name": "JPMorgan Chase & Co."},
        {"ticker": "V", "name": "Visa Inc."},
        {"ticker": "JNJ", "name": "Johnson & Johnson"},
        {"ticker": "WMT", "name": "Walmart Inc."},
        {"ticker": "MA", "name": "Mastercard Incorporated"},
        {"ticker": "PG", "name": "Procter & Gamble Co."},
        {"ticker": "UNH", "name": "UnitedHealth Group Inc."},
        {"ticker": "DIS", "name": "The Walt Disney Company"},
        {"ticker": "HD", "name": "The Home Depot Inc."},
        {"ticker": "BAC", "name": "Bank of America Corp."},
        {"ticker": "PYPL", "name": "PayPal Holdings Inc."},
        {"ticker": "NFLX", "name": "Netflix Inc."},
        {"ticker": "ADBE", "name": "Adobe Inc."},
    ]
    
    # Feature configuration
    FEATURES = ['Open', 'High', 'Low', 'Close', 'Volume']
    TARGET = 'Close'  # Target variable (closing price)
    NORMALIZE = True
    
    # Technical indicators configuration
    USE_TECHNICAL_INDICATORS = True  # Enable technical indicators
    RSI_PERIOD = 14  # RSI period
    MACD_FAST = 12  # MACD fast period
    MACD_SLOW = 26  # MACD slow period
    MACD_SIGNAL = 9  # MACD signal period
    MA_SHORT = 10  # Short moving average period
    MA_LONG = 30  # Long moving average period
    
    # Model configuration (Improved for better accuracy)
    D_MODEL = 256  # Dimension of the model (increased from 128)
    N_HEAD = 8  # Number of attention heads
    N_LAYER = 8  # Number of transformer encoder layers (increased from 6)
    D_FF = 1024  # Dimension of feedforward network (increased from 512)
    DROPOUT = 0.15  # Slightly increased dropout for regularization
    TIME2VEC_DIM = 128  # Dimension of Time2Vec encoding (increased from 64)
    
    # Training configuration (Improved)
    BATCH_SIZE = 64  # Increased batch size for more stable training
    LEARNING_RATE = 3e-5  # Lower learning rate for finer tuning (reduced from 5e-5)
    EPOCHS = 150  # More epochs (increased from 100)
    PATIENCE = 15  # Early stopping patience (increased from 10)
    WEIGHT_DECAY = 1e-4  # Increased weight decay for better regularization
    GRADIENT_CLIP = 1.0  # Gradient clipping to prevent exploding gradients
    USE_HUBER_LOSS = False  # Use weighted MSE loss for better accuracy
    HUBER_DELTA = 1.0  # Delta parameter for Huber loss
    USE_WEIGHTED_LOSS = True  # Use weighted loss to penalize underestimation
    UNDERESTIMATION_PENALTY = 2.5  # Penalty multiplier for underestimation (increased from 1.5)
    
    # Device configuration
    # Avoid hard dependency on torch at import time
    try:
        import torch as _torch  # type: ignore
        DEVICE = "cuda" if getattr(_torch, "cuda", None) and _torch.cuda.is_available() else "cpu"
    except Exception:
        DEVICE = "cpu"
    
    # Flask configuration
    FLASK_HOST = "0.0.0.0"
    FLASK_PORT = 5000
    FLASK_DEBUG = True
    
    # Database configuration
    DB_NAME = "stock_predictions.db"
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    STATIC_DIR = os.path.join(BASE_DIR, "static")
    TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
    
    # Create directories if they don't exist
    for dir_path in [DATA_DIR, MODEL_DIR, LOG_DIR, RESULTS_DIR, STATIC_DIR, TEMPLATES_DIR]:
        os.makedirs(dir_path, exist_ok=True)

