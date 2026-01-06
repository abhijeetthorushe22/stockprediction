"""
Database utilities for storing predictions
"""

import sqlite3
import json
from datetime import datetime
from config import Config
import os


class StockPredictionDB:
    """SQLite database for storing stock predictions."""
    
    def __init__(self, db_path=None):
        """
        Initialize database connection.
        
        Args:
            db_path (str): Path to database file
        """
        self.db_path = db_path or os.path.join(Config.BASE_DIR, Config.DB_NAME)
        self.init_database()
    
    def init_database(self):
        """Initialize database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                prediction_date TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                actual_price REAL,
                created_at TEXT NOT NULL,
                model_version TEXT,
                metadata TEXT
            )
        ''')
        
        # Create historical_data table
        cursor.execute('''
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
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_prediction(self, ticker, predicted_price, actual_price=None, 
                       prediction_date=None, model_version=None, metadata=None):
        """
        Save prediction to database.
        
        Args:
            ticker (str): Stock ticker symbol
            predicted_price (float): Predicted price
            actual_price (float): Actual price (if available)
            prediction_date (str): Date of prediction
            model_version (str): Model version
            metadata (dict): Additional metadata
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if prediction_date is None:
            prediction_date = datetime.now().strftime('%Y-%m-%d')
        
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor.execute('''
            INSERT INTO predictions 
            (ticker, prediction_date, predicted_price, actual_price, created_at, model_version, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (ticker, prediction_date, predicted_price, actual_price, 
              datetime.now().isoformat(), model_version, metadata_json))
        
        conn.commit()
        conn.close()
    
    def get_predictions(self, ticker, limit=10):
        """
        Get recent predictions for a ticker.
        
        Args:
            ticker (str): Stock ticker symbol
            limit (int): Number of predictions to retrieve
        
        Returns:
            list: List of prediction records
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM predictions 
            WHERE ticker = ? 
            ORDER BY created_at DESC 
            LIMIT ?
        ''', (ticker, limit))
        
        columns = [description[0] for description in cursor.description]
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        
        conn.close()
        return results
    
    def save_historical_data(self, ticker, data):
        """
        Save historical stock data to database.
        
        Args:
            ticker (str): Stock ticker symbol
            data (pd.DataFrame): Historical data with Date, Open, High, Low, Close, Volume
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for _, row in data.iterrows():
            cursor.execute('''
                INSERT OR REPLACE INTO historical_data 
                (ticker, date, open_price, high_price, low_price, close_price, volume, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (ticker, row['Date'].strftime('%Y-%m-%d'), 
                  row['Open'], row['High'], row['Low'], row['Close'], 
                  int(row['Volume']), datetime.now().isoformat()))
        
        conn.commit()
        conn.close()
    
    def get_historical_data(self, ticker, limit=60):
        """
        Get historical data for a ticker.
        
        Args:
            ticker (str): Stock ticker symbol
            limit (int): Number of days to retrieve
        
        Returns:
            list: List of historical data records
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM historical_data 
            WHERE ticker = ? 
            ORDER BY date DESC 
            LIMIT ?
        ''', (ticker, limit))
        
        columns = [description[0] for description in cursor.description]
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        
        conn.close()
        return results










