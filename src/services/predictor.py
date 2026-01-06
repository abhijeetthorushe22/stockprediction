"""
Prediction service for stock price forecasting
"""

import torch
import numpy as np
import os
import pickle
from config import Config
from src.models.transformer import StockTransformer
from src.data.data_loader import StockDataLoader


class StockPredictor:
    """Service for predicting stock prices using trained model."""
    
    def __init__(self, ticker):
        """
        Initialize predictor.
        
        Args:
            ticker (str): Stock ticker symbol
        """
        self.ticker = ticker.upper()
        self.model = None
        self.scaler = None
        self.model_config = None
        self.device = torch.device(Config.DEVICE)
        self._load_model()
    
    def _load_model(self):
        """Load trained model and scaler."""
        model_path = os.path.join(Config.MODEL_DIR, f"{self.ticker}_model.pth")
        scaler_path = os.path.join(Config.MODEL_DIR, f"{self.ticker}_scaler.pkl")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found for {self.ticker}. Please train the model first.")
        
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found for {self.ticker}. Please train the model first.")
        
        # Load model checkpoint
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
        except Exception as e:
            if "PytorchStreamReader" in str(e) or "zip archive" in str(e):
                raise FileNotFoundError(
                    f"Model file for {self.ticker} is corrupted. "
                    f"Please retrain the model by running: python train.py {self.ticker}"
                ) from e
            raise
        
        if 'config' not in checkpoint:
            raise ValueError(f"Model file for {self.ticker} is missing configuration. Please retrain the model.")
        
        self.model_config = checkpoint['config']
        
        # Determine if model was trained with technical indicators
        # Old models have 5 features, new models have 15 features
        self.use_technical_indicators = self.model_config.get('use_technical_indicators', 
                                                               self.model_config['n_features'] > 5)
        self.expected_n_features = self.model_config['n_features']
        
        # Determine architecture version (old models use flattening, new use attention pooling)
        # Check if model has attention_pool in state_dict to determine architecture
        state_dict_keys = checkpoint['model_state_dict'].keys()
        use_attention_pool = any('attention_pool' in key for key in state_dict_keys)
        # Also check config for explicit flag
        use_attention_pool = self.model_config.get('use_attention_pool', use_attention_pool)
        
        # Initialize model with appropriate architecture
        self.model = StockTransformer(
            n_features=self.model_config['n_features'],
            d_model=self.model_config['d_model'],
            n_head=self.model_config['n_head'],
            n_layers=self.model_config['n_layers'],
            d_ff=self.model_config['d_ff'],
            dropout=self.model_config['dropout'],
            seq_len=self.model_config['seq_len'],
            time2vec_dim=self.model_config['time2vec_dim'],
            use_attention_pool=use_attention_pool
        ).to(self.device)
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.model.eval()
        
        # Load scaler
        data_loader = StockDataLoader(self.ticker)
        data_loader.load_scaler(scaler_path)
        self.scaler = data_loader.feature_scaler
        
        print(f"Model loaded successfully for {self.ticker}")
        print(f"Model features: {self.expected_n_features}, Technical indicators: {self.use_technical_indicators}")
    
    def predict(self, data_loader=None):
        """
        Predict next day's closing price.
        
        Args:
            data_loader (StockDataLoader): Optional data loader with fetched data
        
        Returns:
            dict: Prediction result with predicted price and metadata
        """
        # Temporarily override config to match model's feature set
        original_use_tech = Config.USE_TECHNICAL_INDICATORS
        original_seq_len = Config.SEQUENCE_LENGTH
        
        try:
            # Set config to match model's training configuration
            Config.USE_TECHNICAL_INDICATORS = self.use_technical_indicators
            Config.SEQUENCE_LENGTH = self.model_config.get('seq_len', Config.SEQUENCE_LENGTH)
            
            # Fetch recent data if not provided
            if data_loader is None:
                data_loader = StockDataLoader(self.ticker)
                data_loader.feature_scaler = self.scaler
            
            # Fetch latest data
            df = data_loader.fetch_data()
            
            # Prepare prediction data
            sequence = data_loader.prepare_prediction_data(df, Config.SEQUENCE_LENGTH)
            
            # Convert to tensor
            X = torch.FloatTensor(sequence).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                prediction_normalized = self.model(X).cpu().numpy()[0, 0]
            
            # Inverse transform to original scale
            predicted_price = data_loader.inverse_transform(prediction_normalized)
            
            # Get latest actual price (needed for bias correction)
            latest_price = df['Close'].iloc[-1]
            latest_date = df['Date'].iloc[-1]
            
            # Bias correction: adjust prediction based on recent trend
            # If price has been trending up, slightly increase prediction
            # If price has been trending down, slightly decrease prediction
            recent_prices = df['Close'].tail(10).values
            if len(recent_prices) >= 5:
                recent_trend = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
                # Apply trend-based adjustment (increased from 20% to 40% for better correction)
                trend_adjustment = recent_trend * 0.4
                predicted_price = predicted_price * (1 + trend_adjustment)
            
            # Additional calibration: if prediction is significantly lower than current price,
            # apply a small upward adjustment to prevent systematic underestimation
            if predicted_price < latest_price * 0.95:  # If prediction is 5%+ lower
                # Apply a conservative upward adjustment (2-3% of current price)
                calibration_factor = 1.02 + min(0.01, (latest_price - predicted_price) / latest_price * 0.5)
                predicted_price = predicted_price * calibration_factor
            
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
            # Restore original config
            Config.USE_TECHNICAL_INDICATORS = original_use_tech
            Config.SEQUENCE_LENGTH = original_seq_len
    
    def predict_batch(self, sequences):
        """
        Predict for multiple sequences.
        
        Args:
            sequences (np.array): Batch of sequences, shape (batch_size, seq_len, n_features)
        
        Returns:
            np.array: Predictions, shape (batch_size,)
        """
        X = torch.FloatTensor(sequences).to(self.device)
        
        with torch.no_grad():
            predictions_normalized = self.model(X).cpu().numpy().squeeze()
        
        # Inverse transform
        predictions = []
        close_idx = Config.FEATURES.index('Close')
        n_features = self.scaler.n_features_in_
        
        for p in predictions_normalized:
            dummy = np.zeros((1, n_features))
            dummy[0, close_idx] = p
            original = self.scaler.inverse_transform(dummy)
            predictions.append(original[0, close_idx])
        predictions = np.array(predictions)
        
        return predictions

