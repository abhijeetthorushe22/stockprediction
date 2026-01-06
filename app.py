"""
Flask backend application for Stock Price Prediction
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import traceback
from datetime import datetime

from config import Config
from src.database.db import StockPredictionDB

app = Flask(__name__, 
            template_folder=Config.TEMPLATES_DIR,
            static_folder=Config.STATIC_DIR)
CORS(app)

# Initialize database
db = StockPredictionDB()


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict stock price for a given ticker.
    
    Request body:
        {
            "ticker": "AAPL"
        }
    
    Response:
        {
            "success": true,
            "ticker": "AAPL",
            "predicted_price": 150.25,
            "current_price": 148.50,
            "prediction_date": "2024-01-15",
            "price_change": 1.75,
            "price_change_percent": 1.18
        }
    """
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400
        
        # Lazy import to avoid heavy deps at startup
        from src.services.predictor import StockPredictor
        # Create predictor
        predictor = StockPredictor(ticker)
        
        # Make prediction
        result = predictor.predict()
        
        # Save prediction to database
        db.save_prediction(
            ticker=ticker,
            predicted_price=result['predicted_price'],
            actual_price=None,  # Will be updated later
            prediction_date=result['prediction_date'],
            model_version='1.0',
            metadata=result
        )
        
        return jsonify({'success': True, **result})
    
    except FileNotFoundError as e:
        return jsonify({
            'success': False,
            'error': f'Model not found for {ticker}. Please train the model first.',
            'message': str(e)
        }), 404
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """
    Get historical data for a ticker.
    
    Query parameters:
        ticker: Stock ticker symbol
        days: Number of days to retrieve (default: 60)
    
    Response:
        {
            "success": true,
            "ticker": "AAPL",
            "data": [...]
        }
    """
    try:
        ticker = request.args.get('ticker', '').upper()
        days = int(request.args.get('days', 60))
        
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400
        
        # Lazy import to avoid heavy deps at startup
        from src.data.data_loader import StockDataLoader
        # Fetch data from Yahoo Finance
        data_loader = StockDataLoader(ticker)
        df = data_loader.fetch_data()
        
        # Get last N days
        df = df.tail(days)
        
        # Convert to list of dictionaries
        history = []
        for _, row in df.iterrows():
            history.append({
                'date': row['Date'].strftime('%Y-%m-%d'),
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': int(row['Volume'])
            })
        
        # Save to database
        db.save_historical_data(ticker, df)
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'data': history
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    """
    Get recent predictions for a ticker from database.
    
    Query parameters:
        ticker: Stock ticker symbol
        limit: Number of predictions to retrieve (default: 10)
    
    Response:
        {
            "success": true,
            "ticker": "AAPL",
            "predictions": [...]
        }
    """
    try:
        ticker = request.args.get('ticker', '').upper()
        limit = int(request.args.get('limit', 10))
        
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400
        
        predictions = db.get_predictions(ticker, limit)
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'predictions': predictions
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/train', methods=['POST'])
def train():
    """
    Train model for a ticker.
    
    Request body:
        {
            "ticker": "AAPL"
        }
    
    Response:
        {
            "success": true,
            "message": "Training started for AAPL"
        }
    """
    try:
        import threading
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        
        if not ticker:
            return jsonify({'success': False, 'error': 'Ticker symbol is required'}), 400
        
        # Import and run training in a background thread
        from train import train_model
        
        def train_in_background():
            try:
                train_model(ticker=ticker, save_model=True)
            except Exception as e:
                print(f"Training error for {ticker}: {str(e)}")
        
        # Start training in background thread
        thread = threading.Thread(target=train_in_background)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'message': f'Training started for {ticker}. This may take 10-30 minutes.',
            'ticker': ticker,
            'note': 'Training is running in the background. Check back later.'
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'success': True,
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/stocks', methods=['GET'])
def get_stocks():
    """
    Get list of available stocks and their training status.
    
    Response:
        {
            "success": true,
            "stocks": [
                {
                    "ticker": "AAPL",
                    "name": "Apple Inc.",
                    "model_available": true
                },
                ...
            ]
        }
    """
    try:
        stocks = []
        for stock in Config.POPULAR_STOCKS:
            ticker = stock['ticker']
            model_path = os.path.join(Config.MODEL_DIR, f"{ticker}_model.pth")
            model_available = os.path.exists(model_path)
            
            stocks.append({
                'ticker': ticker,
                'name': stock['name'],
                'model_available': model_available
            })
        
        return jsonify({
            'success': True,
            'stocks': stocks
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    print(f"Starting Flask server on {Config.FLASK_HOST}:{Config.FLASK_PORT}")
    app.run(host=Config.FLASK_HOST, port=Config.FLASK_PORT, debug=Config.FLASK_DEBUG)

