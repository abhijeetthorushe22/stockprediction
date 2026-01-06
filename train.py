"""
Training script for Stock Price Prediction Transformer Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime

from config import Config
from src.models.transformer import StockTransformer
from src.data.data_loader import StockDataLoader, split_data


class StockDataset(Dataset):
    """Dataset class for stock price data."""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_model(ticker=Config.DEFAULT_TICKER, save_model=True, resume=True):
    """
    Train the StockTransformer model.
    
    Args:
        ticker (str): Stock ticker symbol
        save_model (bool): Whether to save the trained model
        resume (bool): Whether to resume from checkpoint if available
    """
    print(f"Training model for {ticker}...")
    print(f"Device: {Config.DEVICE}")
    
    # Check for existing checkpoint
    model_path = os.path.join(Config.MODEL_DIR, f"{ticker}_model.pth")
    start_epoch = 0
    resume_training = False
    
    # Load and preprocess data
    data_loader = StockDataLoader(ticker, Config.START_DATE, Config.END_DATE)
    df = data_loader.fetch_data()
    X, y, scaler = data_loader.preprocess_data(df)
    
    # Split data
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, Config.TRAIN_SPLIT, Config.VAL_SPLIT
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create datasets
    train_dataset = StockDataset(X_train, y_train)
    val_dataset = StockDataset(X_val, y_val)
    test_dataset = StockDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Initialize model (get actual number of features after adding technical indicators)
    feature_cols = Config.FEATURES.copy()
    if Config.USE_TECHNICAL_INDICATORS:
        tech_indicators = ['RSI', 'MACD', 'MACD_Signal', 'MACD_Hist', 
                         'MA_Short', 'MA_Long', 'Price_Change', 
                         'High_Low_Ratio', 'Volume_Ratio', 'BB_Width']
        feature_cols.extend([col for col in tech_indicators if col in df.columns])
    n_features = len(feature_cols)
    
    model = StockTransformer(
        n_features=n_features,
        d_model=Config.D_MODEL,
        n_head=Config.N_HEAD,
        n_layers=Config.N_LAYER,
        d_ff=Config.D_FF,
        dropout=Config.DROPOUT,
        seq_len=Config.SEQUENCE_LENGTH,
        time2vec_dim=Config.TIME2VEC_DIM,
        use_attention_pool=True  # Use new architecture with attention pooling
    ).to(Config.DEVICE)
    
    # Loss and optimizer (Improved)
    if Config.USE_HUBER_LOSS:
        base_criterion = nn.HuberLoss(delta=Config.HUBER_DELTA)
    else:
        base_criterion = nn.MSELoss()
    
    # Custom weighted loss to penalize underestimation
    if Config.USE_WEIGHTED_LOSS:
        def weighted_loss(pred, target):
            base = base_criterion(pred, target)
            # Add extra penalty for underestimation
            underestimation = torch.clamp(target - pred, min=0)
            penalty = Config.UNDERESTIMATION_PENALTY * torch.mean(underestimation ** 2)
            return base + penalty
        criterion = weighted_loss
    else:
        criterion = base_criterion
    
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    # Try to resume from checkpoint
    if resume and os.path.exists(model_path):
        try:
            print(f"\n[INFO] Found existing checkpoint: {model_path}")
            checkpoint = torch.load(model_path, map_location=Config.DEVICE)
            
            # Check if checkpoint has all required keys for resuming
            if 'epoch' in checkpoint and 'optimizer_state_dict' in checkpoint:
                # Verify model architecture matches
                checkpoint_config = checkpoint.get('config', {})
                if (checkpoint_config.get('n_features') == n_features and
                    checkpoint_config.get('d_model') == Config.D_MODEL and
                    checkpoint_config.get('n_layers') == Config.N_LAYER):
                    
                    # Load model state
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                    
                    # Load optimizer state
                    if 'optimizer_state_dict' in checkpoint:
                        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    
                    # Load training state
                    start_epoch = checkpoint.get('epoch', 0) + 1  # Start from next epoch
                    best_val_loss = checkpoint.get('best_val_loss', checkpoint.get('val_loss', float('inf')))
                    train_losses = checkpoint.get('train_losses', [])
                    val_losses = checkpoint.get('val_losses', [])
                    patience_counter = checkpoint.get('patience_counter', 0)
                    
                    # Restore scheduler state (approximate)
                    if 'scheduler_state_dict' in checkpoint:
                        try:
                            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                        except:
                            pass  # Scheduler state might not be compatible
                    
                    resume_training = True
                    print(f"[RESUME] Resuming from epoch {start_epoch}")
                    print(f"[RESUME] Best validation loss so far: {best_val_loss:.6f}")
                    print(f"[RESUME] Training history: {len(train_losses)} epochs completed")
                else:
                    print(f"[INFO] Checkpoint architecture doesn't match current config. Starting fresh.")
            else:
                print(f"[INFO] Checkpoint doesn't have resume data. Starting fresh.")
        except Exception as e:
            print(f"[WARNING] Could not load checkpoint: {e}")
            print(f"[INFO] Starting training from scratch.")
    
    if not resume_training:
        print(f"[INFO] Starting training from epoch 0")
    
    for epoch in range(start_epoch, Config.EPOCHS):
        # Training phase
        model.train()
        train_loss = 0
        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}"):
            X_batch = X_batch.to(Config.DEVICE)
            y_batch = y_batch.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            if Config.GRADIENT_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRADIENT_CLIP)
            
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(Config.DEVICE)
                y_batch = y_batch.to(Config.DEVICE)
                
                outputs = model(X_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{Config.EPOCHS} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            if save_model:
                model_path = os.path.join(Config.MODEL_DIR, f"{ticker}_model.pth")
                scaler_path = os.path.join(Config.MODEL_DIR, f"{ticker}_scaler.pkl")
                
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss,
                    'best_val_loss': best_val_loss,
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'patience_counter': patience_counter,
                    'config': {
                        'd_model': Config.D_MODEL,
                        'n_head': Config.N_HEAD,
                        'n_layers': Config.N_LAYER,
                        'd_ff': Config.D_FF,
                        'dropout': Config.DROPOUT,
                        'seq_len': Config.SEQUENCE_LENGTH,
                        'time2vec_dim': Config.TIME2VEC_DIM,
                        'n_features': n_features,
                        'use_technical_indicators': Config.USE_TECHNICAL_INDICATORS,
                        'use_attention_pool': True  # New models use attention pooling
                    }
                }, model_path)
                
                data_loader.save_scaler(scaler_path)
                print(f"Model saved to {model_path}")
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Test evaluation
    model.eval()
    test_loss = 0
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(Config.DEVICE)
            y_batch = y_batch.to(Config.DEVICE)
            
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            test_loss += loss.item()
            
            predictions.extend(outputs.squeeze().cpu().numpy())
            actuals.extend(y_batch.cpu().numpy())
    
    test_loss /= len(test_loader)
    
    # Calculate metrics
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Inverse transform to original scale
    predictions_original = np.array([data_loader.inverse_transform(p) for p in predictions])
    actuals_original = np.array([data_loader.inverse_transform(a) for a in actuals])
    
    mae = np.mean(np.abs(predictions_original - actuals_original))
    mape = np.mean(np.abs((predictions_original - actuals_original) / actuals_original)) * 100
    rmse = np.sqrt(np.mean((predictions_original - actuals_original) ** 2))
    
    print("\n" + "="*50)
    print("Test Results:")
    print(f"Test Loss: {test_loss:.6f}")
    print(f"MAE: ${mae:.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"RMSE: ${rmse:.2f}")
    print("="*50)
    
    return model, train_losses, val_losses


if __name__ == "__main__":
    import sys
    
    ticker = sys.argv[1] if len(sys.argv) > 1 else Config.DEFAULT_TICKER
    train_model(ticker=ticker)

