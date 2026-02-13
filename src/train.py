"""
CNN Training Pipeline for Orbital Debris Detection.

This module implements:
- Custom CNN architecture with Conv2D, MaxPooling, BatchNorm, Dropout
- Model compilation with Adam optimizer
- Training with callbacks (EarlyStopping, ModelCheckpoint)
- Training history visualization
- Model and history export

Author: Research Team
Date: February 2026
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import config
from preprocessing import (
    verify_dataset_structure,
    remove_corrupted_images,
    print_dataset_statistics,
    create_data_generators,
    create_generators
)


def build_cnn_model():
    """
    Build a custom CNN architecture for binary classification of orbital debris.
    
    Architecture:
    - Input: 224x224x3 RGB images
    - 4 Convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool)
    - Progressive filter increase: 32 → 64 → 128 → 256
    - Global Average Pooling
    - Dense layers with dropout for regularization
    - Sigmoid output for binary classification
    
    Returns:
        tensorflow.keras.Model: Compiled CNN model
    """
    print("\n" + "="*60)
    print("BUILDING CNN MODEL")
    print("="*60)
    
    model = models.Sequential(name='OrbitNet_DebrisDetector')
    
    # Input layer
    model.add(layers.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)))
    
    # Convolutional Block 1: 32 filters
    model.add(layers.Conv2D(32, config.KERNEL_SIZE, padding='same', name='conv2d_1'))
    if config.USE_BATCH_NORM:
        model.add(layers.BatchNormalization(name='batch_norm_1'))
    model.add(layers.Activation('relu', name='relu_1'))
    model.add(layers.MaxPooling2D(config.POOL_SIZE, name='maxpool_1'))
    model.add(layers.Dropout(0.25, name='dropout_1'))
    
    # Convolutional Block 2: 64 filters
    model.add(layers.Conv2D(64, config.KERNEL_SIZE, padding='same', name='conv2d_2'))
    if config.USE_BATCH_NORM:
        model.add(layers.BatchNormalization(name='batch_norm_2'))
    model.add(layers.Activation('relu', name='relu_2'))
    model.add(layers.MaxPooling2D(config.POOL_SIZE, name='maxpool_2'))
    model.add(layers.Dropout(0.25, name='dropout_2'))
    
    # Convolutional Block 3: 128 filters
    model.add(layers.Conv2D(128, config.KERNEL_SIZE, padding='same', name='conv2d_3'))
    if config.USE_BATCH_NORM:
        model.add(layers.BatchNormalization(name='batch_norm_3'))
    model.add(layers.Activation('relu', name='relu_3'))
    model.add(layers.MaxPooling2D(config.POOL_SIZE, name='maxpool_3'))
    model.add(layers.Dropout(0.3, name='dropout_3'))
    
    # Convolutional Block 4: 256 filters
    model.add(layers.Conv2D(256, config.KERNEL_SIZE, padding='same', name='conv2d_4'))
    if config.USE_BATCH_NORM:
        model.add(layers.BatchNormalization(name='batch_norm_4'))
    model.add(layers.Activation('relu', name='relu_4'))
    model.add(layers.MaxPooling2D(config.POOL_SIZE, name='maxpool_4'))
    model.add(layers.Dropout(0.3, name='dropout_4'))
    
    # Global Average Pooling (alternative to Flatten, reduces parameters)
    model.add(layers.GlobalAveragePooling2D(name='global_avg_pool'))
    
    # Fully Connected Layers
    model.add(layers.Dense(512, activation='relu', name='fc_1'))
    model.add(layers.Dropout(config.DROPOUT_RATE, name='dropout_fc_1'))
    
    model.add(layers.Dense(256, activation='relu', name='fc_2'))
    model.add(layers.Dropout(config.DROPOUT_RATE, name='dropout_fc_2'))
    
    # Output layer: Sigmoid for binary classification (debris vs non-debris)
    model.add(layers.Dense(1, activation='sigmoid', name='output'))
    
    print("✓ Model architecture created")
    print(f"  - Total convolutional blocks: 4")
    print(f"  - Filter progression: 32 → 64 → 128 → 256")
    print(f"  - Dropout rate: {config.DROPOUT_RATE}")
    print(f"  - Batch normalization: {config.USE_BATCH_NORM}")
    
    return model


def compile_model(model):
    """
    Compile the CNN model with optimizer, loss, and metrics.
    
    Configuration:
    - Optimizer: Adam with configurable learning rate
    - Loss: Binary crossentropy (for binary classification)
    - Metrics: Accuracy, Precision, Recall
    
    Args:
        model: Keras model to compile
        
    Returns:
        compiled model
    """
    print("\nCompiling model...")
    
    # Create optimizer
    optimizer = Adam(learning_rate=config.LEARNING_RATE)
    
    # Define metrics
    metrics = [
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss=config.LOSS_FUNCTION,
        metrics=metrics
    )
    
    print("✓ Model compiled")
    print(f"  - Optimizer: Adam (lr={config.LEARNING_RATE})")
    print(f"  - Loss: {config.LOSS_FUNCTION}")
    print(f"  - Metrics: accuracy, precision, recall")
    print("="*60 + "\n")
    
    return model


def create_callbacks():
    """
    Create training callbacks for model optimization and checkpointing.
    
    Callbacks:
    1. EarlyStopping: Stop training if validation loss doesn't improve
    2. ModelCheckpoint: Save best model based on validation accuracy
    3. ReduceLROnPlateau: Reduce learning rate when validation loss plateaus
    
    Returns:
        list: List of callback objects
    """
    print("Setting up training callbacks...")
    
    # Early stopping to prevent overfitting
    early_stopping = EarlyStopping(
        monitor=config.EARLY_STOPPING_MONITOR,
        patience=config.EARLY_STOPPING_PATIENCE,
        mode=config.EARLY_STOPPING_MODE,
        restore_best_weights=config.RESTORE_BEST_WEIGHTS,
        verbose=1
    )
    
    # Model checkpoint to save best model
    checkpoint = ModelCheckpoint(
        filepath=config.MODEL_PATH,
        monitor=config.CHECKPOINT_MONITOR,
        mode=config.CHECKPOINT_MODE,
        save_best_only=config.SAVE_BEST_ONLY,
        verbose=1
    )
    
    # Reduce learning rate when validation loss plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    
    callbacks = [early_stopping, checkpoint, reduce_lr]
    
    print("✓ Callbacks configured:")
    print(f"  - EarlyStopping (patience={config.EARLY_STOPPING_PATIENCE})")
    print(f"  - ModelCheckpoint (save to: {config.MODEL_PATH})")
    print(f"  - ReduceLROnPlateau (factor=0.5, patience=3)")
    
    return callbacks


def plot_training_history(history):
    """
    Plot and save training history (accuracy and loss curves).
    
    Creates a dual-panel plot showing:
    - Training vs Validation Accuracy
    - Training vs Validation Loss
    
    Args:
        history: Keras History object from model.fit()
    """
    print("\nGenerating training visualizations...")
    
    # Extract history data
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(1, len(acc) + 1)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
    ax1.plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(epochs_range, loss, 'b-', label='Training Loss', linewidth=2)
    ax2.plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(config.PLOTS_DIR, 'training_history.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training plots saved to: {plot_path}")
    
    plt.close()


def save_training_history(history):
    """
    Save training history to JSON file for later analysis.
    
    Args:
        history: Keras History object from model.fit()
    """
    print("Saving training history...")
    
    # Convert history to dictionary (make numpy arrays serializable)
    history_dict = {
        key: [float(val) for val in values]
        for key, values in history.history.items()
    }
    
    # Add metadata
    history_dict['metadata'] = {
        'epochs_trained': len(history.history['loss']),
        'batch_size': config.BATCH_SIZE,
        'learning_rate': config.LEARNING_RATE,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save to JSON
    with open(config.HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=4)
    
    print(f"✓ Training history saved to: {config.HISTORY_PATH}")


def train_model():
    """
    Main training pipeline.
    
    Steps:
    1. Verify dataset
    2. Clean corrupted images
    3. Create data generators
    4. Build and compile model
    5. Train model with callbacks
    6. Save model and visualizations
    """
    print("\n" + "="*60)
    print("ORBITAL DEBRIS DETECTION - TRAINING PIPELINE")
    print("="*60)
    
    # Ensure output directories exist
    config.create_directories()
    
    # Step 1: Verify dataset
    if not verify_dataset_structure():
        print("\n❌ Dataset not found. Please add images to:")
        print("   dataset/debris/ and dataset/non_debris/")
        return
    
    # Step 2: Clean corrupted images
    print("\n" + "="*60)
    print("CLEANING DATASET")
    print("="*60)
    remove_corrupted_images(config.DEBRIS_DIR)
    remove_corrupted_images(config.NON_DEBRIS_DIR)
    
    # Step 3: Print dataset statistics
    debris_count, non_debris_count, total_count = print_dataset_statistics()
    
    if total_count == 0:
        print("\n❌ No images found in dataset. Aborting training.")
        return
    
    if total_count < 10:
        print("\n⚠ Warning: Very small dataset. Results may not be reliable.")
        print("   Consider adding more images for better performance.")
    
    # Step 4: Create data generators
    train_datagen, val_datagen = create_data_generators()
    train_generator, val_generator = create_generators(train_datagen, val_datagen)
    
    # Step 5: Build model
    model = build_cnn_model()
    
    # Print model summary
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    model.summary()
    print("="*60)
    
    # Step 6: Compile model
    model = compile_model(model)
    
    # Step 7: Create callbacks
    callbacks = create_callbacks()
    
    # Step 8: Train model
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Steps per epoch: {len(train_generator)}")
    print(f"Validation steps: {len(val_generator)}")
    print("="*60 + "\n")
    
    history = model.fit(
        train_generator,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=config.VERBOSE
    )
    
    # Step 9: Save results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    plot_training_history(history)
    save_training_history(history)
    
    # Final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"✓ Model saved to: {config.MODEL_PATH}")
    print(f"✓ History saved to: {config.HISTORY_PATH}")
    print(f"✓ Plots saved to: {config.PLOTS_DIR}")
    
    # Print final metrics
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"\nFinal Metrics:")
    print(f"  Training Accuracy:   {final_acc:.4f}")
    print(f"  Validation Accuracy: {final_val_acc:.4f}")
    print(f"  Training Loss:       {final_loss:.4f}")
    print(f"  Validation Loss:     {final_val_loss:.4f}")
    print("="*60 + "\n")


if __name__ == "__main__":
    train_model()
