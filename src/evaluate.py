"""
Model Evaluation Module for Orbital Debris Detection.

This module provides comprehensive evaluation tools:
- Load trained model
- Evaluate on validation dataset
- Generate confusion matrix
- Calculate precision, recall, F1 score
- Visualize predictions with confidence scores
- Generate detailed classification report

Author: Research Team
Date: February 2026
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

import tensorflow as tf
from tensorflow import keras

import config
from preprocessing import create_data_generators, create_generators


def load_model():
    """
    Load the trained CNN model from disk.
    
    Returns:
        keras.Model: Loaded model
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    print("\n" + "="*60)
    print("LOADING MODEL")
    print("="*60)
    
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {config.MODEL_PATH}\n"
            f"Please train the model first using train.py"
        )
    
    # Load model
    model = keras.models.load_model(config.MODEL_PATH)
    
    print(f"✓ Model loaded from: {config.MODEL_PATH}")
    print(f"  Model name: {model.name}")
    print(f"  Total parameters: {model.count_params():,}")
    print("="*60 + "\n")
    
    return model


def evaluate_model(model, val_generator):
    """
    Evaluate model on validation dataset.
    
    Args:
        model: Trained Keras model
        val_generator: Validation data generator
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    print("="*60)
    print("EVALUATING MODEL ON VALIDATION SET")
    print("="*60)
    
    # Evaluate using Keras built-in method
    results = model.evaluate(val_generator, verbose=1)
    
    # Extract metrics
    metrics_names = model.metrics_names
    evaluation_results = dict(zip(metrics_names, results))
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    for metric_name, value in evaluation_results.items():
        print(f"{metric_name.capitalize():.<30} {value:.4f}")
    print("="*60 + "\n")
    
    return evaluation_results


def generate_predictions(model, val_generator):
    """
    Generate predictions for entire validation set.
    
    Args:
        model: Trained Keras model
        val_generator: Validation data generator
        
    Returns:
        tuple: (y_true, y_pred, y_pred_proba)
    """
    print("Generating predictions on validation set...")
    
    # Reset generator
    val_generator.reset()
    
    # Get predictions (probabilities)
    y_pred_proba = model.predict(val_generator, verbose=1)
    
    # Convert probabilities to binary predictions
    y_pred = (y_pred_proba > config.CLASSIFICATION_THRESHOLD).astype(int).flatten()
    
    # Get true labels
    y_true = val_generator.classes
    
    print(f"✓ Generated predictions for {len(y_true)} images")
    
    return y_true, y_pred, y_pred_proba.flatten()


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Generate and plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot (optional)
    """
    print("\nGenerating confusion matrix...")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap=config.CONFUSION_MATRIX_CMAP,
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        cbar_kws={'label': 'Count'},
        square=True,
        linewidths=1,
        linecolor='gray'
    )
    
    plt.title('Confusion Matrix - Orbital Debris Detection', 
              fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    
    # Add percentage annotations
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            percentage = (cm[i, j] / total) * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='red')
    
    plt.tight_layout()
    
    # Save plot
    if save_path is None:
        save_path = os.path.join(config.PLOTS_DIR, 'confusion_matrix.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to: {save_path}")
    
    plt.close()
    
    return cm


def calculate_detailed_metrics(y_true, y_pred):
    """
    Calculate detailed classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        dict: Dictionary containing all metrics
    """
    print("\n" + "="*60)
    print("DETAILED METRICS")
    print("="*60)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    # Print metrics
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1 Score:  {f1:.4f}")
    
    # Calculate per-class metrics
    print("\n" + "-"*60)
    print("PER-CLASS METRICS")
    print("-"*60)
    
    # Generate classification report
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=config.CLASS_NAMES,
        digits=4
    )
    print(report)
    print("="*60 + "\n")
    
    return metrics


def plot_sample_predictions(model, val_generator, num_samples=9):
    """
    Display sample predictions with confidence scores.
    
    Args:
        model: Trained Keras model
        val_generator: Validation data generator
        num_samples: Number of samples to display
    """
    print(f"Generating {num_samples} sample predictions...")
    
    # Reset generator and get a batch
    val_generator.reset()
    x_batch, y_batch = next(val_generator)
    
    # Limit to num_samples
    x_batch = x_batch[:num_samples]
    y_batch = y_batch[:num_samples]
    
    # Get predictions
    predictions = model.predict(x_batch, verbose=0)
    
    # Create grid of subplots
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    axes = axes.flatten()
    
    for idx in range(num_samples):
        img = x_batch[idx]
        true_label = int(y_batch[idx])
        pred_proba = predictions[idx][0]
        pred_label = int(pred_proba > config.CLASSIFICATION_THRESHOLD)
        
        # Get class names
        true_class = config.CLASS_NAMES[true_label]
        pred_class = config.CLASS_NAMES[pred_label]
        
        # Determine if prediction is correct
        is_correct = (true_label == pred_label)
        color = 'green' if is_correct else 'red'
        
        # Plot image
        axes[idx].imshow(img)
        axes[idx].axis('off')
        
        # Create title with prediction info
        title = f"True: {true_class}\n"
        title += f"Pred: {pred_class} ({pred_proba*100:.1f}%)"
        
        axes[idx].set_title(title, color=color, fontsize=10, fontweight='bold')
    
    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Sample Predictions - Orbital Debris Detection', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save plot
    save_path = os.path.join(config.PLOTS_DIR, 'sample_predictions.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Sample predictions saved to: {save_path}")
    
    plt.close()


def plot_confidence_distribution(y_pred_proba, y_true):
    """
    Plot distribution of prediction confidence scores.
    
    Args:
        y_pred_proba: Prediction probabilities
        y_true: True labels
    """
    print("Generating confidence distribution plot...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Overall confidence distribution
    ax1.hist(y_pred_proba, bins=50, edgecolor='black', alpha=0.7)
    ax1.axvline(x=config.CLASSIFICATION_THRESHOLD, color='red', 
                linestyle='--', linewidth=2, label='Decision Threshold')
    ax1.set_xlabel('Prediction Confidence', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Prediction Confidence Distribution', 
                  fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Separated by true class
    debris_probs = y_pred_proba[y_true == 1]
    non_debris_probs = y_pred_proba[y_true == 0]
    
    ax2.hist(non_debris_probs, bins=30, alpha=0.5, label='Non-Debris (True)', 
             edgecolor='black', color='blue')
    ax2.hist(debris_probs, bins=30, alpha=0.5, label='Debris (True)', 
             edgecolor='black', color='orange')
    ax2.axvline(x=config.CLASSIFICATION_THRESHOLD, color='red', 
                linestyle='--', linewidth=2, label='Decision Threshold')
    ax2.set_xlabel('Prediction Confidence', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Confidence by True Class', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    save_path = os.path.join(config.PLOTS_DIR, 'confidence_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confidence distribution saved to: {save_path}")
    
    plt.close()


def main():
    """
    Main evaluation pipeline.
    
    Steps:
    1. Load trained model
    2. Create validation data generator
    3. Evaluate model
    4. Generate predictions
    5. Calculate metrics
    6. Create visualizations
    """
    print("\n" + "="*60)
    print("ORBITAL DEBRIS DETECTION - MODEL EVALUATION")
    print("="*60)
    
    # Ensure output directories exist
    config.create_directories()
    
    # Step 1: Load model
    try:
        model = load_model()
    except FileNotFoundError as e:
        print(f"\n❌ {str(e)}")
        return
    
    # Step 2: Create validation generator
    print("Creating validation data generator...")
    _, val_datagen = create_data_generators()
    _, val_generator = create_generators(
        ImageDataGenerator(rescale=config.RESCALE), 
        val_datagen
    )
    
    # Step 3: Evaluate model
    evaluation_results = evaluate_model(model, val_generator)
    
    # Step 4: Generate predictions
    y_true, y_pred, y_pred_proba = generate_predictions(model, val_generator)
    
    # Step 5: Calculate detailed metrics
    metrics = calculate_detailed_metrics(y_true, y_pred)
    
    # Step 6: Generate visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Confusion matrix
    cm = plot_confusion_matrix(y_true, y_pred)
    
    # Sample predictions
    plot_sample_predictions(model, val_generator, num_samples=config.NUM_SAMPLE_PREDICTIONS)
    
    # Confidence distribution
    plot_confidence_distribution(y_pred_proba, y_true)
    
    # Final summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)
    print(f"✓ All visualizations saved to: {config.PLOTS_DIR}")
    print(f"\nKey Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print("="*60 + "\n")


# Import ImageDataGenerator for validation generator creation
from tensorflow.keras.preprocessing.image import ImageDataGenerator


if __name__ == "__main__":
    main()
