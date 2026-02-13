"""
Inference Script for Orbital Debris Detection.

This script provides single-image inference capabilities:
- Load trained model
- Accept image path as input
- Preprocess image
- Generate prediction with confidence score
- Display result with visualization

Usage:
    python detect.py <image_path>
    python detect.py path/to/satellite_image.jpg

Author: Research Team
Date: February 2026
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from tensorflow import keras

import config
from preprocessing import prepare_single_image


def load_trained_model():
    """
    Load the trained orbital debris detection model.
    
    Returns:
        keras.Model: Loaded trained model
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"\n❌ Model not found at: {config.MODEL_PATH}\n"
            f"Please train the model first by running: python train.py"
        )
    
    print(f"Loading model from: {config.MODEL_PATH}")
    model = keras.models.load_model(config.MODEL_PATH)
    print(f"✓ Model loaded successfully")
    
    return model


def predict_image(model, image_path, display=True, save_result=True):
    """
    Predict whether an image contains orbital debris.
    
    Args:
        model: Trained Keras model
        image_path (str): Path to input image
        display (bool): Whether to display the result
        save_result (bool): Whether to save prediction visualization
        
    Returns:
        dict: Prediction results including class, confidence, and probabilities
    """
    print("\n" + "="*60)
    print("ORBITAL DEBRIS DETECTION - INFERENCE")
    print("="*60)
    print(f"Image: {image_path}")
    print("-"*60)
    
    # Preprocess image
    try:
        img_array = prepare_single_image(image_path)
    except FileNotFoundError:
        print(f"❌ Error: Image file not found: {image_path}")
        return None
    except ValueError as e:
        print(f"❌ Error: {str(e)}")
        return None
    
    # Make prediction
    prediction_proba = model.predict(img_array, verbose=0)[0][0]
    
    # Convert probability to binary prediction
    prediction_class = int(prediction_proba > config.CLASSIFICATION_THRESHOLD)
    predicted_label = config.CLASS_NAMES[prediction_class]
    
    # Determine confidence level
    confidence = prediction_proba if prediction_class == 1 else (1 - prediction_proba)
    
    # Determine confidence category
    if confidence >= config.HIGH_CONFIDENCE_THRESHOLD:
        confidence_level = "HIGH"
    elif confidence <= config.LOW_CONFIDENCE_THRESHOLD:
        confidence_level = "LOW"
    else:
        confidence_level = "MEDIUM"
    
    # Prepare results
    results = {
        'image_path': image_path,
        'predicted_class': predicted_label,
        'prediction_index': prediction_class,
        'confidence': confidence,
        'confidence_level': confidence_level,
        'debris_probability': prediction_proba,
        'non_debris_probability': 1 - prediction_proba
    }
    
    # Print results
    print_prediction_results(results)
    
    # Visualize results
    if display or save_result:
        visualize_prediction(image_path, results, save=save_result)
    
    return results


def print_prediction_results(results):
    """
    Print prediction results in a formatted manner.
    
    Args:
        results (dict): Prediction results dictionary
    """
    print("\nPREDICTION RESULTS")
    print("-"*60)
    print(f"Predicted Class:  {results['predicted_class'].upper()}")
    print(f"Confidence:       {results['confidence']*100:.2f}% ({results['confidence_level']})")
    print("-"*60)
    print(f"Class Probabilities:")
    print(f"  Debris:         {results['debris_probability']*100:.2f}%")
    print(f"  Non-Debris:     {results['non_debris_probability']*100:.2f}%")
    print("="*60 + "\n")


def visualize_prediction(image_path, results, save=True):
    """
    Create visualization of prediction with original image and results.
    
    Args:
        image_path (str): Path to original image
        results (dict): Prediction results dictionary
        save (bool): Whether to save the visualization
    """
    # Load original image
    img = Image.open(image_path)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Display image
    ax.imshow(img)
    ax.axis('off')
    
    # Determine color based on prediction
    if results['predicted_class'] == 'debris':
        color = 'red'
        emoji = '🛰️💥'
    else:
        color = 'green'
        emoji = '✓'
    
    # Create title with prediction info
    title = f"{emoji} PREDICTION: {results['predicted_class'].upper()}\n"
    title += f"Confidence: {results['confidence']*100:.1f}%"
    
    ax.set_title(title, fontsize=18, fontweight='bold', 
                 color=color, pad=20, bbox=dict(boxstyle='round', 
                 facecolor='white', edgecolor=color, linewidth=3))
    
    # Add probability bar
    fig.text(0.5, 0.05, 
             f"Debris: {results['debris_probability']*100:.1f}%  |  "
             f"Non-Debris: {results['non_debris_probability']*100:.1f}%",
             ha='center', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='lightyellow'))
    
    plt.tight_layout()
    
    # Save visualization
    if save:
        # Create filename from original image
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        save_path = os.path.join(config.PREDICTIONS_DIR, 
                                  f"{base_name}_prediction.png")
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Prediction visualization saved to: {save_path}")
    
    plt.close()


def batch_predict(model, image_dir, save_results=True):
    """
    Perform batch prediction on all images in a directory.
    
    Args:
        model: Trained Keras model
        image_dir (str): Directory containing images
        save_results (bool): Whether to save individual predictions
        
    Returns:
        list: List of prediction result dictionaries
    """
    print("\n" + "="*60)
    print("BATCH PREDICTION MODE")
    print("="*60)
    print(f"Directory: {image_dir}\n")
    
    if not os.path.exists(image_dir):
        print(f"❌ Directory not found: {image_dir}")
        return []
    
    # Get all image files
    image_files = []
    for filename in os.listdir(image_dir):
        if any(filename.lower().endswith(fmt) for fmt in config.SUPPORTED_FORMATS):
            image_files.append(os.path.join(image_dir, filename))
    
    if not image_files:
        print(f"❌ No supported images found in {image_dir}")
        print(f"   Supported formats: {', '.join(config.SUPPORTED_FORMATS)}")
        return []
    
    print(f"Found {len(image_files)} images to process\n")
    
    # Process each image
    results_list = []
    debris_count = 0
    non_debris_count = 0
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"\n[{idx}/{len(image_files)}] Processing: {os.path.basename(image_path)}")
        
        results = predict_image(model, image_path, display=False, save_result=save_results)
        
        if results:
            results_list.append(results)
            if results['predicted_class'] == 'debris':
                debris_count += 1
            else:
                non_debris_count += 1
    
    # Print summary
    print("\n" + "="*60)
    print("BATCH PREDICTION SUMMARY")
    print("="*60)
    print(f"Total images processed: {len(results_list)}")
    print(f"Debris detected:        {debris_count} ({debris_count/len(results_list)*100:.1f}%)")
    print(f"Non-debris:             {non_debris_count} ({non_debris_count/len(results_list)*100:.1f}%)")
    print("="*60 + "\n")
    
    return results_list


def main():
    """
    Main function for command-line interface.
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Orbital Debris Detection - Inference Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single image prediction:
    python detect.py satellite_image.jpg
    
  Batch prediction on directory:
    python detect.py --batch test_images/
    
  Prediction without saving visualization:
    python detect.py image.jpg --no-save
        """
    )
    
    parser.add_argument(
        'input_path',
        type=str,
        help='Path to input image or directory (for batch mode)'
    )
    
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Enable batch prediction mode for directory'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Don\'t save prediction visualizations'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=config.CLASSIFICATION_THRESHOLD,
        help=f'Classification threshold (default: {config.CLASSIFICATION_THRESHOLD})'
    )
    
    args = parser.parse_args()
    
    # Update threshold if specified
    if args.threshold != config.CLASSIFICATION_THRESHOLD:
        config.CLASSIFICATION_THRESHOLD = args.threshold
        print(f"Using custom threshold: {args.threshold}")
    
    # Ensure output directories exist
    config.create_directories()
    
    # Load model
    try:
        model = load_trained_model()
    except FileNotFoundError as e:
        print(str(e))
        sys.exit(1)
    
    # Run prediction
    try:
        if args.batch or os.path.isdir(args.input_path):
            # Batch mode
            batch_predict(model, args.input_path, save_results=not args.no_save)
        else:
            # Single image mode
            results = predict_image(model, args.input_path, 
                                   display=False, 
                                   save_result=not args.no_save)
            
            if results is None:
                sys.exit(1)
    
    except KeyboardInterrupt:
        print("\n\n⚠ Prediction interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # If no arguments provided, show usage
    if len(sys.argv) == 1:
        print("\n" + "="*60)
        print("ORBITAL DEBRIS DETECTION - INFERENCE SCRIPT")
        print("="*60)
        print("\nUsage:")
        print("  python detect.py <image_path>")
        print("\nExamples:")
        print("  python detect.py test_image.jpg")
        print("  python detect.py --batch test_images/")
        print("\nFor more options:")
        print("  python detect.py --help")
        print("="*60 + "\n")
        sys.exit(0)
    
    main()
