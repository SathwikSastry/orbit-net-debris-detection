"""
Data Preprocessing Module for Orbital Debris Detection.

This module handles:
- Loading image datasets from directory structure
- Image validation and corruption handling
- Dataset statistics and verification
- Data augmentation setup
- Train/validation split using generators

Author: Research Team
Date: February 2026
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import config


def verify_dataset_structure():
    """
    Verify that the dataset directory structure exists and is valid.
    
    Returns:
        bool: True if structure is valid, False otherwise
    """
    print("\n" + "="*60)
    print("DATASET VERIFICATION")
    print("="*60)
    
    if not os.path.exists(config.DATASET_DIR):
        print(f"❌ Dataset directory not found: {config.DATASET_DIR}")
        return False
    
    if not os.path.exists(config.DEBRIS_DIR):
        print(f"❌ Debris directory not found: {config.DEBRIS_DIR}")
        return False
    
    if not os.path.exists(config.NON_DEBRIS_DIR):
        print(f"❌ Non-debris directory not found: {config.NON_DEBRIS_DIR}")
        return False
    
    print("✓ Dataset directory structure is valid")
    return True


def count_images(directory):
    """
    Count valid images in a directory.
    
    Args:
        directory (str): Path to directory containing images
        
    Returns:
        int: Number of valid images
    """
    count = 0
    for filename in os.listdir(directory):
        if any(filename.lower().endswith(fmt) for fmt in config.SUPPORTED_FORMATS):
            count += 1
    return count


def remove_corrupted_images(directory):
    """
    Identify and remove corrupted images from a directory.
    
    Corrupted images can cause training failures. This function
    attempts to open each image and removes files that cannot be read.
    
    Args:
        directory (str): Path to directory to clean
        
    Returns:
        tuple: (valid_count, removed_count)
    """
    valid_count = 0
    removed_count = 0
    
    print(f"\nScanning: {os.path.basename(directory)}/")
    
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        
        # Skip if not an image file
        if not any(filename.lower().endswith(fmt) for fmt in config.SUPPORTED_FORMATS):
            continue
        
        try:
            # Try to open and verify the image
            with Image.open(filepath) as img:
                img.verify()  # Verify it's a valid image
            
            # Re-open to check if it can be loaded
            with Image.open(filepath) as img:
                img.load()  # Actually load the image data
            
            valid_count += 1
            
        except Exception as e:
            print(f"  ❌ Corrupted: {filename} - {str(e)}")
            try:
                os.remove(filepath)
                removed_count += 1
                print(f"     Removed corrupted file")
            except Exception as remove_error:
                print(f"     Could not remove: {remove_error}")
    
    print(f"  ✓ Valid images: {valid_count}")
    if removed_count > 0:
        print(f"  ⚠ Removed: {removed_count}")
    
    return valid_count, removed_count


def print_dataset_statistics():
    """
    Print comprehensive dataset statistics.
    
    Displays:
    - Number of debris vs non-debris images
    - Total dataset size
    - Class distribution
    - Expected train/val split sizes
    """
    debris_count = count_images(config.DEBRIS_DIR)
    non_debris_count = count_images(config.NON_DEBRIS_DIR)
    total_count = debris_count + non_debris_count
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Debris images:     {debris_count:>6}")
    print(f"Non-debris images: {non_debris_count:>6}")
    print(f"{'─'*60}")
    print(f"Total images:      {total_count:>6}")
    
    if total_count > 0:
        debris_pct = (debris_count / total_count) * 100
        non_debris_pct = (non_debris_count / total_count) * 100
        
        print(f"\nClass Distribution:")
        print(f"  Debris:     {debris_pct:>5.1f}%")
        print(f"  Non-debris: {non_debris_pct:>5.1f}%")
        
        # Calculate expected split sizes
        train_size = int(total_count * config.TRAIN_SPLIT)
        val_size = total_count - train_size
        
        print(f"\nExpected Split ({config.TRAIN_SPLIT*100:.0f}/{config.VAL_SPLIT*100:.0f}):")
        print(f"  Training:   {train_size:>6} images")
        print(f"  Validation: {val_size:>6} images")
        
        # Check class balance
        if abs(debris_pct - 50) > 20:
            print(f"\n⚠ Warning: Dataset is imbalanced!")
            print(f"  Consider using class weights or resampling techniques.")
    else:
        print("\n❌ No images found in dataset!")
        print("Please add images to dataset/debris/ and dataset/non_debris/")
    
    print("="*60 + "\n")
    
    return debris_count, non_debris_count, total_count


def create_data_generators():
    """
    Create ImageDataGenerator objects for training and validation.
    
    Training generator includes:
    - Rescaling (normalization to 0-1)
    - Random rotation
    - Random zoom
    - Horizontal flip
    - Width/height shift
    - Brightness adjustment
    
    Validation generator includes:
    - Rescaling only (no augmentation)
    
    Returns:
        tuple: (train_datagen, val_datagen)
    """
    print("\n" + "="*60)
    print("CREATING DATA GENERATORS")
    print("="*60)
    
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=config.RESCALE,
        rotation_range=config.ROTATION_RANGE,
        width_shift_range=config.WIDTH_SHIFT_RANGE,
        height_shift_range=config.HEIGHT_SHIFT_RANGE,
        zoom_range=config.ZOOM_RANGE,
        horizontal_flip=config.HORIZONTAL_FLIP,
        brightness_range=config.BRIGHTNESS_RANGE,
        fill_mode=config.FILL_MODE,
        validation_split=config.VAL_SPLIT  # Reserve data for validation
    )
    
    # Validation data generator (no augmentation, only rescaling)
    val_datagen = ImageDataGenerator(
        rescale=config.RESCALE,
        validation_split=config.VAL_SPLIT
    )
    
    print("✓ Training data generator created with augmentation:")
    print(f"  - Rotation range: ±{config.ROTATION_RANGE}°")
    print(f"  - Zoom range: ±{config.ZOOM_RANGE*100}%")
    print(f"  - Horizontal flip: {config.HORIZONTAL_FLIP}")
    print(f"  - Brightness range: {config.BRIGHTNESS_RANGE}")
    print("\n✓ Validation data generator created (rescaling only)")
    print("="*60 + "\n")
    
    return train_datagen, val_datagen


def create_generators(train_datagen, val_datagen):
    """
    Create flow_from_directory generators for training and validation.
    
    This creates memory-efficient batch generators that load and
    augment images on-the-fly during training.
    
    Args:
        train_datagen: Training ImageDataGenerator
        val_datagen: Validation ImageDataGenerator
        
    Returns:
        tuple: (train_generator, val_generator)
    """
    print("Creating batch generators...")
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        config.DATASET_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='binary',  # Binary classification
        shuffle=True,
        seed=config.RANDOM_SEED,
        subset='training'  # Use training subset
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        config.DATASET_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        shuffle=False,  # Don't shuffle validation data
        seed=config.RANDOM_SEED,
        subset='validation'  # Use validation subset
    )
    
    print(f"\n✓ Training generator: {train_generator.samples} images")
    print(f"✓ Validation generator: {val_generator.samples} images")
    print(f"✓ Batch size: {config.BATCH_SIZE}")
    print(f"✓ Steps per epoch: {len(train_generator)}")
    print(f"✓ Validation steps: {len(val_generator)}")
    
    # Print class indices
    print(f"\nClass indices: {train_generator.class_indices}")
    
    return train_generator, val_generator


def prepare_single_image(image_path):
    """
    Load and preprocess a single image for inference.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        numpy.ndarray: Preprocessed image array ready for prediction
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    try:
        # Load image and resize to target size
        img = image.load_img(image_path, target_size=config.IMG_SIZE)
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Normalize pixel values (0-1)
        img_array = img_array / 255.0
        
        # Add batch dimension (model expects 4D input: batch, height, width, channels)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
        
    except Exception as e:
        raise ValueError(f"Error loading image {image_path}: {str(e)}")


def main():
    """
    Main function to test preprocessing pipeline.
    
    Verifies dataset structure, removes corrupted images,
    and prints statistics.
    """
    print("\n" + "="*60)
    print("ORBITAL DEBRIS DETECTION - DATA PREPROCESSING")
    print("="*60)
    
    # Verify dataset structure
    if not verify_dataset_structure():
        print("\n❌ Please create the following directory structure:")
        print("   dataset/")
        print("     ├── debris/")
        print("     └── non_debris/")
        return
    
    # Clean corrupted images
    print("\n" + "="*60)
    print("CHECKING FOR CORRUPTED IMAGES")
    print("="*60)
    
    debris_valid, debris_removed = remove_corrupted_images(config.DEBRIS_DIR)
    non_debris_valid, non_debris_removed = remove_corrupted_images(config.NON_DEBRIS_DIR)
    
    total_removed = debris_removed + non_debris_removed
    if total_removed > 0:
        print(f"\n⚠ Removed {total_removed} corrupted image(s)")
    else:
        print(f"\n✓ No corrupted images found")
    
    # Print statistics
    print_dataset_statistics()
    
    # Test generator creation
    train_datagen, val_datagen = create_data_generators()
    
    # Check if dataset has images before creating generators
    debris_count = count_images(config.DEBRIS_DIR)
    non_debris_count = count_images(config.NON_DEBRIS_DIR)
    
    if debris_count > 0 or non_debris_count > 0:
        train_gen, val_gen = create_generators(train_datagen, val_datagen)
        print("\n✓ Preprocessing pipeline ready!")
    else:
        print("\n⚠ Add images to dataset before training")


if __name__ == "__main__":
    main()
