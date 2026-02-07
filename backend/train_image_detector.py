"""
AI IMAGE DETECTOR - PRODUCTION TRAINING SCRIPT (FIXED)
Uses real CIFAKE dataset from Kaggle (60,000 images)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import joblib

# ============================================
# CONFIGURATION
# ============================================
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.0001

print("=" * 70)
print("AI IMAGE DETECTOR - PRODUCTION TRAINING")
print("Using Real Dataset (CIFAKE or Manual)")
print("=" * 70)

# ============================================
# DATASET SETUP (FIXED)
# ============================================
def setup_dataset():
    """Setup dataset - checks for ai/ and real/ folders"""
    
    # Check for CIFAKE dataset
    cifake_path = 'data/cifake'
    manual_path = 'data/images'
    
    # Check CIFAKE first
    if os.path.exists(cifake_path):
        ai_folder = os.path.join(cifake_path, 'ai')
        real_folder = os.path.join(cifake_path, 'real')
        
        if os.path.exists(ai_folder) and os.path.exists(real_folder):
            ai_count = len([f for f in os.listdir(ai_folder) if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))])
            real_count = len([f for f in os.listdir(real_folder) if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))])
            
            print(f"\n✓ Found CIFAKE dataset at: {cifake_path}")
            print(f"  - AI images: {ai_count:,}")
            print(f"  - Real images: {real_count:,}")
            print(f"  - Total: {ai_count + real_count:,}")
            
            return cifake_path
    
    # Check for manual dataset
    if os.path.exists(manual_path):
        ai_folder = os.path.join(manual_path, 'ai')
        real_folder = os.path.join(manual_path, 'real')
        
        if os.path.exists(ai_folder) and os.path.exists(real_folder):
            ai_count = len([f for f in os.listdir(ai_folder) if f.endswith(('.jpg', '.jpeg', '.png'))])
            real_count = len([f for f in os.listdir(real_folder) if f.endswith(('.jpg', '.jpeg', '.png'))])
            
            print(f"\n✓ Found manual dataset at: {manual_path}")
            print(f"  - AI images: {ai_count:,}")
            print(f"  - Real images: {real_count:,}")
            
            if ai_count < 100 or real_count < 100:
                print("\n⚠ WARNING: Less than 100 images per class!")
                print("  For best results, you need at least 1000 images per class.")
            
            return manual_path
    
    # No dataset found
    print("\n" + "=" * 70)
    print("❌ NO DATASET FOUND!")
    print("=" * 70)
    print("\nChecked locations:")
    print(f"  - {os.path.abspath(cifake_path)}")
    print(f"  - {os.path.abspath(manual_path)}")
    print("\nMake sure folders exist:")
    print("  data/cifake/ai/")
    print("  data/cifake/real/")
    print("=" * 70)
    return None

# ============================================
# DATA GENERATORS
# ============================================
def create_data_generators(dataset_path):
    """Create training and validation data generators"""
    
    print("\n" + "=" * 70)
    print("CREATING DATA GENERATORS")
    print("=" * 70)
    
    # Training augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )
    
    print(f"\n✓ Training samples: {train_generator.samples:,}")
    print(f"✓ Validation samples: {val_generator.samples:,}")
    print(f"✓ Class mapping: {train_generator.class_indices}")
    print(f"✓ Batch size: {BATCH_SIZE}")
    
    return train_generator, val_generator

# ============================================
# MODEL BUILDING
# ============================================
def build_model():
    """Build AI image detection model"""
    
    print("\n" + "=" * 70)
    print("BUILDING MODEL")
    print("=" * 70)
    
    # Load EfficientNetB0 pre-trained on ImageNet
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build classifier on top
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        BatchNormalization(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    print(f"\n✓ Model architecture: EfficientNetB0 + Custom Classifier")
    print(f"✓ Total parameters: {model.count_params():,}")
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    return model

# ============================================
# TRAINING
# ============================================
def train_model(model, train_gen, val_gen):
    """Train the model"""
    
    print("\n" + "=" * 70)
    print("TRAINING MODEL")
    print("=" * 70)
    print(f"\nEpochs: {EPOCHS}")
    print(f"Estimated time: {EPOCHS * 2}-{EPOCHS * 4} minutes")
    print("Grab a coffee! ☕\n")
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'model_checkpoint_image.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    return history

# ============================================
# SAVE MODEL
# ============================================
def save_model(model, train_gen):
    """Save trained model and config"""
    
    print("\n" + "=" * 70)
    print("SAVING MODEL")
    print("=" * 70)
    
    # Create directory
    os.makedirs('model', exist_ok=True)
    
    # Load best weights
    try:
        model.load_weights('model_checkpoint_image.h5')
        print("\n✓ Loaded best checkpoint weights")
    except Exception as e:
        print(f"\n⚠ Warning: Could not load checkpoint: {e}")
        print("  Using final weights instead")
    
    # Save model
    model.save('model/ai_image_detector.h5')
    print("✓ Model saved: model/ai_image_detector.h5")
    
    # Save config
    config = {
        'img_size': IMG_SIZE,
        'class_indices': train_gen.class_indices,
        'class_names': {v: k for k, v in train_gen.class_indices.items()}
    }
    joblib.dump(config, 'model/image_config.joblib')
    print("✓ Config saved: model/image_config.joblib")
    
    # Print class mapping
    print(f"\n✓ Class mapping:")
    for idx, name in config['class_names'].items():
        print(f"  {idx} = {name}")

# ============================================
# MAIN
# ============================================
def main():
    print("\n")
    
    # Step 1: Setup dataset
    dataset_path = setup_dataset()
    if dataset_path is None:
        print("\nDataset not found. Please check folder structure.\n")
        return
    
    # Step 2: Create data generators
    train_gen, val_gen = create_data_generators(dataset_path)
    
    # Step 3: Build model
    model = build_model()
    
    # Step 4: Train
    history = train_model(model, train_gen, val_gen)
    
    # Step 5: Save
    save_model(model, train_gen)
    
    # Final results
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    
    final_train_acc = history.history['accuracy'][-1] * 100
    final_val_acc = history.history['val_accuracy'][-1] * 100
    
    print(f"\nFinal Results:")
    print(f"  Training Accuracy:   {final_train_acc:.2f}%")
    print(f"  Validation Accuracy: {final_val_acc:.2f}%")
    
    if final_val_acc > 85:
        print("\n🎉 Excellent! Your model is ready for production!")
    elif final_val_acc > 70:
        print("\n✓ Good! Model is working well.")
    else:
        print("\n⚠ Model accuracy is low. Consider:")
        print("  - Adding more training data")
        print("  - Training for more epochs")
        print("  - Using a larger dataset")
    
    print(f"\nNext steps:")
    print("  1. Run: python app.py")
    print("  2. Open your React app")
    print("  3. Test image detection!")
    print("\n" + "=" * 70 + "\n")

if __name__ == '__main__':
    main()