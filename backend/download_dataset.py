"""
CIFAKE Dataset Downloader
Automatically downloads the CIFAKE dataset from Kaggle
"""

import os
import sys

print("=" * 70)
print("CIFAKE DATASET DOWNLOADER")
print("=" * 70)

# Check if kaggle is installed
try:
    import kaggle
    print("\n✓ Kaggle library found")
except ImportError:
    print("\n❌ Kaggle library not installed!")
    print("\nInstalling kaggle...")
    os.system("pip install kaggle")
    print("\nPlease restart this script after installation.")
    sys.exit(1)

# Check for kaggle.json
kaggle_dir = os.path.expanduser("~/.kaggle")
kaggle_json = os.path.join(kaggle_dir, "kaggle.json")

if not os.path.exists(kaggle_json):
    print("\n❌ Kaggle API credentials not found!")
    print("\n" + "=" * 70)
    print("SETUP KAGGLE API CREDENTIALS")
    print("=" * 70)
    print("\n1. Go to: https://www.kaggle.com/settings")
    print("2. Scroll to 'API' section")
    print("3. Click 'Create New API Token'")
    print("4. This downloads kaggle.json")
    print("\n5. Move kaggle.json to:")
    if os.name == 'nt':  # Windows
        print(f"   {os.path.join(os.path.expanduser('~'), '.kaggle', 'kaggle.json')}")
        print("\n   Quick command:")
        print(f"   mkdir %USERPROFILE%\\.kaggle")
        print(f"   move Downloads\\kaggle.json %USERPROFILE%\\.kaggle\\")
    else:  # Linux/Mac
        print(f"   ~/.kaggle/kaggle.json")
        print("\n   Quick command:")
        print(f"   mkdir -p ~/.kaggle")
        print(f"   mv ~/Downloads/kaggle.json ~/.kaggle/")
    
    print("\n" + "=" * 70)
    sys.exit(1)

print(f"✓ Kaggle credentials found at: {kaggle_json}")

# Download dataset
print("\n" + "=" * 70)
print("DOWNLOADING CIFAKE DATASET")
print("=" * 70)
print("\nDataset: CIFAKE - Real and AI-Generated Images")
print("Size: ~2GB")
print("Images: 60,000 (30k AI + 30k Real)")
print("\nThis will take 5-15 minutes depending on your internet speed...")

dataset_path = 'data/cifake'

if os.path.exists(dataset_path):
    file_count = sum([len(files) for r, d, files in os.walk(dataset_path)])
    if file_count > 1000:
        print(f"\n✓ Dataset already exists with {file_count} files")
        print(f"Location: {os.path.abspath(dataset_path)}")
        
        response = input("\nDownload again? (y/n): ").lower()
        if response != 'y':
            print("\nSkipping download. You can now run:")
            print("  python train_image_detector.py")
            sys.exit(0)

print("\nDownloading... Please wait...")

try:
    # Create directory
    os.makedirs('data', exist_ok=True)
    
    # Download and unzip
    kaggle.api.dataset_download_files(
        'birdy654/cifake-real-and-ai-generated-synthetic-images',
        path='data',
        unzip=True
    )
    
    print("\n✓ Download complete!")
    
    # Check what was downloaded
    if os.path.exists('data/train'):
        # Dataset has train folder structure
        print("\n✓ Dataset structure: train/FAKE and train/REAL")
        
        # Move to cifake folder and rename
        if not os.path.exists(dataset_path):
            os.makedirs(dataset_path, exist_ok=True)
        
        # Rename folders
        import shutil
        if os.path.exists('data/train/FAKE'):
            shutil.move('data/train/FAKE', os.path.join(dataset_path, 'ai'))
        if os.path.exists('data/train/REAL'):
            shutil.move('data/train/REAL', os.path.join(dataset_path, 'real'))
        
        # Remove empty train folder
        try:
            os.rmdir('data/train')
        except:
            pass
    
    elif os.path.exists('data/FAKE') and os.path.exists('data/REAL'):
        # Direct structure
        print("\n✓ Dataset structure: FAKE and REAL")
        
        import shutil
        os.makedirs(dataset_path, exist_ok=True)
        shutil.move('data/FAKE', os.path.join(dataset_path, 'ai'))
        shutil.move('data/REAL', os.path.join(dataset_path, 'real'))
    
    # Count files
    ai_path = os.path.join(dataset_path, 'ai')
    real_path = os.path.join(dataset_path, 'real')
    
    if os.path.exists(ai_path) and os.path.exists(real_path):
        ai_count = len([f for f in os.listdir(ai_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
        real_count = len([f for f in os.listdir(real_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        print("\n" + "=" * 70)
        print("✅ DATASET READY!")
        print("=" * 70)
        print(f"\nLocation: {os.path.abspath(dataset_path)}")
        print(f"AI-generated images: {ai_count:,}")
        print(f"Real images: {real_count:,}")
        print(f"Total: {ai_count + real_count:,}")
        
        print("\n" + "=" * 70)
        print("NEXT STEPS")
        print("=" * 70)
        print("\n1. Train the model:")
        print("   python train_image_detector.py")
        print("\n2. After training completes (~30-60 min), start backend:")
        print("   python app.py")
        print("\n3. Test in your React app!")
        print("\n" + "=" * 70)
    else:
        print("\n⚠ Warning: Expected folder structure not found")
        print("Please check the data/ folder manually")

except Exception as e:
    print(f"\n❌ Error downloading dataset: {e}")
    print("\n" + "=" * 70)
    print("ALTERNATIVE: MANUAL DOWNLOAD")
    print("=" * 70)
    print("\n1. Go to: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images")
    print("2. Click 'Download' button")
    print("3. Extract the zip file")
    print("4. Move folders to:")
    print(f"   {os.path.abspath(dataset_path)}/ai/")
    print(f"   {os.path.abspath(dataset_path)}/real/")
    print("\n" + "=" * 70)