from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_pymongo import PyMongo
from datetime import datetime, timedelta
import joblib
import os
import traceback
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing import image as keras_image
from newspaper import Article
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)

# MongoDB Configuration
app.config['MONGO_URI'] = 'mongodb://localhost:27017/fake_news_db'
mongo = PyMongo(app)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

# Load text model artifacts
tokenizer = None
config = None
model = None

try:
    tokenizer = joblib.load(os.path.join(MODEL_DIR, 'tokenizer.joblib'))
    config = joblib.load(os.path.join(MODEL_DIR, 'config.joblib'))
    model = load_model(os.path.join(MODEL_DIR, 'fake_news_lstm.h5'))
    print("✓ Text model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Warning: text model/tokenizer not found or failed to load.")
    print(f"Error: {e}")
    print("Run train_and_save.py to create model artifacts.")

# Load image model artifacts
image_model = None
image_config = None

try:
    image_model = load_model(os.path.join(MODEL_DIR, 'ai_image_detector.h5'))
    image_config = joblib.load(os.path.join(MODEL_DIR, 'image_config.joblib'))
    print("✓ Image model loaded successfully!")
except Exception as e:
    print(f"Warning: image model not found or failed to load.")
    print(f"Error: {e}")
    print("Run train_image_detector.py to create image model.")

def extract_text_from_url(url):
    """Extract article text from URL using newspaper3k"""
    try:
        art = Article(url)
        art.download()
        art.parse()
        return art.text
    except Exception as e:
        raise Exception(f"Failed to extract text from URL: {str(e)}")

@app.route('/predict', methods=['POST'])
def predict():
    """Predict if news article is fake or real"""
    try:
        data = request.get_json(force=True)
        text = data.get('text')
        url = data.get('url')
        
        input_type = 'text' if text else 'url'
        original_input = text if text else url
        
        # Get text from URL if provided
        if not text and url:
            text = extract_text_from_url(url)
        
        # Validate input
        if not text:
            return jsonify({'error': 'No text or url provided'}), 400
        
        # Check if model is loaded
        if tokenizer is None or model is None or config is None:
            return jsonify({
                'error': 'Model not available on server. Please run training script to generate model artifacts.'
            }), 500
        
        # Preprocess text
        seq = tokenizer.texts_to_sequences([text])
        X = pad_sequences(
            seq, 
            maxlen=config.get('max_seq_len', 200), 
            padding='post', 
            truncating='post'
        )
        
        # Make prediction
        prob = float(model.predict(X, verbose=0)[0][0])
        pred = 'Fake' if prob >= 0.5 else 'Real'
        
        # Save to MongoDB
        try:
            prediction_doc = {
                'type': 'text',
                'timestamp': datetime.utcnow(),
                'input_type': input_type,
                'input_data': original_input[:1000] if original_input else '',
                'prediction': pred,
                'confidence': round(prob, 4),
                'text_snippet': text[:800]
            }
            mongo.db.predictions.insert_one(prediction_doc)
            print(f"✓ Saved prediction to MongoDB: {pred}")
        except Exception as db_error:
            print(f"⚠ MongoDB error: {db_error}")
            # Continue even if database fails
        
        # Return results
        return jsonify({
            'prediction': pred,
            'confidence': prob,
            'text_snippet': text[:800]
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict_image', methods=['POST'])
def predict_image():
    """Predict if image is AI-generated or real"""
    try:
        # Check if model is loaded
        if image_model is None or image_config is None:
            return jsonify({
                'error': 'Image model not available on server. Please run train_image_detector.py to generate model.'
            }), 500
        
        # Get image from request
        data = request.get_json(force=True)
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize to model input size
        img_size = image_config.get('img_size', 224)
        img = img.resize((img_size, img_size))
        
        # Convert to array and preprocess
        img_array = keras_image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Make prediction
        prob = float(image_model.predict(img_array, verbose=0)[0][0])
        
        # Class names: 0=AI Generated, 1=Real
        pred = 'Real' if prob >= 0.5 else 'AI Generated'
        confidence = prob if prob >= 0.5 else (1 - prob)
        
        # Save to MongoDB
        try:
            prediction_doc = {
                'type': 'image',
                'timestamp': datetime.utcnow(),
                'prediction': pred,
                'confidence': round(float(confidence), 4)
            }
            mongo.db.predictions.insert_one(prediction_doc)
            print(f"✓ Saved image prediction to MongoDB: {pred}")
        except Exception as db_error:
            print(f"⚠ MongoDB error: {db_error}")
            # Continue even if database fails
        
        return jsonify({
            'prediction': pred,
            'confidence': confidence
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/analytics', methods=['GET'])
def get_analytics():
    """Get analytics data for dashboard"""
    try:
        # Total checks
        total_checks = mongo.db.predictions.count_documents({})
        
        # Text predictions stats
        total_text = mongo.db.predictions.count_documents({'type': 'text'})
        fake_count = mongo.db.predictions.count_documents({
            'type': 'text', 
            'prediction': 'Fake'
        })
        real_count = mongo.db.predictions.count_documents({
            'type': 'text', 
            'prediction': 'Real'
        })
        
        # Image predictions stats
        total_images = mongo.db.predictions.count_documents({'type': 'image'})
        ai_generated = mongo.db.predictions.count_documents({
            'type': 'image',
            'prediction': 'AI Generated'
        })
        real_images = mongo.db.predictions.count_documents({
            'type': 'image',
            'prediction': 'Real'
        })
        
        # Recent predictions (last 10)
        recent_predictions = list(mongo.db.predictions.find(
            {},
            {'_id': 0, 'input_data': 0, 'text_snippet': 0}
        ).sort('timestamp', -1).limit(10))
        
        # Convert datetime to string for JSON serialization
        for pred in recent_predictions:
            if 'timestamp' in pred:
                pred['timestamp'] = pred['timestamp'].isoformat()
        
        # Daily stats (last 7 days)
        daily_stats = []
        for i in range(7):
            date = datetime.utcnow() - timedelta(days=i)
            start_date = date.replace(hour=0, minute=0, second=0, microsecond=0)
            end_date = start_date + timedelta(days=1)
            
            count = mongo.db.predictions.count_documents({
                'timestamp': {
                    '$gte': start_date,
                    '$lt': end_date
                }
            })
            
            daily_stats.append({
                'date': start_date.strftime('%Y-%m-%d'),
                'count': count
            })
        
        return jsonify({
            'success': True,
            'total_checks': total_checks,
            'text_analysis': {
                'total': total_text,
                'fake': fake_count,
                'real': real_count
            },
            'image_analysis': {
                'total': total_images,
                'ai_generated': ai_generated,
                'real': real_images
            },
            'recent_predictions': recent_predictions,
            'daily_stats': list(reversed(daily_stats))
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    text_model_status = 'loaded' if model is not None else 'not loaded'
    image_model_status = 'loaded' if image_model is not None else 'not loaded'
    
    # Check MongoDB connection
    try:
        mongo.db.command('ping')
        db_status = 'connected'
    except Exception:
        db_status = 'disconnected'
    
    return jsonify({
        'status': 'running',
        'text_model': text_model_status,
        'image_model': image_model_status,
        'database': db_status
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FAKE NEWS DETECTOR API - with MongoDB")
    print("="*60)
    
    # Check MongoDB connection
    try:
        mongo.db.command('ping')
        print("✓ MongoDB connected successfully!")
    except Exception as e:
        print(f"✗ MongoDB connection failed: {e}")
        print("  Make sure MongoDB service is running")
        print("  Run: net start MongoDB")
    
    if model is not None:
        print("✓ Text model loaded and ready!")
    else:
        print("✗ Text model not loaded. Run train_and_save.py first.")
    
    if image_model is not None:
        print("✓ Image model loaded and ready!")
    else:
        print("✗ Image model not loaded. Run train_image_detector.py first.")
    
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)