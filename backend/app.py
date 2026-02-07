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
import torch
from transformers import BertTokenizer, BertForSequenceClassification

app = Flask(__name__)
CORS(app)

# MongoDB Configuration
app.config['MONGO_URI'] = 'mongodb://localhost:27017/fake_news_db'
mongo = PyMongo(app)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

# Load LSTM model artifacts
tokenizer = None
config = None
model = None

try:
    tokenizer = joblib.load(os.path.join(MODEL_DIR, 'tokenizer.joblib'))
    config = joblib.load(os.path.join(MODEL_DIR, 'config.joblib'))
    model = load_model(os.path.join(MODEL_DIR, 'fake_news_lstm.h5'))
    print("✓ LSTM model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Warning: LSTM model/tokenizer not found or failed to load.")
    print(f"Error: {e}")

# Load BERT model artifacts
bert_model = None
bert_tokenizer = None
bert_config = None

try:
    bert_model = BertForSequenceClassification.from_pretrained(
        os.path.join(MODEL_DIR, 'bert_fake_news')
    )
    bert_tokenizer = BertTokenizer.from_pretrained(
        os.path.join(MODEL_DIR, 'bert_fake_news')
    )
    bert_config = joblib.load(os.path.join(MODEL_DIR, 'bert_config.joblib'))
    bert_model.eval()  # Set to evaluation mode
    print("✓ BERT model loaded successfully!")
except Exception as e:
    print(f"Warning: BERT model not found or failed to load.")
    print(f"Error: {e}")
    print("Run train_bert_model.py to create BERT model.")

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

def extract_text_from_url(url):
    """Extract article text from URL using newspaper3k"""
    try:
        art = Article(url)
        art.download()
        art.parse()
        return art.text
    except Exception as e:
        raise Exception(f"Failed to extract text from URL: {str(e)}")

def predict_with_lstm(text):
    """Predict using LSTM model"""
    if tokenizer is None or model is None or config is None:
        return None
    
    seq = tokenizer.texts_to_sequences([text])
    X = pad_sequences(
        seq, 
        maxlen=config.get('max_seq_len', 200), 
        padding='post', 
        truncating='post'
    )
    prob = float(model.predict(X, verbose=0)[0][0])
    return prob

def predict_with_bert(text):
    """Predict using BERT model"""
    if bert_model is None or bert_tokenizer is None or bert_config is None:
        return None
    
    # Tokenize
    inputs = bert_tokenizer(
        text,
        max_length=bert_config.get('max_length', 128),
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # Predict
    with torch.no_grad():
        outputs = bert_model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        # Get probability for "Fake" class (class 1)
        prob = float(probabilities[0][1].item())
    
    return prob

def calculate_consensus(lstm_prob, bert_prob):
    """
    Calculate consensus score between LSTM and BERT
    Higher score means both models agree more
    """
    if lstm_prob is None or bert_prob is None:
        return 0.0
    
    # Calculate agreement (inverse of difference)
    difference = abs(lstm_prob - bert_prob)
    consensus = 1.0 - difference
    
    return round(consensus, 4)

@app.route('/predict', methods=['POST'])
def predict():
    """Predict if news article is fake or real (LSTM only - for backward compatibility)"""
    try:
        data = request.get_json(force=True)
        text = data.get('text')
        url = data.get('url')
        
        input_type = 'text' if text else 'url'
        original_input = text if text else url
        
        if not text and url:
            text = extract_text_from_url(url)
        
        if not text:
            return jsonify({'error': 'No text or url provided'}), 400
        
        if tokenizer is None or model is None or config is None:
            return jsonify({
                'error': 'Model not available on server.'
            }), 500
        
        prob = predict_with_lstm(text)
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
                'text_snippet': text[:800],
                'model': 'LSTM'
            }
            mongo.db.predictions.insert_one(prediction_doc)
        except Exception as db_error:
            print(f"⚠ MongoDB error: {db_error}")
        
        return jsonify({
            'prediction': pred,
            'confidence': prob,
            'text_snippet': text[:800]
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict_with_bert', methods=['POST'])
def predict_with_both_models():
    """
    Predict using BOTH LSTM and BERT models
    Returns consensus score and individual predictions
    """
    try:
        data = request.get_json(force=True)
        text = data.get('text')
        url = data.get('url')
        
        input_type = 'text' if text else 'url'
        original_input = text if text else url
        
        if not text and url:
            text = extract_text_from_url(url)
        
        if not text:
            return jsonify({'error': 'No text or url provided'}), 400
        
        # Get predictions from both models
        lstm_prob = predict_with_lstm(text)
        bert_prob = predict_with_bert(text)
        
        if lstm_prob is None and bert_prob is None:
            return jsonify({'error': 'No models available'}), 500
        
        # Calculate consensus
        if lstm_prob is not None and bert_prob is not None:
            consensus = calculate_consensus(lstm_prob, bert_prob)
            # Average the probabilities
            avg_prob = (lstm_prob + bert_prob) / 2.0
            pred = 'Fake' if avg_prob >= 0.5 else 'Real'
        elif lstm_prob is not None:
            consensus = 0.0
            avg_prob = lstm_prob
            pred = 'Fake' if lstm_prob >= 0.5 else 'Real'
        else:
            consensus = 0.0
            avg_prob = bert_prob
            pred = 'Fake' if bert_prob >= 0.5 else 'Real'
        
        # Save to MongoDB
        try:
            prediction_doc = {
                'type': 'text',
                'timestamp': datetime.utcnow(),
                'input_type': input_type,
                'input_data': original_input[:1000] if original_input else '',
                'prediction': pred,
                'confidence': round(avg_prob, 4),
                'lstm_confidence': round(lstm_prob, 4) if lstm_prob else None,
                'bert_confidence': round(bert_prob, 4) if bert_prob else None,
                'consensus_score': round(consensus, 4),
                'text_snippet': text[:800],
                'model': 'LSTM+BERT'
            }
            mongo.db.predictions.insert_one(prediction_doc)
            print(f"✓ Saved double-verification to MongoDB: {pred} (Consensus: {consensus:.2f})")
        except Exception as db_error:
            print(f"⚠ MongoDB error: {db_error}")
        
        return jsonify({
            'prediction': pred,
            'confidence': avg_prob,
            'lstm_confidence': lstm_prob if lstm_prob else 0.0,
            'bert_confidence': bert_prob if bert_prob else 0.0,
            'consensus_score': consensus,
            'text_snippet': text[:800]
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict_image', methods=['POST'])
def predict_image():
    """Predict if image is AI-generated or real"""
    try:
        if image_model is None or image_config is None:
            return jsonify({
                'error': 'Image model not available on server.'
            }), 500
        
        data = request.get_json(force=True)
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_size = image_config.get('img_size', 224)
        img = img.resize((img_size, img_size))
        
        img_array = keras_image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        prob = float(image_model.predict(img_array, verbose=0)[0][0])
        
        pred = 'Real' if prob >= 0.5 else 'AI Generated'
        confidence = prob if prob >= 0.5 else (1 - prob)
        
        try:
            prediction_doc = {
                'type': 'image',
                'timestamp': datetime.utcnow(),
                'prediction': pred,
                'confidence': round(float(confidence), 4)
            }
            mongo.db.predictions.insert_one(prediction_doc)
        except Exception as db_error:
            print(f"⚠ MongoDB error: {db_error}")
        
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
        total_checks = mongo.db.predictions.count_documents({})
        
        total_text = mongo.db.predictions.count_documents({'type': 'text'})
        fake_count = mongo.db.predictions.count_documents({
            'type': 'text', 
            'prediction': 'Fake'
        })
        real_count = mongo.db.predictions.count_documents({
            'type': 'text', 
            'prediction': 'Real'
        })
        
        total_images = mongo.db.predictions.count_documents({'type': 'image'})
        ai_generated = mongo.db.predictions.count_documents({
            'type': 'image',
            'prediction': 'AI Generated'
        })
        real_images = mongo.db.predictions.count_documents({
            'type': 'image',
            'prediction': 'Real'
        })
        
        recent_predictions = list(mongo.db.predictions.find(
            {},
            {'_id': 0, 'input_data': 0, 'text_snippet': 0}
        ).sort('timestamp', -1).limit(10))
        
        for pred in recent_predictions:
            if 'timestamp' in pred:
                pred['timestamp'] = pred['timestamp'].isoformat()
        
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
        
        # Calculate average consensus score
        bert_predictions = list(mongo.db.predictions.find(
            {'consensus_score': {'$exists': True}},
            {'consensus_score': 1}
        ))
        avg_consensus = sum(p['consensus_score'] for p in bert_predictions) / len(bert_predictions) if bert_predictions else 0
        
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
            'daily_stats': list(reversed(daily_stats)),
            'average_consensus_score': round(avg_consensus, 4)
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
    lstm_status = 'loaded' if model is not None else 'not loaded'
    bert_status = 'loaded' if bert_model is not None else 'not loaded'
    image_status = 'loaded' if image_model is not None else 'not loaded'
    
    try:
        mongo.db.command('ping')
        db_status = 'connected'
    except Exception:
        db_status = 'disconnected'
    
    return jsonify({
        'status': 'running',
        'models': {
            'lstm': lstm_status,
            'bert': bert_status,
            'image': image_status
        },
        'database': db_status,
        'features': {
            'double_verification': bert_model is not None and model is not None,
            'consensus_scoring': bert_model is not None and model is not None
        }
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FAKE NEWS DETECTOR API - with BERT Double-Verification")
    print("="*60)
    
    try:
        mongo.db.command('ping')
        print("✓ MongoDB connected successfully!")
    except Exception as e:
        print(f"✗ MongoDB connection failed: {e}")
    
    if model is not None:
        print("✓ LSTM model loaded and ready!")
    else:
        print("✗ LSTM model not loaded.")
    
    if bert_model is not None:
        print("✓ BERT model loaded and ready!")
    else:
        print("✗ BERT model not loaded. Run train_bert_model.py")
    
    if image_model is not None:
        print("✓ Image model loaded and ready!")
    else:
        print("✗ Image model not loaded.")
    
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)