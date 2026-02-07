import React, { useState, useRef } from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import axios from 'axios';
import Analytics from './Analytics';
import './App.css';

// Navigation Component
function Navigation() {
  const location = useLocation();
  
  return (
    <nav className="navigation">
      <div className="nav-container">
        <div className="nav-brand">Fake News Detector</div>
        <div className="nav-links">
          <Link 
            to="/" 
            className={`nav-link ${location.pathname === '/' ? 'active' : ''}`}
          >
            Text Detection
          </Link>
          <Link 
            to="/image" 
            className={`nav-link ${location.pathname === '/image' ? 'active' : ''}`}
          >
            AI Image Detection
          </Link>
          <Link 
            to="/analytics" 
            className={`nav-link ${location.pathname === '/analytics' ? 'active' : ''}`}
          >
            Analytics
          </Link>
        </div>
      </div>
    </nav>
  );
}

// Text Detector Page Component
function TextDetector() {
  const [textInput, setTextInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState('');
  const [confidence, setConfidence] = useState('');
  const [lstmConfidence, setLstmConfidence] = useState('');
  const [bertConfidence, setBertConfidence] = useState('');
  const [consensusScore, setConsensusScore] = useState('');
  const [snippet, setSnippet] = useState('');

  const checkNews = async () => {
    const backendUrl = 'http://127.0.0.1:5000/predict_with_bert';
    
    const body = {
      text: textInput || null,
      url: null
    };

    setLoading(true);
    setPrediction('');
    setConfidence('');
    setLstmConfidence('');
    setBertConfidence('');
    setConsensusScore('');
    setSnippet('');

    try {
      const response = await axios.post(backendUrl, body, {
        headers: { 'Content-Type': 'application/json' }
      });

      if (response.status === 200) {
        const data = response.data;
        setPrediction(data.prediction || 'N/A');
        setConfidence(
          data.confidence != null
            ? (data.confidence * 100).toFixed(2) + '%'
            : ''
        );
        setLstmConfidence(
          data.lstm_confidence != null
            ? (data.lstm_confidence * 100).toFixed(2) + '%'
            : 'N/A'
        );
        setBertConfidence(
          data.bert_confidence != null
            ? (data.bert_confidence * 100).toFixed(2) + '%'
            : 'N/A'
        );
        setConsensusScore(
          data.consensus_score != null
            ? (data.consensus_score * 100).toFixed(1) + '%'
            : 'N/A'
        );
        setSnippet(data.text_snippet || '');
      }
    } catch (error) {
      if (error.response) {
        const errorMsg = error.response.data.error || JSON.stringify(error.response.data);
        setPrediction('Error: ' + errorMsg);
      } else {
        setPrediction('Network error: ' + error.message);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-content">
      {/* Hero Section */}
      <div className="hero-section">
        <div className="hero-overlay">
          <div className="exclusive-badge">BERT + LSTM</div>
          <div className="hero-content">
            <h2 className="hero-subtitle">Welcome to</h2>
            <h1 className="hero-title">Fake News Detector</h1>
            <p className="hero-description">
              Powered by dual AI models for maximum accuracy
            </p>
          </div>
        </div>
      </div>

      {/* Input Card */}
      <div className="container">
        <div className="input-card">
          <textarea
            className="text-input"
            placeholder="Paste article text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            rows={6}
          />
          
          <button
            className="check-button"
            onClick={checkNews}
            disabled={loading}
          >
            {loading ? (
              <div className="spinner"></div>
            ) : (
              'Analyze with Dual AI'
            )}
          </button>
        </div>

        {/* Result Card */}
        {prediction && (
          <div className={`result-card ${prediction.toLowerCase().includes('fake') ? 'fake' : 'real'}`}>
            <div className="result-header">
              <h3>Analysis Results</h3>
              {consensusScore && consensusScore !== 'N/A' && (
                <div className="consensus-badge">
                  <span className="consensus-icon">🤝</span>
                  <span>Model Agreement: {consensusScore}</span>
                </div>
              )}
            </div>
            
            <p className="result-prediction">
              <strong>Final Prediction:</strong> {prediction}
            </p>
            <p className="result-confidence">
              <strong>Overall Confidence:</strong> {confidence}
            </p>
            
            {/* Model Breakdown */}
            {lstmConfidence && lstmConfidence !== 'N/A' && (
              <div className="model-breakdown">
                <h4>Model Breakdown:</h4>
                <div className="model-scores">
                  <div className="model-score">
                    <span className="model-name">LSTM Model:</span>
                    <span className="model-value">{lstmConfidence}</span>
                  </div>
                  <div className="model-score">
                    <span className="model-name">BERT Model:</span>
                    <span className="model-value">{bertConfidence}</span>
                  </div>
                </div>
              </div>
            )}
            
            <p className="result-snippet-label">
              <strong>Text Snippet:</strong>
            </p>
            <p className="result-snippet">{snippet}</p>
            
            {consensusScore && parseFloat(consensusScore) < 70 && (
              <div className="confidence-note">
                ⚠️ Models show some disagreement. Consider additional verification.
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// Image Detector Page Component
function ImageDetector() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState('');
  const [confidence, setConfidence] = useState('');
  const fileInputRef = useRef(null);

  const handleImageSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      
      // Create preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setImagePreview(reader.result);
      };
      reader.readAsDataURL(file);
      
      // Clear previous results
      setPrediction('');
      setConfidence('');
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      const fakeEvent = { target: { files: [file] } };
      handleImageSelect(fakeEvent);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const checkImage = async () => {
    if (!selectedImage) {
      alert('Please select an image first');
      return;
    }

    const backendUrl = 'http://127.0.0.1:5000/predict_image';

    setLoading(true);
    setPrediction('');
    setConfidence('');

    try {
      // Convert image to base64
      const reader = new FileReader();
      reader.readAsDataURL(selectedImage);
      
      reader.onloadend = async () => {
        const base64Image = reader.result;
        
        try {
          const response = await axios.post(
            backendUrl,
            { image: base64Image },
            { headers: { 'Content-Type': 'application/json' } }
          );

          if (response.status === 200) {
            const data = response.data;
            setPrediction(data.prediction || 'N/A');
            setConfidence(
              data.confidence != null
                ? (data.confidence * 100).toFixed(2) + '%'
                : ''
            );
          }
        } catch (error) {
          if (error.response) {
            const errorMsg = error.response.data.error || JSON.stringify(error.response.data);
            setPrediction('Error: ' + errorMsg);
          } else {
            setPrediction('Network error: ' + error.message);
          }
        } finally {
          setLoading(false);
        }
      };
    } catch (error) {
      setPrediction('Error reading image: ' + error.message);
      setLoading(false);
    }
  };

  const clearImage = () => {
    setSelectedImage(null);
    setImagePreview(null);
    setPrediction('');
    setConfidence('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="page-content">
      {/* Hero Section */}
      <div className="hero-section image-hero">
        <div className="hero-overlay">
          <div className="exclusive-badge">AI Powered</div>
          <div className="hero-content">
            <h2 className="hero-subtitle">Detect AI Generated</h2>
            <h1 className="hero-title">Image Detection</h1>
            <p className="hero-description">
              Upload an image and we'll check if it's AI-generated or real.
            </p>
          </div>
        </div>
      </div>

      {/* Upload Card */}
      <div className="container">
        <div className="input-card">
          <div
            className="image-upload-zone"
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onClick={() => fileInputRef.current?.click()}
          >
            {imagePreview ? (
              <div className="image-preview-container">
                <img src={imagePreview} alt="Preview" className="image-preview" />
                <button className="clear-image-btn" onClick={(e) => {
                  e.stopPropagation();
                  clearImage();
                }}>
                  ✕ Remove
                </button>
              </div>
            ) : (
              <div className="upload-placeholder">
                <div className="upload-icon">📁</div>
                <p className="upload-text">Click to upload or drag and drop</p>
                <p className="upload-subtext">PNG, JPG, JPEG up to 10MB</p>
              </div>
            )}
          </div>
          
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleImageSelect}
            style={{ display: 'none' }}
          />
          
          <button
            className="check-button"
            onClick={checkImage}
            disabled={loading || !selectedImage}
          >
            {loading ? (
              <div className="spinner"></div>
            ) : (
              'Analyze Image'
            )}
          </button>
        </div>

        {/* Result Card */}
        {prediction && (
          <div className={`result-card ${prediction.toLowerCase().includes('ai') ? 'fake' : 'real'}`}>
            <p className="result-prediction">
              <strong>Prediction:</strong> {prediction}
            </p>
            <p className="result-confidence">
              <strong>Confidence:</strong> {confidence}
            </p>
            {prediction.toLowerCase().includes('error') && (
              <p className="error-note">
                Note: Make sure the image detection model is trained by running train_image_detector.py
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// Main App Component
function App() {
  return (
    <Router>
      <div className="app">
        <Navigation />
        <Routes>
          <Route path="/" element={<TextDetector />} />
          <Route path="/image" element={<ImageDetector />} />
          <Route path="/analytics" element={<Analytics />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;