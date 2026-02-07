import React, { useState, useRef } from 'react';
import axios from 'axios';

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

export default ImageDetector;