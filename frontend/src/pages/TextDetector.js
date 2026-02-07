import React, { useState } from 'react';
import axios from 'axios';

function TextDetector() {
  const [textInput, setTextInput] = useState('');
  const [urlInput, setUrlInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState('');
  const [confidence, setConfidence] = useState('');
  const [snippet, setSnippet] = useState('');

  const checkNews = async () => {
    const backendUrl = 'http://127.0.0.1:5000/predict';
    
    const body = {
      text: textInput || null,
      url: urlInput || null
    };

    setLoading(true);
    setPrediction('');
    setConfidence('');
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
          <div className="exclusive-badge">Exclusive</div>
          <div className="hero-content">
            <h2 className="hero-subtitle">Welcome to</h2>
            <h1 className="hero-title">Fake News Detector</h1>
            <p className="hero-description">
              Paste text or provide a URL and we'll check if it's real or fake news.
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
          
          <div className="or-divider">OR</div>
          
          <input
            className="url-input"
            type="text"
            placeholder="Article URL"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
          />
          
          <button
            className="check-button"
            onClick={checkNews}
            disabled={loading}
          >
            {loading ? (
              <div className="spinner"></div>
            ) : (
              'Check'
            )}
          </button>
        </div>

        {/* Result Card */}
        {prediction && (
          <div className={`result-card ${prediction.toLowerCase().includes('fake') ? 'fake' : 'real'}`}>
            <p className="result-prediction">
              <strong>Prediction:</strong> {prediction}
            </p>
            <p className="result-confidence">
              <strong>Confidence:</strong> {confidence}
            </p>
            <p className="result-snippet-label">
              <strong>Snippet:</strong>
            </p>
            <p className="result-snippet">{snippet}</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default TextDetector;