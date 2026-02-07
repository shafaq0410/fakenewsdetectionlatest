import React, { useState, useEffect } from 'react';
import axios from 'axios';

function Analytics() {
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchAnalytics();
    // Refresh every 30 seconds
    const interval = setInterval(fetchAnalytics, 30000);
    return () => clearInterval(interval);
  }, []);

  const fetchAnalytics = async () => {
    try {
      const response = await axios.get('http://127.0.0.1:5000/analytics');
      if (response.status === 200 && response.data.success) {
        setAnalytics(response.data);
        setError('');
      }
    } catch (err) {
      setError('Failed to load analytics data');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="page-content">
        <div className="container">
          <div className="analytics-loading">
            <div className="spinner"></div>
            <p>Loading analytics...</p>
          </div>
        </div>
      </div>
    );
  }

  if (error || !analytics) {
    return (
      <div className="page-content">
        <div className="container">
          <div className="analytics-error">
            <h2>⚠️ {error || 'No data available'}</h2>
            <p>Make sure MongoDB is running and the backend is connected.</p>
            <button onClick={fetchAnalytics} className="retry-button">
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  const { total_checks, text_analysis, image_analysis, recent_predictions, daily_stats } = analytics;

  return (
    <div className="page-content">
      {/* Hero Section */}
      <div className="hero-section analytics-hero">
        <div className="hero-overlay">
          <div className="exclusive-badge">Analytics</div>
          <div className="hero-content">
            <h2 className="hero-subtitle">System Performance</h2>
            <h1 className="hero-title">Analytics Dashboard</h1>
            <p className="hero-description">
              Real-time insights into content verification and detection patterns
            </p>
          </div>
        </div>
      </div>

      <div className="container">
        {/* Stats Overview */}
        <div className="stats-grid">
          <div className="stat-card total">
            <div className="stat-icon">📊</div>
            <div className="stat-content">
              <h3>Total Checks</h3>
              <p className="stat-number">{total_checks.toLocaleString()}</p>
              <span className="stat-label">All time</span>
            </div>
          </div>

          <div className="stat-card text">
            <div className="stat-icon">📝</div>
            <div className="stat-content">
              <h3>Text Analysis</h3>
              <p className="stat-number">{text_analysis.total.toLocaleString()}</p>
              <span className="stat-label">
                {text_analysis.fake} fake · {text_analysis.real} real
              </span>
            </div>
          </div>

          <div className="stat-card image">
            <div className="stat-icon">🖼️</div>
            <div className="stat-content">
              <h3>Image Analysis</h3>
              <p className="stat-number">{image_analysis.total.toLocaleString()}</p>
              <span className="stat-label">
                {image_analysis.ai_generated} AI · {image_analysis.real} real
              </span>
            </div>
          </div>

          <div className="stat-card accuracy">
            <div className="stat-icon">🎯</div>
            <div className="stat-content">
              <h3>Fake Detection Rate</h3>
              <p className="stat-number">
                {text_analysis.total > 0
                  ? ((text_analysis.fake / text_analysis.total) * 100).toFixed(1)
                  : 0}%
              </p>
              <span className="stat-label">Of text analyzed</span>
            </div>
          </div>
        </div>

        {/* Charts Section */}
        <div className="charts-section">
          {/* Daily Activity Chart */}
          <div className="chart-card">
            <h3 className="chart-title">📈 Daily Activity (Last 7 Days)</h3>
            <div className="bar-chart">
              {daily_stats.map((stat, index) => {
                const maxCount = Math.max(...daily_stats.map(s => s.count), 1);
                const height = (stat.count / maxCount) * 100;
                const date = new Date(stat.date);
                const dayName = date.toLocaleDateString('en-US', { weekday: 'short' });
                
                return (
                  <div key={index} className="bar-item">
                    <div className="bar-container">
                      <div 
                        className="bar" 
                        style={{ height: `${height}%` }}
                        title={`${stat.count} checks`}
                      >
                        <span className="bar-value">{stat.count}</span>
                      </div>
                    </div>
                    <div className="bar-label">{dayName}</div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Breakdown Pie Charts */}
          <div className="pie-charts-container">
            <div className="pie-chart-card">
              <h3 className="chart-title">Text Predictions</h3>
              <div className="pie-chart-visual">
                {text_analysis.total > 0 ? (
                  <>
                    <div className="pie-legend">
                      <div className="legend-item fake">
                        <span className="legend-dot"></span>
                        <span>Fake: {text_analysis.fake}</span>
                      </div>
                      <div className="legend-item real">
                        <span className="legend-dot"></span>
                        <span>Real: {text_analysis.real}</span>
                      </div>
                    </div>
                    <div className="pie-percentage">
                      <div className="percentage-item">
                        <strong>{((text_analysis.fake / text_analysis.total) * 100).toFixed(0)}%</strong>
                        <span>Fake</span>
                      </div>
                      <div className="percentage-divider"></div>
                      <div className="percentage-item">
                        <strong>{((text_analysis.real / text_analysis.total) * 100).toFixed(0)}%</strong>
                        <span>Real</span>
                      </div>
                    </div>
                  </>
                ) : (
                  <p className="no-data">No text predictions yet</p>
                )}
              </div>
            </div>

            <div className="pie-chart-card">
              <h3 className="chart-title">Image Predictions</h3>
              <div className="pie-chart-visual">
                {image_analysis.total > 0 ? (
                  <>
                    <div className="pie-legend">
                      <div className="legend-item fake">
                        <span className="legend-dot"></span>
                        <span>AI: {image_analysis.ai_generated}</span>
                      </div>
                      <div className="legend-item real">
                        <span className="legend-dot"></span>
                        <span>Real: {image_analysis.real}</span>
                      </div>
                    </div>
                    <div className="pie-percentage">
                      <div className="percentage-item">
                        <strong>{((image_analysis.ai_generated / image_analysis.total) * 100).toFixed(0)}%</strong>
                        <span>AI</span>
                      </div>
                      <div className="percentage-divider"></div>
                      <div className="percentage-item">
                        <strong>{((image_analysis.real / image_analysis.total) * 100).toFixed(0)}%</strong>
                        <span>Real</span>
                      </div>
                    </div>
                  </>
                ) : (
                  <p className="no-data">No image predictions yet</p>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Recent Activity */}
        <div className="recent-activity-card">
          <h3 className="section-title">🕒 Recent Activity</h3>
          {recent_predictions && recent_predictions.length > 0 ? (
            <div className="activity-list">
              {recent_predictions.map((pred, index) => (
                <div key={index} className={`activity-item ${pred.prediction.toLowerCase()}`}>
                  <div className="activity-icon">
                    {pred.type === 'text' ? '📝' : '🖼️'}
                  </div>
                  <div className="activity-details">
                    <div className="activity-type">
                      {pred.type === 'text' ? 'Text Analysis' : 'Image Analysis'}
                    </div>
                    <div className="activity-result">
                      <span className={`result-badge ${pred.prediction.toLowerCase().replace(' ', '-')}`}>
                        {pred.prediction}
                      </span>
                      <span className="confidence-badge">
                        {(pred.confidence * 100).toFixed(1)}% confidence
                      </span>
                    </div>
                  </div>
                  <div className="activity-time">
                    {new Date(pred.timestamp).toLocaleString('en-US', {
                      month: 'short',
                      day: 'numeric',
                      hour: '2-digit',
                      minute: '2-digit'
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="no-data-message">No recent activity</p>
          )}
        </div>
      </div>
    </div>
  );
}

export default Analytics;
