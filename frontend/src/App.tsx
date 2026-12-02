import React, { useState, useEffect } from 'react';
import './App.css';

function App() {
  const [health, setHealth] = useState<string>('Checking...');
  const [glucose, setGlucose] = useState<number>(110);
  const [prediction, setPrediction] = useState<number | null>(null);

  useEffect(() => {
    // Mock health check
    setTimeout(() => setHealth('API Online'), 1000);
  }, []);

  const handlePredict = () => {
    // Mock prediction flow
    setPrediction(null);
    setTimeout(() => {
      setPrediction(glucose + Math.floor(Math.random() * 20 - 10));
    }, 800);
  };

  return (
    <div className="dashboard">
      <header className="header glass">
        <h1>GlucoPredict AI</h1>
        <div className={`status ${health === 'API Online' ? 'online' : 'offline'}`}>
          {health}
        </div>
      </header>

      <main className="content">
        <div className="card glass">
          <h2>Current Glucose Level</h2>
          <div className="value-display">{glucose} <span className="unit">mg/dL</span></div>
        </div>

        <div className="card glass">
          <h2>30-Min Forecast (TFT Model)</h2>
          {prediction ? (
            <div className="value-display highlight">{prediction} <span className="unit">mg/dL</span></div>
          ) : (
            <div className="loading">Awaiting data...</div>
          )}
          <button className="predict-btn" onClick={handlePredict}>Run Forecast</button>
        </div>

        <div className="card glass col-span-2 chart-container">
          <h2>Prediction Trends</h2>
          <div className="mock-chart">
             {/* Placeholder for actual Recharts or Chart.js */}
             <div className="chart-line"></div>
             <p className="chart-placeholder">Chart Visualization Area</p>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
