
import { useState } from 'react'
import './App.css'

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleImageChange = (event) => {
    const selectedFile = event.target.files[0]

    if (!selectedFile) return

    if (!selectedFile.type.startsWith('image/')) {
      setError('Please select a valid image.')
      return
    }

    setFile(selectedFile)
    setPreview(URL.createObjectURL(selectedFile))
    setResult(null)
    setError('')
  }

  const handleDetection = async () => {
    if (!file) {
      setError('Please upload a crop image first.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData
      })

      if (!response.ok) {
        throw new Error('Prediction request failed. Please try again.')
      }

      const data = await response.json()
      setResult(data)

    } catch (err) {
      setError(
        'Could not connect to CropCareAI server. Please check that the backend is running.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">

      {/* NAVBAR */}
      <nav className="navbar">
        <a href="#home" className="brand">
          <span className="brand-icon">🌱</span>
          <span>CropCare<span className="brand-ai">AI</span></span>
        </a>

        <div className="nav-links">
          <a href="#home">Home</a>
          <a href="#features">Features</a>
          <a href="#about">About</a>
          <a href="#how-it-works">How It Works</a>
        </div>

        <div className="nav-actions">
          <a href="#detection" className="login-btn">Log In</a>
          <a href="#detection" className="signup-btn">Get Started ↗</a>
        </div>
      </nav>

      <main>

        {/* HERO */}
        <section className="hero-section" id="home">

          <div className="hero-content">

            <div className="hero-badge">
              <span className="live-dot"></span>
              AI-POWERED CROP HEALTH INTELLIGENCE
            </div>

            <h1>
              Healthy Crops.
              <br />
              <span>Smarter Farming.</span>
              <br />
              Better Future.
            </h1>

            <p className="hero-description">
              Detect crop diseases early with the power of Artificial
              Intelligence. Simply upload a plant image and get
              intelligent disease predictions in seconds.
            </p>

            <div className="hero-buttons">
              <a href="#detection" className="primary-btn">
                Start Detection ↗
              </a>

              <a href="#how-it-works" className="secondary-btn">
                Explore How It Works →
              </a>
            </div>

            <div className="hero-stats">
              <div>
                <h3>53</h3>
                <p>Classes Supported</p>
              </div>

              <div>
                <h3>AI</h3>
                <p>Smart Detection</p>
              </div>

              <div>
                <h3>24/7</h3>
                <p>Always Available</p>
              </div>
            </div>

          </div>

          <div className="hero-visual">
            <div className="image-glow"></div>

            <div className="image-card">
              <img
                src="https://images.unsplash.com/photo-1500382017468-9049fed747ef?w=1000"
                alt="Green agricultural farm"
              />

              <div className="image-overlay">
                <span className="scan-label">✦ AI CROP INTELLIGENCE</span>
                <h3>Protect Every Leaf.</h3>
                <p>Technology for healthier harvests.</p>
              </div>
            </div>

            <div className="floating-card">
              <span className="floating-icon">🌿</span>
              <div>
                <strong>Smart Detection</strong>
                <p>AI-powered analysis</p>
              </div>
              <span className="status-dot"></span>
            </div>
          </div>

        </section>

        {/* DETECTION SECTION */}
        <section className="detection-section" id="detection">

          <div className="section-heading">
            <span>AI CROP SCANNER</span>
            <h2>Detect Crop Diseases with AI</h2>
            <p>
              Upload a clear image of a crop leaf and let CropCareAI
              analyze its health.
            </p>
          </div>

          <div className="upload-card">

            <div className="upload-area">

              <div className="upload-icon">🌿</div>

              <h3>Upload Your Crop Image</h3>

              <p>
                Select a leaf image from your device to begin analysis.
              </p>

              <label htmlFor="crop-image" className="upload-button">
                Choose Image
              </label>

              <input
                id="crop-image"
                type="file"
                accept="image/*"
                onChange={handleImageChange}
                hidden
              />

              <span className="upload-hint">
                Supported formats: JPG, JPEG, PNG
              </span>

            </div>

            {preview && (
              <div className="preview-area">
                <h3>Selected Image</h3>

                <img
                  src={preview}
                  alt="Selected crop leaf"
                  className="preview-image"
                />

                <p className="file-name">{file?.name}</p>

                <button
                  className="analyze-button"
                  onClick={handleDetection}
                  disabled={loading}
                >
                  {loading ? 'Analyzing Image...' : 'Analyze Crop Image →'}
                </button>
              </div>
            )}

            {error && (
              <div className="error-message">
                {error}
              </div>
            )}

            {result && (
              <div className="result-area">

                <div className="result-heading">
                  <span>✓</span>
                  <div>
                    <h3>Analysis Completed</h3>
                    <p>AI prediction results</p>
                  </div>
                </div>

                <div className="prediction-list">
                  {result.predictions?.map((prediction) => (
                    <div
                      className="prediction-item"
                      key={prediction.rank}
                    >
                      <div>
                        <span className="prediction-rank">
                          #{prediction.rank}
                        </span>
                        <strong>{prediction.disease}</strong>
                      </div>

                      <span className="confidence">
                        {Number(prediction.confidence).toFixed(2)}%
                      </span>
                    </div>
                  ))}
                </div>

                <p className="device-info">
                  Processed on: {result.device}
                </p>

                <button
                  className="upload-button"
                  onClick={() => {
                    setFile(null)
                    setPreview(null)
                    setResult(null)
                    setError('')
                    document.getElementById('crop-image').value = ''
                  }}
                >
                  Analyze Another Image
                </button>

              </div>
            )}

          </div>

        </section>

        {/* FEATURES */}
        <section className="features-section" id="features">

          <div className="section-heading">
            <span>WHY CROPCAREAI</span>
            <h2>Smarter decisions start with healthier crops.</h2>
            <p>
              Intelligent technology that helps make crop health
              analysis simpler and more accessible.
            </p>
          </div>

          <div className="features-grid">

            <div className="feature-card">
              <span className="feature-icon">🔬</span>
              <h3>AI Disease Detection</h3>
              <p>Analyze plant images using our trained deep learning model.</p>
            </div>

            <div className="feature-card">
              <span className="feature-icon">⚡</span>
              <h3>Fast Predictions</h3>
              <p>Get prediction results and confidence scores in seconds.</p>
            </div>

            <div className="feature-card">
              <span className="feature-icon">🌾</span>
              <h3>Multiple Crop Classes</h3>
              <p>Identify diseases across 53 supported crop classes.</p>
            </div>

          </div>
        </section>

        {/* HOW IT WORKS */}
        <section className="how-section" id="how-it-works">
          <span className="section-tag">SIMPLE PROCESS</span>
          <h2>Three steps to smarter crop care.</h2>

          <div className="steps-grid">

            <div className="step-card">
              <span>01</span>
              <h3>Upload Image</h3>
              <p>Choose a clear image of the plant leaf.</p>
            </div>

            <div className="step-card">
              <span>02</span>
              <h3>AI Analysis</h3>
              <p>Our trained AI model analyzes the uploaded image.</p>
            </div>

            <div className="step-card">
              <span>03</span>
              <h3>View Results</h3>
              <p>Get the top disease predictions and confidence scores.</p>
            </div>

          </div>
        </section>

      </main>

      {/* FOOTER */}
      <footer className="footer" id="about">
        <a href="#home" className="brand">
          🌱 CropCare<span className="brand-ai">AI</span>
        </a>

        <p>Growing a healthier future with Artificial Intelligence.</p>

        <span>© 2026 CropCareAI. All rights reserved.</span>
      </footer>

    </div>
  )
}

export default App
