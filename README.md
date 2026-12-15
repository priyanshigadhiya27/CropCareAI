# 🌱 CropCareAI – AI-Based Crop Disease Detection System

CropCareAI is an AI-powered crop health detection system designed to identify crop diseases and pests from leaf images using Deep Learning.

The project uses a trained EfficientNet-B0 model and provides predictions through a web application built with React and FastAPI.

## 🚀 Project Overview

CropCareAI allows users to upload a crop leaf image and receive AI-generated predictions with confidence scores.

The system currently supports classification across **53 trained classes**.

## ✨ Features

- Upload crop leaf images (JPG, JPEG, PNG).
- AI-based crop disease and pest classification.
- Top 3 prediction results.
- Confidence scores for each prediction.
- GPU acceleration using CUDA (when available).
- Responsive React-based user interface.
- FastAPI backend for model integration.

## 🧠 AI Model Details

| Component | Details |
|---|---|
| Model Architecture | EfficientNet-B0 |
| Learning Approach | Transfer Learning |
| Number of Classes | 53 |
| Input Image Size | 224 × 224 |
| Framework | PyTorch |
| Optimizer | AdamW |
| Loss Function | Class-weighted Cross Entropy |
| Hardware Acceleration | CUDA GPU |

## 🛠️ Technologies Used

**Frontend**
- React.js
- Vite
- HTML
- CSS
- JavaScript

**Backend**
- Python
- FastAPI
- Uvicorn

**Machine Learning**
- PyTorch
- Torchvision
- EfficientNet-B0
- Pillow

## 📁 Project Structure

```text
CropCareAI/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── main.jsx
│   │   └── index.css
│   └── package.json
│
├── training_results/
│   ├── best_cropcare_model.pth
│   ├── class_names.json
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   └── training_history.csv
│
├── reports/
│
├── train_cropcare_model.py
├── predict_crop.py
└── .gitignore
```

## ⚙️ How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/priyanshigadhiya27/CropCareAI.git
```

### 2. Open the Project Folder

```bash
cd CropCareAI
```

### 3. Start the Backend

Activate your Python virtual environment and install the required backend dependencies if they are not already installed.

Run:

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

http://127.0.0.1:8000

API Documentation:

http://127.0.0.1:8000/docs

### 4. Start the Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL:

http://localhost:5173

Keep both frontend and backend servers running while using the application.

**Note:** The trained model checkpoint and class names file must be available at the paths expected by the backend. The original training dataset is not required to run predictions if the trained model files are available.

## 🔗 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Checks backend and model status |
| POST | `/predict` | Predicts crop disease or pest from an uploaded image |

## 📊 Current Project Status

- [x] Dataset preparation and preprocessing
- [x] Model training
- [x] Model evaluation
- [x] FastAPI backend development
- [x] React frontend development
- [x] Image upload functionality
- [x] AI prediction integration
- [ ] Disease information and treatment recommendations
- [ ] Improved prediction validation
- [ ] Online deployment

## 🎯 Future Enhancements

- Detailed disease descriptions and symptoms.
- Disease prevention and treatment recommendations.
- Improved model validation and reliability.
- Support for additional crops and diseases.
- Online deployment for public access.

## 👩‍💻 Developer

**Priyanshi Gadhiya**

GitHub: https://github.com/priyanshigadhiya27

---

*CropCareAI – Smarter Farming, Healthier Crops, Better Future.*