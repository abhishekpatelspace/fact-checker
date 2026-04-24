# FactChecker Platform - Adaptive Fact-Checking with Explainable AI

🔍 **An advanced ML-powered fact-checking platform with SHAP explainability and premium UI**

FactChecker is a Streamlit-based application that combines natural language processing, machine learning, and explainable AI to detect misinformation and validate claims against fact-check databases.

## 🌟 Features

### Core Capabilities
- **5 NLP Feature Extraction Phases**: Lexical, Syntactic, Semantic, Discourse, Pragmatic
- **4 ML Models**: Naive Bayes, Decision Tree, Logistic Regression, SVM
- **Cross-Validated Training**: 5-Fold CV with SMOTE for balanced learning
- **Live Benchmarking**: Real-time validation against Google Fact Check API or demo data
- **SHAP Explainability**: Understand which words drive predictions (Linear SHAP explainer)

### Data Sources
- **Politifact Scraping**: Date-scoped extraction of political fact-checks
- **Google Fact Check API**: Real-world validation claims with automatic rating mapping
- **Demo Data**: 60+ built-in offline test claims

### User Experience
- **Premium UI**: Gradient backgrounds, smooth animations, advanced styling
- **Interactive Dashboard**: KPI metrics, system status, workflow guidance
- **Real-Time Feedback**: Progress tracking, detailed error messages, performance insights
- **Export Capabilities**: CSV export of results and benchmark data

## 📁 Project Structure

```
FactChecker/
├── app.py                  # Streamlit UI (5 pages + SHAP explainability)
├── factchecker_core.py     # ML backend (764 lines)
├── styles.css              # Premium styling with animations
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/abhishekpatelspace/fact-checker.git
cd fact-checker

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📖 How to Use

### 1. **Dashboard**
   - Overview of platform status
   - Quick access to all features
   - System health indicators

### 2. **Data Collection**
   - Scrape Politifact data by date range
   - Preview claim distribution
   - View label statistics

### 3. **Model Training**
   - Select NLP feature extraction phase
   - Train 4 ML models simultaneously
   - View cross-validated performance metrics

### 4. **Benchmark Testing**
   - Use Google Fact Check API or demo data
   - Test trained models on external claims
   - Compare training vs benchmark performance

### 5. **Results & Analysis**
   - Visualize model performance (accuracy, F1, precision, recall)
   - Speed vs accuracy trade-offs
   - **Explain Individual Predictions** using SHAP
   - See which words support True/False predictions

## 🤖 SHAP Explainability

The platform includes **SHAP (SHapley Additive exPlanations)** for interpreting model predictions:

- **How it works**: Uses Linear SHAP explainer with TF-IDF features
- **Compatible phases**: Lexical & Morphological, Syntactic, Discourse
- **Output**: Top contributing words with their impact on predictions
- **Visualization**: Horizontal bar chart showing word contributions

### Usage
1. Train models using a **TF-IDF phase** (Lexical, Syntactic, or Discourse)
2. Go to Results & Analysis → Explain Individual Prediction
3. Enter a claim
4. Click "Explain Prediction" to see contributing words

## 🎨 UI/UX Highlights

- **Modern gradient design** with premium color scheme
- **Smooth animations** on interactions (fade, lift, shimmer)
- **Responsive layout** for desktop and tablet
- **Glowing buttons** with smooth hover effects
- **Status indicators** with real-time system health
- **KPI strips** showing platform metrics
- **Dark mode support** with CSS variables

## 📊 ML Pipeline

### Feature Extraction
1. **Lexical & Morphological**: Lemmatization + n-grams (CountVectorizer)
2. **Syntactic**: POS tags (TfidfVectorizer)
3. **Semantic**: Sentiment polarity + subjectivity (Dense array)
4. **Discourse**: Sentence count + discourse markers (CountVectorizer)
5. **Pragmatic**: Modal verbs, emphasis markers (Dense array)

### Training
- **Stratified K-Fold**: 5-fold cross-validation
- **SMOTE**: Handles class imbalance
- **Models**: NB, DT, LR, SVM
- **Metrics**: Accuracy, F1, Precision, Recall, Training Time, Inference Latency

## 🔐 API Configuration

To use the Google Fact Check API:

1. Get API key from [Google Cloud Console](https://console.cloud.google.com)
2. Create `.streamlit/secrets.toml`:
   ```toml
   GOOGLE_API_KEY = "your_api_key_here"
   ```
3. Or set environment variable: `export GOOGLE_API_KEY="your_api_key"`

## 🛠️ Technology Stack

- **Frontend**: Streamlit, HTML/CSS
- **Backend**: Python 3.13+
- **ML**: scikit-learn, imbalanced-learn, SHAP
- **NLP**: spaCy, TextBlob
- **Data**: pandas, numpy
- **Web Scraping**: BeautifulSoup4, requests
- **Visualization**: Matplotlib, Altair

## 📝 License

MIT License - feel free to use and modify

## 👤 Author

**Made with ❤️ by Abhishek Patel**

- GitHub: [@abhishekpatelspace](https://github.com/abhishekpatelspace)
- Repository: [fact-checker](https://github.com/abhishekpatelspace/fact-checker)

## 🙏 Acknowledgments

- Politifact for data
- Google Fact Check API
- SHAP for explainability
- Streamlit for UI framework

## 📧 Feedback & Contributing

Have suggestions or found a bug? Open an issue or submit a pull request!

---

**FactChecker** - Detecting misinformation, one prediction at a time. 🚀
