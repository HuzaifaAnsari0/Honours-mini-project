# ML Models - Twitter Sentiment Analysis

This folder contains all the ML models trained and tested in the project.

## Quick Start - Running the Models

### Step 1: Install Dependencies

```bash
# Required for all models
pip install pandas scikit-learn matplotlib seaborn nltk

# Optional: For deep learning models (CNN, LSTM)
pip install torch gensim
```

### Step 2: Run Each Model

Navigate to the ML models directory and run:

```bash
# Traditional ML Models
python logistic_regression.py
python naive_bayes.py
python random_forest.py
python svm.py

# Deep Learning Models (requires torch & gensim)
python cnn.py
python lstm.py
```

---

## Model Performance Summary

| Model | Test Accuracy | Training Method | Notes |
|-------|---------------|-----------------|-------|
| **Logistic Regression** | 91.78% | TF-IDF Vectorizer | Fast, good baseline |
| **Naive Bayes** | 83.56% | TF-IDF Vectorizer | Simple, interpretable |
| **Random Forest** | **97.81%** | TF-IDF Vectorizer | **Best performing** |
| **SVM** | 91.51% | TF-IDF Vectorizer | Good generalization |
| CNN | Training | Word2Vec embedding | Deep learning approach |
| LSTM | Training | Word2Vec embedding | RNN-based, sequence aware |

---

## Model Details

### 1. **Random Forest** ⭐ (Recommended - Best Performance)
- **Accuracy:** 97.81%
- **Command:** `python random_forest.py`
- **Features:** 500 TF-IDF features, 200 estimators, balanced class weights
- **Output:** 
  - Test accuracy score
  - Confusion matrix visualization
  - ROC-AUC curves (per class)
  - Sentiment prediction for user input
- **Pros:** Highest accuracy, handles imbalanced data, no deep learning deps needed

### 2. **Logistic Regression**
- **Accuracy:** 91.78%
- **Command:** `python logistic_regression.py`
- **Features:** 500 TF-IDF features, max_iter=200
- **Output:** 
  - Test accuracy score
  - Confusion matrix visualization
  - ROC-AUC curves (per class)
  - Sentiment prediction for user input
- **Pros:** Fast training, interpretable coefficients

### 3. **SVM (Support Vector Machine)**
- **Accuracy:** 91.51%
- **Command:** `python svm.py`
- **Kernel:** Linear with balanced class weights
- **Features:** 500 TF-IDF features
- **Output:** Test accuracy and sentiment prediction
- **Pros:** Good generalization to new data

### 4. **Naive Bayes**
- **Accuracy:** 83.56%
- **Command:** `python naive_bayes.py`
- **Method:** Multinomial Naive Bayes
- **Features:** 500 TF-IDF features
- **Output:** Test accuracy, confusion matrix, ROC-AUC curves
- **Pros:** Very fast, good baseline model

### 5. **CNN (Convolutional Neural Network)**
- **Command:** `python cnn.py`
- **Requirements:** PyTorch, Gensim
- **Architecture:** 
  - Word2Vec embeddings (100-dim)
  - 1D Convolution layers (128 filters, kernel size 5)
  - Max pooling + fully connected layer
- **Output:** Loss plots, confusion matrix, ROC-AUC curves, sentiment prediction
- **Install Dependencies:** `pip install torch gensim`

### 6. **LSTM (Long Short-Term Memory)**
- **Command:** `python lstm.py`
- **Requirements:** PyTorch, Gensim
- **Architecture:**
  - Word2Vec embeddings (100-dim)
  - Bidirectional LSTM (128 hidden units, 2 layers)
  - Fully connected output layer
- **Output:** Loss plots, confusion matrix, ROC-AUC curves, sentiment prediction
- **Install Dependencies:** `pip install torch gensim`
- **Advantage:** Captures sequential patterns in text

---

## Data Files Used

The models automatically load data from the `../dataset/` folder:
- `train_data.csv` - Training data (Text, Tokenized text, label)
- `val_data.csv` - Validation data
- `test_data.csv` - Test data for evaluation

**Expected columns:**
- `Text` - Raw text (for TF-IDF models)
- `Tokenized text` - Pre-tokenized text (for deep learning models)
- `label` - Sentiment label (negative, neutral, positive)

---

## Running a Single Model Example

```bash
cd "C:\Users\huzai\Desktop\LY Honours\Honors-LY-Project-Twitter-Sentiment-Analysis\ML models"
python random_forest.py
```

**Output:**
```
Random Forest Model Test Accuracy: 97.81%
[Confusion Matrix visualization displayed]
[ROC-AUC curve visualization displayed]
Enter a sentence for sentiment analysis: I love this!
The sentiment of the given text is: positive
```

---

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'matplotlib'`
**Solution:**
```bash
pip install matplotlib seaborn
```

### Issue: `ModuleNotFoundError: No module named 'nltk'`
**Solution:**
```bash
pip install nltk
```

### Issue: `ModuleNotFoundError: No module named 'torch'` (for CNN/LSTM)
**Solution:**
```bash
pip install torch gensim
```
⚠️ Note: gensim installation on Windows may require Visual C++ build tools.

### Issue: Plots/visualizations not displaying
**Explanation:** Scripts use `Agg` backend for headless operation (non-interactive). Charts are processed but not shown in GUI. This is normal.

### Issue: File path errors
**Solution:** Make sure you're running from the ML models directory:
```bash
cd "C:\Users\huzai\Desktop\LY Honours\Honors-LY-Project-Twitter-Sentiment-Analysis\ML models"
python model_name.py
```

---

## Recommendations for Deployment

### For Best Performance Use: **Random Forest**
- ✅ Highest accuracy (97.81%)
- ✅ Fast inference time
- ✅ No GPU/CUDA required
- ✅ Easy to deploy
- ✅ Handles imbalanced data well

### For Interpretability Use: **Logistic Regression**
- ✅ High accuracy (91.78%)
- ✅ Easy to understand which features matter
- ✅ Fast training and inference

### For Accuracy Research Use: **Deep Learning (LSTM)**
- ✅ Captures sequential patterns
- ✅ Good for production with GPU support
- ⚠️ Requires PyTorch/Gensim dependencies

---

## Model Comparison Chart

```
Accuracy Ranking:
1. Random Forest ........... 97.81% ⭐⭐⭐⭐⭐
2. Logistic Regression ..... 91.78% ⭐⭐⭐⭐
3. SVM ..................... 91.51% ⭐⭐⭐⭐
4. Naive Bayes ............ 83.56% ⭐⭐⭐

Speed Ranking (Inference):
1. Naive Bayes ............ Very Fast ⚡⚡⚡⚡⚡
2. Logistic Regression .... Fast ⚡⚡⚡⚡
3. SVM .................... Medium ⚡⚡⚡
4. Random Forest .......... Medium ⚡⚡⚡
5. CNN/LSTM ............... Slow ⚡⚡ (requires GPU)
```

---

## For Questions or Issues
Check the specific model's Python file for detailed comments and parameter configurations.
