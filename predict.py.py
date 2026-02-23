import joblib
from src.preprocess import TextPreprocessor

# Load model and vectorizer
try:
    model = joblib.load('models/bias_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
except FileNotFoundError:
    print("Error: Model not found. Please run train.py first.")
    exit()

def predict_bias(text):
    """
    Predicts if the given text is Biased or Non-Biased.
    Returns: Prediction (str), Confidence (float)
    """
    # 1. Preprocess
    preprocessor = TextPreprocessor()
    cleaned_text = preprocessor.full_preprocess(text)
    
    # 2. Vectorize
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # 3. Predict
    prediction = model.predict(vectorized_text)[0]
    
    # 4. Get Confidence (Probability)
    probabilities = model.predict_proba(vectorized_text)[0]
    confidence = max(probabilities) * 100
    
    return prediction, confidence

if __name__ == "__main__":
    # Example usage
    sample = "The new policy is a disaster for the country."
    pred, conf = predict_bias(sample)
    print(f"Text: {sample}")
    print(f"Prediction: {pred}")
    print(f"Confidence: {conf:.2f}%")