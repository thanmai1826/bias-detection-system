import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Import from src
from src.preprocess import TextPreprocessor

# --- 1. Data Generation (If CSV doesn't exist) ---
def create_dummy_data():
    data = {
        'text': [
            "The government is doing a terrible job handling the economy.", # Biased
            "The new policy is expected to impact several sectors positively.", # Non-Biased
            "This politician is a complete failure and ruin of the country.", # Biased
            "The meeting concluded at 5 PM without any decisions made.", # Non-Biased
            "The new law is a disaster for freedom and liberty.", # Biased
            "Researchers found a new cure for the disease.", # Non-Biased
            "This is the worst decision ever made by the administration.", # Biased
            "Sales increased by 5% this quarter compared to last year.", # Non-Biased
            "The opposition is lying to the public to gain power.", # Biased
            "The weather tomorrow will be sunny with a chance of rain.", # Non-Biased
            "The policy change is a direct result of lobbying from big corporations.", # Biased
            "The event took place at the city center.", # Non-Biased
            "It is absolutely shocking how incompetent the management is.", # Biased
            "The report shows a steady growth in the industry.", # Non-Biased
        ] * 10 # Replicating to get more data
    }
    df = pd.DataFrame(data)
    df['label'] = df['text'].apply(lambda x: 'Biased' if 'terrible' in x or 'failure' in x or 'disaster' in x or 'lying' in x or 'shocking' in x or 'lobbying' in x or 'worst' in x else 'Non-Biased')
    return df

# --- 2. Main Training Logic ---
def train_model():
    print("Loading data...")
    # Try to load data, if fails create dummy
    try:
        df = pd.read_csv('data/bias_dataset.csv')
    except FileNotFoundError:
        print("Dataset not found. Creating dummy data for demonstration...")
        df = create_dummy_data()
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/bias_dataset.csv', index=False)

    print(f"Dataset size: {len(df)}")

    # --- Visualization: Class Distribution ---
    print("Visualizing data...")
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df, palette='viridis')
    plt.title('Distribution of Biased vs Non-Biased Text')
    plt.xlabel('Label')
    plt.ylabel('Count')
    plt.savefig('visualization.png') # Saves plot to root
    plt.close()

    # --- Preprocessing ---
    print("Preprocessing text...")
    preprocessor = TextPreprocessor()
    df['cleaned_text'] = df['text'].apply(preprocessor.full_preprocess)

    # --- Feature Extraction ---
    print("Vectorizing text (TF-IDF)...")
    tfidf_vectorizer = TfidfVectorizer(max_features=5000)
    X = tfidf_vectorizer.fit_transform(df['cleaned_text'])
    y = df['label']

    # --- Splitting Data ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Model Training ---
    print("Training models...")

    # 1. Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)

    # 2. Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_pred = nb_model.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)

    # --- Comparison ---
    print("\n--- Model Comparison ---")
    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    print(f"Naive Bayes Accuracy: {nb_acc:.4f}")

    # Select Best Model
    if lr_acc >= nb_acc:
        best_model = lr_model
        model_name = "Logistic Regression"
    else:
        best_model = nb_model
        model_name = "Naive Bayes"

    # --- Evaluation ---
    print(f"\n--- Classification Report for {model_name} ---")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Biased', 'Non-Biased'], yticklabels=['Biased', 'Non-Biased'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('confusion_matrix.png')
    plt.close()

    # --- Save Model & Vectorizer ---
    print("\nSaving model...")
    os.makedirs('models', exist_ok=True)
    
    # We save the best model and the vectorizer together in a dictionary or Pipeline
    # For this simple project, we'll save them separately or use a Pipeline object
    # Let's use joblib to save the vectorizer and model
    joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.pkl')
    joblib.dump(best_model, 'models/bias_model.pkl')
    
    print("Training complete! Model saved in 'models/' folder.")

if __name__ == "__main__":
    train_model()