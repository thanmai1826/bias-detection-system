import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download necessary NLTK data (run once)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """
        Converts text to lowercase, removes punctuation and extra spaces.
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        return text

    def tokenize_and_lemmatize(self, text):
        """
        Tokenizes and removes stopwords, then performs lemmatization.
        """
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        filtered_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and token.isalpha()
        ]
        
        return " ".join(filtered_tokens)

    def full_preprocess(self, text):
        """
        Main pipeline: Clean -> Tokenize/Lemmatize
        """
        text = self.clean_text(text)
        text = self.tokenize_and_lemmatize(text)
        return text