import nltk
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Download required NLTK data
nltk.download('punkt')

def analyze_sentiment(text):
    """Analyze text sentiment using multiple methods"""
    
    # Method 1: TextBlob (rule-based)
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity  # -1 to 1
    
    # Method 2: VADER (specifically for social media)
    analyzer = SentimentIntensityAnalyzer()
    vader_scores = analyzer.polarity_scores(text)
    
    # Determine overall sentiment
    if polarity > 0.1:
        sentiment = "POSITIVE 😊"
    elif polarity < -0.1:
        sentiment = "NEGATIVE 😠"
    else:
        sentiment = "NEUTRAL 😐"
    
    return {
        'text': text,
        'sentiment': sentiment,
        'polarity': round(polarity, 2),
        'vader_compound': round(vader_scores['compound'], 2),
        'vader_scores': vader_scores
    }

def main():
    print("🤖 Simple Sentiment Analysis AI")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye! 👋")
            break
            
        if user_input.strip() == "":
            continue
            
        result = analyze_sentiment(user_input)
        
        print(f"\n📊 Analysis Results:")
        print(f"Text: {result['text']}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Polarity Score: {result['polarity']}")
        print(f"VADER Score: {result['vader_compound']}")
        print("-" * 50)

if __name__ == "__main__":
    main()