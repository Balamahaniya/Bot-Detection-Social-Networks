"""
Stance Detection Module.

For users predicted as bots, analyzes their tweet stance using a
fine-tuned RoBERTa model (cardiffnlp/twitter-roberta-base-sentiment-latest).

Aggregates per-user stance via majority vote and produces a summary
DataFrame with stance distributions.
"""

import os
os.environ.setdefault('USE_TF', '0')  # Force transformers to skip TF
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax


# Sentiment label mapping for the cardiffnlp model
LABEL_MAP = {
    0: 'Negative',
    1: 'Neutral',
    2: 'Positive',
}


def load_stance_model(model_name: str = 'cardiffnlp/twitter-roberta-base-sentiment-latest',
                       device: str = 'cpu'):
    """
    Load the pre-trained RoBERTa sentiment model and tokenizer.
    
    Args:
        model_name: HuggingFace model identifier
        device: Torch device
    
    Returns:
        (tokenizer, model)
    """
    print(f"  Loading stance model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def predict_stance_batch(tweets: list, tokenizer, model,
                         device: str = 'cpu', batch_size: int = 32) -> list:
    """
    Predict stance (Positive/Negative/Neutral) for a batch of tweets.
    
    Args:
        tweets: List of tweet text strings
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        device: Torch device
        batch_size: Inference batch size
    
    Returns:
        List of predicted stance labels
    """
    all_preds = []
    
    for i in range(0, len(tweets), batch_size):
        batch = tweets[i:i + batch_size]
        
        # Tokenize with truncation
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = softmax(outputs.logits, dim=1)
            preds = probs.argmax(dim=1).cpu().numpy()
        
        for pred in preds:
            all_preds.append(LABEL_MAP[int(pred)])
    
    return all_preds


def analyze_bot_stances(all_users: list, predictions: np.ndarray,
                         device: str = 'cpu',
                         model_name: str = 'cardiffnlp/twitter-roberta-base-sentiment-latest',
                         max_tweets: int = 50) -> pd.DataFrame:
    """
    Run stance detection on tweets from predicted bot users.
    
    Args:
        all_users: List of all user dictionaries (train + val + test)
        predictions: Array of predictions (0=human, 1=bot) for all users
        device: Torch device
        model_name: HuggingFace model name
        max_tweets: Max tweets per user to analyze
    
    Returns:
        DataFrame with columns:
            user_id, tweet_count, positive_ratio, negative_ratio,
            neutral_ratio, dominant_stance
    """
    print("\n" + "="*70)
    print("STAGE 3: STANCE DETECTION")
    print("="*70)
    
    # Identify bot users
    bot_indices = np.where(predictions == 1)[0]
    print(f"\n  Detected {len(bot_indices)} bot users for stance analysis")
    
    if len(bot_indices) == 0:
        print("  No bots detected. Skipping stance analysis.")
        return pd.DataFrame()
    
    # Load model
    tokenizer, model = load_stance_model(model_name, device)
    
    results = []
    
    print(f"  Analyzing stances for {len(bot_indices)} bot users...")
    
    for count, bot_idx in enumerate(bot_indices):
        if bot_idx >= len(all_users):
            continue
        
        user = all_users[bot_idx]
        user_id = str(user['ID']).strip()
        
        # Get tweets
        tweets = user.get('tweet', []) or []
        valid_tweets = [str(t).strip() for t in tweets if t][:max_tweets]
        
        if not valid_tweets:
            results.append({
                'user_id': user_id,
                'tweet_count': 0,
                'positive_ratio': 0.0,
                'negative_ratio': 0.0,
                'neutral_ratio': 0.0,
                'dominant_stance': 'Unknown',
            })
            continue
        
        # Predict stance for each tweet
        stances = predict_stance_batch(valid_tweets, tokenizer, model,
                                        device=device)
        
        # Calculate ratios
        n = len(stances)
        pos_count = stances.count('Positive')
        neg_count = stances.count('Negative')
        neu_count = stances.count('Neutral')
        
        pos_ratio = pos_count / n
        neg_ratio = neg_count / n
        neu_ratio = neu_count / n
        
        # Majority vote for dominant stance
        counts = {'Positive': pos_count, 'Negative': neg_count, 'Neutral': neu_count}
        dominant = max(counts, key=counts.get)
        
        results.append({
            'user_id': user_id,
            'tweet_count': n,
            'positive_ratio': round(pos_ratio, 4),
            'negative_ratio': round(neg_ratio, 4),
            'neutral_ratio': round(neu_ratio, 4),
            'dominant_stance': dominant,
        })
        
        # Progress update
        if (count + 1) % 100 == 0:
            print(f"    Processed {count + 1}/{len(bot_indices)} bot users...")
    
    stance_df = pd.DataFrame(results)
    
    # Summary statistics
    if not stance_df.empty:
        print(f"\n  ✓ Stance Analysis Complete!")
        print(f"    Total bot users analyzed: {len(stance_df)}")
        stance_counts = stance_df['dominant_stance'].value_counts()
        for stance, count in stance_counts.items():
            print(f"    {stance}: {count} users ({count/len(stance_df)*100:.1f}%)")
    
    return stance_df


def save_stance_results(stance_df: pd.DataFrame, output_dir: str = 'outputs'):
    """Save stance analysis results to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'bot_stance_analysis.csv')
    stance_df.to_csv(filepath, index=False)
    print(f"  Saved stance results to {filepath}")
