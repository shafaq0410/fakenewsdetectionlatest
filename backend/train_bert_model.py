import os
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import joblib

# Parameters
MAX_LENGTH = 128  # BERT works well with 128 tokens for this task
MODEL_NAME = 'bert-base-uncased'
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

class NewsDataset(Dataset):
    """Custom Dataset for BERT"""
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_data():
    """Load fake and real news data"""
    print("Loading data from remote repository...")
    fake = pd.read_csv('https://raw.githubusercontent.com/laxmimerit/fake-real-news-dataset/main/data/Fake.csv')
    real = pd.read_csv('https://raw.githubusercontent.com/laxmimerit/fake-real-news-dataset/main/data/True.csv')
    
    fake['label'] = 1  # Fake = 1
    real['label'] = 0  # Real = 0
    
    df = pd.concat([fake, real], ignore_index=True)
    df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    df = df[['content', 'label']].dropna().reset_index(drop=True)
    
    # Sample 20% for faster training (remove this line for full training)
    df = df.sample(frac=0.2, random_state=42).reset_index(drop=True)
    print(f"Using {len(df)} samples for training")
    
    return df['content'].values, df['label'].values

def compute_metrics(eval_pred):
    """Compute accuracy for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    accuracy = (predictions == labels).mean()
    return {'accuracy': accuracy}

def main():
    print("="*60)
    print("BERT MODEL TRAINING FOR FAKE NEWS DETECTION")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    texts, labels = load_data()
    
    # Split data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    # Initialize tokenizer
    print(f"Loading BERT tokenizer: {MODEL_NAME}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = NewsDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    test_dataset = NewsDataset(X_test, y_test, tokenizer, MAX_LENGTH)
    
    # Initialize model
    print("Loading BERT model...")
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2  # Binary classification: Fake or Real
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir='./bert_checkpoints',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        save_total_limit=2
    )
    
    # Initialize Trainer
    print("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("\n" + "="*60)
    print("TRAINING STARTED - This will take 15-30 minutes...")
    print("="*60 + "\n")
    trainer.train()
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATING MODEL...")
    print("="*60)
    results = trainer.evaluate()
    print(f"\nTest Accuracy: {results['eval_accuracy']:.4f}")
    
    # Save model
    print("\nSaving model to ./model/")
    os.makedirs('model', exist_ok=True)
    model.save_pretrained('model/bert_fake_news')
    tokenizer.save_pretrained('model/bert_fake_news')
    
    # Save config
    config = {
        'max_length': MAX_LENGTH,
        'model_name': MODEL_NAME
    }
    joblib.dump(config, 'model/bert_config.joblib')
    
    print("\n" + "="*60)
    print("✓ BERT model training complete!")
    print("✓ Model saved to: ./model/bert_fake_news/")
    print("✓ Config saved to: ./model/bert_config.joblib")
    print("="*60)

if __name__ == '__main__':
    main()