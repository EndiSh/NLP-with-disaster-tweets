import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch
from transformers import pipeline
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay




# 1. Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)           # Remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)       # Remove special characters
    text = re.sub(r"\s+", " ", text).strip()      # Remove extra spaces
    return text


# 2. Load and Preprocess the Dataset
print("Loading dataset...")
df = pd.read_csv("train.csv")

# Keep only the columns we need
df = df[['text', 'target']]

# Rename columns for clarity
df = df.rename(columns={'text': 'tweet_text', 'target': 'label'})

# Apply cleaning
print("Cleaning tweets...")
df['clean_tweet'] = df['tweet_text'].apply(clean_text)

# Optional: save cleaned version
df.to_csv("processed_tweets.csv", index=False)
print("Cleaned dataset saved as processed_tweets.csv")
print(df.head())


# 3. Baseline Model: TF-IDF + LinearSVC
print("\nTraining baseline model (TF-IDF + SVM)...")

X = df['clean_tweet']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create TF-IDF vectors
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train SVM
svm_model = LinearSVC()
svm_model.fit(X_train_vec, y_train)

# Predict and evaluate
y_pred = svm_model.predict(X_test_vec)
print("\nBaseline Model (TF-IDF + SVM) Results:")
print(classification_report(y_test, y_pred))




# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Visualise it
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Disaster (0)', 'Disaster (1)'])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix - SVM (TF-IDF)')
plt.show()

# Save it as a fig
plt.savefig('confusion_matrix_svm.png', dpi=300, bbox_inches='tight')
print("Confusion matrix for SVM saved as 'confusion_matrix_svm.png'")

# 4. Advanced Model: Fine-tuned BERT
print("\nPreparing data for BERT...")

# Split data again (lists for tokenizer)
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['clean_tweet'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42
)

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize_texts(texts):
    """Tokenize a list of texts for BERT"""
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

# Tokenize train and test sets
print("Tokenizing texts...")
train_encodings = tokenize_texts(train_texts)
test_encodings = tokenize_texts(test_texts)


# Custom Dataset class
class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# Create datasets
train_dataset = TweetDataset(train_encodings, train_labels)
test_dataset = TweetDataset(test_encodings, test_labels)


# Load BERT model for binary classification
print("Loading BERT model...")
bert_model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)


# Training settings
training_args = TrainingArguments(
    output_dir="./bert_results",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir='./logs',
    logging_steps=100,
    load_best_model_at_end=True,
# These two make training much more stable and informative
    #metric_for_best_model="f1",           # track F1 instead of loss
    #greater_is_better=True,               # higher F1 is better
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    acc = accuracy_score(labels, predictions)

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


# Initialize Trainer
trainer = Trainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)


# Start training
print("Starting BERT training...")
trainer.train()


# Evaluate final model
print("\nBERT Final Evaluation:")
eval_results = trainer.evaluate()
print(eval_results)


# Optional: save the best model
trainer.save_model("saved_bert_disaster_model")
print("Model saved to: saved_bert_disaster_model")



print("Generating predictions for confusion matrix...")

# Get predictions from the BERT model on the test set
predictions = trainer.predict(test_dataset)

# predictions.predictions contains raw logits
# Get the predicted class (0 or 1) by taking argmax
pred_labels = np.argmax(predictions.predictions, axis=1)

# True labels from the dataset
true_labels = predictions.label_ids

# Create the confusion matrix
cm_bert = confusion_matrix(true_labels, pred_labels)

# Visualize the confusion matrix
disp_bert = ConfusionMatrixDisplay(
    confusion_matrix=cm_bert,
    display_labels=['Not Disaster (0)', 'Disaster (1)']
)
disp_bert.plot(cmap=plt.cm.Greens)
plt.title('Confusion Matrix - BERT (3 epochs)')
plt.show()

# Save the figure for the thesis/report
plt.savefig('confusion_matrix_bert.png', dpi=300, bbox_inches='tight')
print("Confusion matrix for BERT saved as 'confusion_matrix_bert.png'")

# Load the saved model
classifier = pipeline("text-classification", model="saved_bert_disaster_model")

# Test examples
test_tweets = [
    "Massive earthquake in the city center! Buildings collapsing!",
    "My life is a total disaster right now ",
    "Wildfire approaching my neighborhood, evacuating now!"
]

for tweet in test_tweets:
    result = classifier(tweet)
    label = "REAL DISASTER" if result[0]['label'] == 'LABEL_1' else "NOT DISASTER"
    score = result[0]['score']
    print(f"Tweet: {tweet}")
    print(f"Prediction: {label} (confidence: {score:.2f})\n")