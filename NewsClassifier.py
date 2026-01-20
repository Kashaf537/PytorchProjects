import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments, IntervalStrategy
from datasets import load_dataset
import matplotlib.pyplot as plt

dataset = load_dataset("ag_news")
print("Columns:", dataset["train"].column_names)

dataset["train"] = dataset["train"].shuffle(seed=42).select(range(1500))
dataset["test"]  = dataset["test"].shuffle(seed=42).select(range(200))

label_names = dataset["train"].features["label"].names
print("Labels:", label_names)

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4,
    output_attentions=True
)

train_texts = list(dataset["train"]["text"])
train_labels = list(dataset["train"]["label"])
test_texts  = list(dataset["test"]["text"])
test_labels = list(dataset["test"]["label"])

train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=64
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=64
)

class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]),
            "labels": torch.tensor(self.labels[idx])
        }

train_dataset = NewsDataset(train_encodings, train_labels)
test_dataset  = NewsDataset(test_encodings, test_labels)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    logging_steps=50
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()

while True:
    text = input("\nEnter a news sentence (or type 'exit'): ")
    if text.lower() == "exit":
        break

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    prediction = torch.argmax(outputs.logits, dim=1).item()
    print("Predicted Category:", label_names[prediction])


import seaborn as sns
import numpy as np

attentions = outputs.attentions  
last_layer_attention = attentions[-1]  

attention_scores = last_layer_attention.mean(dim=1)[0]  


input_ids = inputs["input_ids"][0]
attention_mask = inputs["attention_mask"][0]
tokens = tokenizer.convert_ids_to_tokens(input_ids[attention_mask == 1])
seq_len = len(tokens)

attention_matrix = attention_scores[:seq_len, :seq_len].cpu().numpy()

plt.figure(figsize=(12, 10))
sns.heatmap(
    attention_matrix,
    xticklabels=tokens,
    yticklabels=tokens,
    cmap="viridis",
    cbar=True,
    linewidths=0.5,
    linecolor='gray'
)
plt.title("Attention Heatmap (Last Layer)")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.show()

token_attention = attention_matrix.mean(axis=0)

plt.figure(figsize=(12, 4))
colors = plt.cm.viridis(token_attention / token_attention.max())  
plt.bar(tokens, token_attention, color=colors)
plt.xticks(rotation=90)
plt.title("Token Importance (Average Attention)")
plt.tight_layout()
plt.show()
