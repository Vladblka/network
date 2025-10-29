import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import random
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch.nn as nn
import torch
import torch.utils.data as data
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
seed = random.randint(1, 1000)
random.seed(seed)

def process_data(data):
    data['last_watch_dt'] = pd.to_datetime(data['last_watch_dt'])
    data['watch_day'] = data['last_watch_dt'].dt.day
    data['watch_month'] = data['last_watch_dt'].dt.month
    data['watch_year'] = data['last_watch_dt'].dt.year
    return data

def fr(df, text):
    content_type_dummies = pd.get_dummies(df[text], dtype=int)
    df = pd.concat([df, content_type_dummies], axis=1)
    df = df.drop(columns=[text])
    return df
def encode_object_columns(df):
    label_encoders = {}

    for col in df.select_dtypes(include=['object']).columns:
        if col in ['genres', 'countries', 'directors', 'actors', 'keywords']:
            df[f'{col}_count'] = df[col].apply(lambda x: len(str(x).split(',')) if pd.notna(x) else 0)
            df[f'{col}_main_freq'] = df[col].apply(
                lambda x: str(x).split(',')[0] if pd.notna(x) and x != '' else 'unknown')
            freq_encoding = df[f'{col}_main_freq'].value_counts().to_dict()
            df[f'{col}_main_freq'] = df[f'{col}_main_freq'].map(freq_encoding)
            df = df.drop(columns=[col])
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    return df, label_encoders


def get_class_metrics(y_gt, y_pred, average='binary'):
    metrics = {
        'accuracy': accuracy_score(y_gt, y_pred),
        'precision': precision_score(y_gt, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_gt, y_pred, average=average, zero_division=0),
        'f1': f1_score(y_gt, y_pred, average='macro', zero_division=0)
    }
    metrics = {k: round(v, 4) for k, v in metrics.items()}
    return metrics

train = pd.read_csv('Project_MTS/content/interactions_train.csv')
items = pd.read_csv('Project_MTS/content/items.csv')
users = pd.read_csv('Project_MTS/content/users.csv')

data_cleaned = train.dropna()


data_test = pd.read_csv('Project_MTS/content/interactions_public_test.csv')
data_test_for_answer = pd.read_csv('Project_MTS/content/interactions_public_test.csv')

data_train = data_cleaned.merge(items, on='item_id')
data_train = data_train.merge(users, on='user_id')

data_train = data_train.drop(columns=['studios', 'for_kids'])
y_train = (data_train['watched_pct'] >= 50).astype(int)
data_train = process_data(data_train)
data_train = data_train.drop(columns=['user_id', 'item_id', 'watched_pct', 'last_watch_dt'])


data_train = fr(data_train, 'content_type')
data_train, label_encoders = encode_object_columns(data_train)

X_train = data_train.fillna(0)
X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.3,
    stratify=y_train,
    random_state=seed
)
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32)

train_dataset = data.TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = data.TensorDataset(X_val_tensor, y_val_tensor)

class LogisticRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(24, 32, bias=False)
        self.linear2 = nn.Linear(32, 16, bias=False)
        self.linear3 = nn.Linear(16, 8, bias=False)
        self.linear4 = nn.Linear(8, 1)

        self.dr = nn.Dropout(0.3)
        self.bn_1 = nn.BatchNorm1d(32)
        self.bn_2 = nn.BatchNorm1d(16)
        self.bn_3 = nn.BatchNorm1d(8)

    def forward(self, x):
        x = self.linear1(x)
        x = self.bn_1(x)
        x = F.relu(x)
        x = self.dr(x)
        
        x = self.linear2(x)
        x = self.bn_2(x)
        x = F.relu(x)
        x = self.dr(x)
        
        x = self.linear3(x)
        x = self.bn_3(x)
        x = F.relu(x)
        x = self.dr(x)
        
        x = self.linear4(x)
        return x


model = LogisticRegressionModel()



loss_func = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
batch_size = 32
train_loader = data.DataLoader(train_dataset, batch_size, shuffle=True)
val_loader = data.DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)



for epoch in range(5):
    model.train()
    train_tqdm = tqdm(train_loader, leave=True)
    total_loss = 0
    for x_train, y_train in train_tqdm:
        predict_train = model(x_train).squeeze()
        loss_train = loss_func(predict_train, y_train)

        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        total_loss += loss_train.item()
        train_tqdm.set_postfix(loss=loss_train.item())


    print(f"Epoch {epoch+1}: avg loss = {total_loss / len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    x_valid, y_valid = next(iter(val_loader))
    predict_val = model(x_valid).squeeze()
    probabilities = torch.sigmoid(predict_val)

    predictions = (probabilities > 0.5).float()

state_model = torch.save(model.state_dict(), 'mts_case_func_nn.tar')
print(get_class_metrics(y_valid, predictions))