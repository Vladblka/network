import pandas as pd
import random
from sklearn.preprocessing import LabelEncoder
import torch
import torch.utils.data as data
from torch.utils.data import TensorDataset
import torch.nn.functional as F
import torch.nn as nn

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

train = pd.read_csv('Project_MTS/content/interactions_public_test.csv')
items = pd.read_csv('Project_MTS/content/items.csv')
users = pd.read_csv('Project_MTS/content/users.csv')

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


data_cleaned = train.dropna()
print(len(data_cleaned))

data_test_for_answer = pd.read_csv('Project_MTS/content/interactions_public_test.csv')

data_test = data_cleaned.merge(items, on='item_id')
data_test = data_test.merge(users, on='user_id', how='left')


data_test = data_test.drop(columns=['studios', 'for_kids'])
data_test = process_data(data_test)
data_test = data_test.drop(columns=['user_id', 'item_id', 'last_watch_dt'])


data_test = fr(data_test, 'content_type')
data_test, label_encoders = encode_object_columns(data_test)

X_test = data_test.fillna(0)

def model_test(model_path):
    
    model = LogisticRegressionModel()
    state_dict = torch.load(model_path, weights_only=True)
    model.load_state_dict(state_dict)
    return model

def test_model():
    model = model_test('mts_case_func_nn.tar')
    model.eval()
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    test_dataset = TensorDataset(X_test_tensor)
    test_datalodaer = data.DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)


    list_preds = []
    iter_test = next(iter(test_datalodaer))
    predict = model(iter_test[0])
    probs = torch.sigmoid(predict)
    preds = (probs > 0.5).int()
    list_preds.extend(preds.numpy().flatten().astype(int))
    return list_preds

predictions_test = test_model()


submission = data_test_for_answer
submission.insert(4, "watched_pct", predictions_test)
path_to_save = f"./public_sample_submission_seed_{seed}.csv"
submission.to_csv(path_to_save, index=False)

# colorama          0.4.6
# contourpy         1.3.3
# cycler            0.12.1
# filelock          3.13.1
# fonttools         4.59.2
# fsspec            2024.6.1
# Jinja2            3.1.4
# joblib            1.5.1
# kiwisolver        1.4.9
# MarkupSafe        2.1.5
# matplotlib        3.10.5
# mpmath            1.3.0
# networkx          3.3
# numpy             2.1.2
# packaging         25.0
# pandas            2.3.2
# pillow            11.0.0
# pip               24.0
# pyparsing         3.2.3
# python-dateutil   2.9.0.post0
# pytz              2025.2
# scikit-learn      1.7.1
# scipy             1.16.1
# setuptools        70.2.0
# six               1.17.0
# sympy             1.13.3
# threadpoolctl     3.6.0
# torch             2.8.0+cu129
# torchvision       0.23.0+cu129
# tqdm              4.67.1
# typing_extensions 4.12.2
# tzdata            2025.2