import torch
import pickle
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import numpy as np

# تعریف مجدد مدل GRU
class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out

# مرحله 1: بارگذاری مدل آموزش‌دیده‌ات
model = GRUModel()
model.load_state_dict(torch.load("gru_model.pth"))  # ← اگر فایل اولیه اسمش اینه
torch.save(model.state_dict(), "gru_model_final.pth")  # ذخیره با نام جدید برای API

# مرحله 2: ذخیره Scaler (فرض بر اینکه Scaler از آموزش قبلی موجوده)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("scaler_final.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ فایل‌های مدل و اسکیلر برای API با موفقیت ذخیره شدند.")
