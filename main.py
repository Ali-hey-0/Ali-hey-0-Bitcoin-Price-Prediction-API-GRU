# main.py

from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import pickle
import numpy as np

app = FastAPI()

# تعریف مدل
class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out

# بارگذاری مدل و اسکیلر
model = GRUModel()
model.load_state_dict(torch.load("gru_model_final.pth"))
model.eval()

with open("scaler_final.pkl", "rb") as f:
    scaler = pickle.load(f)

# مدل ورودی برای API
class SeriesInput(BaseModel):
    series: list[float]

@app.post("/predict")
def predict(data: SeriesInput):
    try:
        input_series = np.array(data.series).reshape(-1, 1)
        scaled = scaler.transform(input_series)
        tensor_input = torch.tensor(scaled.reshape(1, -1, 1), dtype=torch.float32)
        with torch.no_grad():
            pred = model(tensor_input).item()
        inv_scaled = scaler.inverse_transform([[pred]])[0][0]
        return {"predicted_price": round(inv_scaled, 2)}
    except Exception as e:
        return {"error": str(e)}
