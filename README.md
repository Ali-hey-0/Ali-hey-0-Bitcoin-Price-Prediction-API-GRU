## Bitcoin Price Prediction API (GRU)

A minimal FastAPI service that serves a PyTorch GRU model to predict the next Bitcoin price given a recent time series window. Includes a Jupyter notebook for data exploration/training and utilities to package trained artifacts.

### Features
- **GRU-based regressor** in PyTorch (`GRUModel`) for time series.
- **FastAPI** endpoint for predictions: `POST /predict`.
- **scikit-learn MinMaxScaler** for data scaling before/after inference.
- Interactive API docs via **Swagger UI** at `/docs`.

### Project structure
```
Bitcoin/
  ├─ main.py                # FastAPI app exposing /predict
  ├─ model.py               # GRUModel definition (shared)
  ├─ save_artifacts.py      # Helper to finalize model/scaler artifacts
  ├─ coin_Bitcoin.csv       # Sample dataset (historical OHLCV)
  ├─ Bitcoin.ipynb          # EDA/training notebook
  ├─ gru_model.pth          # Original trained model (from notebook)
  ├─ scaler.pkl             # Original fitted scaler (from notebook)
  ├─ gru_model_final.pth    # Finalized model for API (produced)
  ├─ scaler_final.pkl       # Finalized scaler for API (produced)
  └─ README.md
```

### Requirements
- Python 3.9–3.11
- pip

Install dependencies:
```bash
pip install fastapi uvicorn torch numpy scikit-learn pydantic pandas
```

### Prepare artifacts (one-time)
If you already have `gru_model.pth` and `scaler.pkl` from training, finalize them for the API:
```bash
python save_artifacts.py
```
This creates `gru_model_final.pth` and `scaler_final.pkl` expected by the API.

If you don’t have trained artifacts yet, open `Bitcoin.ipynb` to train a model and fit a scaler, save them as `gru_model.pth` and `scaler.pkl`, then run the command above.

### Run the API
Start the development server:
```bash
uvicorn main:app --reload
```
- API base URL: `http://127.0.0.1:8000`
- Interactive docs: `http://127.0.0.1:8000/docs`

### Usage
- Endpoint: `POST /predict`
- Body schema:
```json
{
  "series": [float, float, ...]
}
```
`series` should be a list of recent prices (same feature used during training, typically the closing price), ordered from oldest to most recent. Length should match what the model expects (the sequence length used in training).

Example (curl):
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"series\":[29000.0,29120.5,28950.0,29210.3,29300.2,29450.6,29510.9,29600.0]}"
```
Response:
```json
{ "predicted_price": 29642.13 }
```

Example (Python):
```python
import requests
payload = {"series": [29000.0, 29120.5, 28950.0, 29210.3, 29300.2, 29450.6, 29510.9, 29600.0]}
r = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
print(r.json())
```

### Notes and assumptions
- The API scales inputs using `scaler_final.pkl` and inverse-transforms the model output to return the prediction in price units.
- Ensure the inference sequence length matches what was used for training (e.g., 30, 60, etc.). If your sequence length changes, retrain or adjust the model accordingly.
- The current model consumes one univariate feature per timestep (default `input_size=1`). If you trained with multiple features, adapt `main.py` accordingly.

### Troubleshooting
- "No such file or directory": Ensure `gru_model_final.pth` and `scaler_final.pkl` exist in the project root (run `save_artifacts.py`).
- Shape/sequence errors: Verify `series` length matches the training window size.
- Different Python/torch versions can cause state dict load errors. Use a compatible environment.

### License
Add your preferred license (e.g., MIT) here.
