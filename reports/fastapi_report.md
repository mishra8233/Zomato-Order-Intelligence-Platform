# FastAPI Serving & Endpoint Verification Report

## Loaded Models & Artefacts (No Retraining)

- `eta_prediction/eta_rf_model.joblib` -> `POST /predict/eta`
- `cancellation_prediction/cancellation_rf_model.joblib` -> `POST /predict/cancellation`
- `anomaly_detection/isolation_forest_model.joblib` + `anomaly_detection/scaler.joblib` -> `POST /predict/anomaly`
- `recommendation_system/user_cf_model.joblib` + `data/customers.csv` + `data/restaurants.csv` -> `GET /recommendations/{customer_id}`
- `customer_support_chatbot/chatbot_index.joblib` -> `POST /chat`

## Live Endpoint Test Results

| Test Case | HTTP Status | Outcome |
| :--- | :---: | :--- |
| GET / | `200` | `{'project': 'Zomato Order Intelligence Platform', 'status': 'running', 'endpoints': ['GET /', 'GET /health', '...` |
| GET /health | `200` | `{'status': 'healthy', 'models_loaded': {'eta_model': True, 'cancel_model': True, 'anomaly_model': True, 'anoma...` |
| POST /predict/eta | `200` | `{'predicted_delivery_time_min': 60.99, 'unit': 'minutes', 'model_used': 'eta_rf_model.joblib'}...` |
| POST /predict/cancellation (low risk) | `200` | `{'cancellation_probability': 0.163, 'predicted_cancelled': 0, 'risk_level': 'low', 'model_used': 'cancellation...` |
| POST /predict/cancellation (high risk) | `200` | `{'cancellation_probability': 0.8437, 'predicted_cancelled': 1, 'risk_level': 'high', 'model_used': 'cancellati...` |
| POST /predict/eta (invalid city -> 422) | `422` | `{'detail': [{'type': 'value_error', 'loc': ['body', 'city'], 'msg': "Value error, Unsupported city 'Atlantis'....` |
| POST /predict/anomaly (normal) | `200` | `{'is_anomaly': False, 'predicted_label': 0, 'anomaly_score': 0.268469, 'model_used': 'isolation_forest_model.j...` |
| POST /predict/anomaly (extreme basket) | `200` | `{'is_anomaly': True, 'predicted_label': 1, 'anomaly_score': -0.062498, 'model_used': 'isolation_forest_model.j...` |
| GET /recommendations/1 (no mapping) | `200` | `{'customer_id': 1, 'mapping_available': False, 'panel_user_id': None, 'message': 'No customer_id-to-user_id ma...` |
| GET /recommendations/1?panel_user_id=1 | `200` | `{'customer_id': 1, 'mapping_available': True, 'panel_user_id': 1, 'message': 'Top-5 collaborative filtering re...` |
| GET /recommendations/9999 (missing -> 404) | `404` | `{'detail': 'customer_id=9999 was not found in data/customers.csv (valid range: 1..1800).'}...` |
| POST /chat (golden policy query) | `200` | `{'question': "How long until my cancelled order's money comes back?", 'answered': True, 'answer': 'Based on ou...` |
| POST /chat (out-of-scope refusal) | `200` | `{'question': 'What is the stock price of Zomato today?', 'answered': False, 'answer': 'Sorry, that information...` |

## Sample JSON Responses

### GET / (`HTTP 200`)

```json
{
  "project": "Zomato Order Intelligence Platform",
  "status": "running",
  "endpoints": [
    "GET /",
    "GET /health",
    "POST /predict/eta",
    "POST /predict/cancellation",
    "POST /predict/anomaly",
    "GET /recommendations/{customer_id}",
    "POST /chat"
  ]
}
```

### GET /health (`HTTP 200`)

```json
{
  "status": "healthy",
  "models_loaded": {
    "eta_model": true,
    "cancel_model": true,
    "anomaly_model": true,
    "anomaly_scaler": true,
    "cf_artefacts": true,
    "chatbot": true
  }
}
```

### POST /predict/eta (`HTTP 200`)

```json
{
  "predicted_delivery_time_min": 60.99,
  "unit": "minutes",
  "model_used": "eta_rf_model.joblib"
}
```

### POST /predict/cancellation (low risk) (`HTTP 200`)

```json
{
  "cancellation_probability": 0.163,
  "predicted_cancelled": 0,
  "risk_level": "low",
  "model_used": "cancellation_rf_model.joblib"
}
```

### POST /predict/cancellation (high risk) (`HTTP 200`)

```json
{
  "cancellation_probability": 0.8437,
  "predicted_cancelled": 1,
  "risk_level": "high",
  "model_used": "cancellation_rf_model.joblib"
}
```

### POST /predict/eta (invalid city -> 422) (`HTTP 422`)

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Value error, Unsupported city 'Atlantis'. Choose from ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune'].",
      "input": "Atlantis",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### POST /predict/anomaly (normal) (`HTTP 200`)

```json
{
  "is_anomaly": false,
  "predicted_label": 0,
  "anomaly_score": 0.268469,
  "model_used": "isolation_forest_model.joblib"
}
```

### POST /predict/anomaly (extreme basket) (`HTTP 200`)

```json
{
  "is_anomaly": true,
  "predicted_label": 1,
  "anomaly_score": -0.062498,
  "model_used": "isolation_forest_model.joblib"
}
```

### GET /recommendations/1 (no mapping) (`HTTP 200`)

```json
{
  "customer_id": 1,
  "mapping_available": false,
  "panel_user_id": null,
  "message": "No customer_id-to-user_id mapping exists between data/customers.csv and data/interactions.csv (interactions.csv uses an independent rating panel user_id 1..3000). Pass ?panel_user_id=<id> explicitly if you want recommendations for a specific interactions panel user.",
  "recommendations": []
}
```

### GET /recommendations/1?panel_user_id=1 (`HTTP 200`)

```json
{
  "customer_id": 1,
  "mapping_available": true,
  "panel_user_id": 1,
  "message": "Top-5 collaborative filtering recommendations for interactions panel user_id=1.",
  "recommendations": [
    {
      "rank": 1,
      "restaurant_id": 15,
      "predicted_score": 3.0599,
      "cuisine": "Pizza",
      "restaurant_rating": 4.7,
      "avg_prep_min": 20.5,
      "price_tier": 2
    },
    {
      "rank": 2,
      "restaurant_id": 73,
      "predicted_score": 3.0383,
      "cuisine": "Pizza",
      "restaurant_rating": 4.5,
      "avg_prep_min": 12.6,
      "price_tier": 3
    },
    {
      "rank": 3,
      "restaurant_id": 47,
      "predicted_score": 3.0372,
      "cuisine": "Pizza",
      "restaurant_rating": 4.4,
      "avg_prep_min": 13.3,
      "price_tier": 1
    },
    {
      "rank": 4,
      "restaurant_id": 57,
      "predicted_score": 3.0285,
      "cuisine": "South Indian",
      "restaurant_rating": 4.7,
      "avg_prep_min": 13.2,
      "price_tier": 2
    },
    {
      "rank": 5,
      "restaurant_id": 13,
      "predicted_score": 3.0285,
      "cuisine": "Pizza",
      "restaurant_rating": 4.7,
      "avg_prep_min": 15.0,
      "price_tier": 1
    }
  ]
}
```

### GET /recommendations/9999 (missing -> 404) (`HTTP 404`)

```json
{
  "detail": "customer_id=9999 was not found in data/customers.csv (valid range: 1..1800)."
}
```

### POST /chat (golden policy query) (`HTTP 200`)

```json
{
  "question": "How long until my cancelled order's money comes back?",
  "answered": true,
  "answer": "Based on our Help Center policy: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. (Additional note: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.) [Sources: ZPOL-RF-02, ZPOL-PY-01]",
  "sources": [
    "ZPOL-RF-02",
    "ZPOL-PY-01"
  ],
  "top_score": 0.4268
}
```

### POST /chat (out-of-scope refusal) (`HTTP 200`)

```json
{
  "question": "What is the stock price of Zomato today?",
  "answered": false,
  "answer": "Sorry, that information is unavailable in our Zomato Help Center knowledge base. Please contact customer support in the app for assistance.",
  "sources": [],
  "top_score": 0.058
}
```
