from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('fraud_detection_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return "Credit Card Fraud Detection API is Running"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        transaction = request.get_json()

        required_features = [f'V{i}' for i in range(1, 29)] + ['Amount']

        if not isinstance(transaction, dict):
            return jsonify({'error': 'Send transaction data as a JSON object'}), 400

        if not all(feature in transaction for feature in required_features):
            return jsonify({'error': 'All 29 features are required'}), 400

        input_data = pd.DataFrame(
            [[transaction[feature] for feature in required_features]],
            columns=required_features
        )

        input_data['Amount'] = np.log1p(input_data['Amount'])

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0][1]

        result = "Fraudulent Transaction" if prediction == 1 else "Legitimate Transaction"

        return jsonify({
            'prediction': int(prediction),
            'result': result,
            'fraud_probability': float(probability)
        })

    except Exception as error:
        return jsonify({'error': str(error)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
