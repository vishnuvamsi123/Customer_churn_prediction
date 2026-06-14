import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model data
model_path = os.path.join(app.root_path, 'churn_model.pkl')
if not os.path.exists(model_path):
    # Try parent directory or local
    model_path = 'churn_model.pkl'

with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
le = model_data['le']
feature_columns = model_data['columns']
cols_to_scale = model_data['cols_to_scale']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Create an input row filled with 0s matching training columns
        input_dict = {col: 0 for col in feature_columns}
        
        # Read form numerical values
        age = float(request.form.get('Age', 40))
        dependents = float(request.form.get('Number_of_Dependents', 0))
        referrals = float(request.form.get('Number_of_Referrals', 0))
        tenure = float(request.form.get('Tenure_in_Months', 12))
        long_distance = float(request.form.get('Avg_Monthly_Long_Distance_Charges', 0))
        gb_download = float(request.form.get('Avg_Monthly_GB_Download', 0))
        monthly_charge = float(request.form.get('Monthly_Charge', 50))
        total_charges = float(request.form.get('Total_Charges', monthly_charge * tenure))
        extra_data = float(request.form.get('Total_Extra_Data_Charges', 0))
        long_distance_total = float(request.form.get('Total_Long_Distance_Charges', long_distance * tenure))
        total_revenue = float(request.form.get('Total_Revenue', total_charges + long_distance_total))
        
        # Put numerical values in input_dict
        input_dict['Age'] = age
        input_dict['Number of Dependents'] = dependents
        input_dict['Number of Referrals'] = referrals
        input_dict['Tenure in Months'] = tenure
        input_dict['Avg Monthly Long Distance Charges'] = long_distance
        input_dict['Avg Monthly GB Download'] = gb_download
        input_dict['Monthly Charge'] = monthly_charge
        input_dict['Total Charges'] = total_charges
        input_dict['Total Extra Data Charges'] = extra_data
        input_dict['Total Long Distance Charges'] = long_distance_total
        input_dict['Total Revenue'] = total_revenue
        
        # Read binary values (Male/Female mapped to 1/0, Yes/No mapped to 1/0)
        input_dict['Gender'] = 1 if request.form.get('Gender') == 'Male' else 0
        
        yes_no_fields = [
            'Married', 'Phone_Service', 'Multiple_Lines', 'Internet_Service',
            'Unlimited_Data', 'Paperless_Billing', 'Online_Security', 'Online_Backup',
            'Device_Protection_Plan', 'Premium_Tech_Support', 'Streaming_TV',
            'Streaming_Movies', 'Streaming_Music'
        ]
        
        for field in yes_no_fields:
            # Map standard yes/no fields back to column name formatting with spaces
            col_name = field.replace('_', ' ')
            if col_name in input_dict:
                input_dict[col_name] = 1 if request.form.get(field) == 'Yes' else 0
                
        # Read categorical values and set dummy columns to 1
        cat_mappings = {
            'Payment Method': request.form.get('Payment_Method'),
            'Contract': request.form.get('Contract'),
            'Internet Type': request.form.get('Internet_Type'),
            'Offer': request.form.get('Offer')
        }
        
        for cat_name, val in cat_mappings.items():
            if val and val != 'None':
                dummy_col = f"{cat_name}_{val}"
                if dummy_col in input_dict:
                    input_dict[dummy_col] = 1
                    
        # City dummy encoding
        city = request.form.get('City', '').strip().title()
        if city:
            dummy_city = f"City_{city}"
            if dummy_city in input_dict:
                input_dict[dummy_city] = 1
                
        # Convert input dictionary to DataFrame
        X_input = pd.DataFrame([input_dict])
        
        # Scale the numerical features using saved MinMaxScaler
        X_input[cols_to_scale] = scaler.transform(X_input[cols_to_scale])
        
        # Run prediction
        pred = model.predict(X_input)[0]
        prob = model.predict_proba(X_input)[0]
        
        # Classes: 0: Churned, 1: Joined, 2: Stayed
        churn_prob = prob[0] * 100 # Probability of class 0 (Churned)
        stay_prob = prob[2] * 100 # Probability of class 2 (Stayed)
        
        # Determine risk label and styling
        if churn_prob >= 70:
            risk_level = 'High'
            risk_color = 'danger'
        elif churn_prob >= 35:
            risk_level = 'Medium'
            risk_color = 'warning'
        else:
            risk_level = 'Low'
            risk_color = 'success'
            
        prediction_label = le.classes_[pred]
        
        # Render page with result details
        return render_template('index.html',
                               prediction=prediction_label,
                               churn_probability=f"{churn_prob:.1f}",
                               stay_probability=f"{stay_prob:.1f}",
                               risk_level=risk_level,
                               risk_color=risk_color,
                               form_data=request.form)
                               
    except Exception as e:
        return render_template('index.html', error=f"An error occurred during prediction: {e}")

if __name__ == '__main__':
    app.run(debug=True, port=5002)
