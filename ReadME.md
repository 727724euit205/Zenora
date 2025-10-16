🧠 Digital Well-being Companion
This project uses digital behavior data (screen time, app usage, notifications, etc.) to predict a user's mental wellness risk using a machine learning model trained on 500+ real-world entries. Built with Streamlit for a clean, responsive UI.

📌 Features
🔢 Predicts mental wellbeing risk as Low, Medium, or High

🧠 Uses Random Forest Classifier trained on behavioral indicators

📊 Accuracy: 86%, with balanced precision and recall across classes

🌐 Clean, interactive Streamlit interface

💾 Outputs .pkl model for easy deployment

📂 Dataset Used
Source: Mental Health and Digital Behavior (2020–2024)

Rows: 500+ records

Key features:

screen_time

sleep_duration

number_of_apps_used

notification_count

social_interactions

academic_score

stress_level

anxiety_level

digital_wellbeing_score (target, binned into 3 categories)

⚙️ How It Works
Preprocess the data and bin digital_wellbeing_score into 3 labels.

Train a Random Forest Classifier

Save the model using joblib as mental_health_model.pkl

Streamlit frontend takes user inputs and classifies mental risk.

mental-health-detector/
├── app.py                     # Streamlit UI
├── model.pkl                  # Trained ML model
├── mental_health_model.ipynb  # Training & evaluation
├── requirements.txt
├── README.md
└── mental_health_data.csv     # Cleaned dataset (if included)
📈 Model Performance
Class	Precision	Recall	F1-Score
Low	0.95	0.82	0.88
Medium	0.85	0.89	0.87
High	0.81	0.84	0.82

Accuracy: 86%