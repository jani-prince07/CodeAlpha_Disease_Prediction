import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import streamlit as st

# =====================================================================
# STEP 1: LOADING THE MEDICAL RECORDS AND TRAINING THE ARTIFICIAL PANEL
# =====================================================================
@st.cache_data
def train_medical_model():
    # 1. Open and read our dataset table file
    data_table = pd.read_csv("diabetes.csv")
    
    # 2. Separate input statistics (Symptoms) from the target answer column (Outcome)
    # X contains all diagnostic columns: Pregnancies, Glucose, BloodPressure, etc.
    X = data_table.drop(columns=['Outcome'])
    # y contains only the final ground-truth answers (1 or 0)
    y = data_table['Outcome']
    
    # 3. Split the data records using an 80/20 training rule
    # 80% of rows are given to the algorithm to teach it patterns (X_train, y_train)
    # 20% of rows are completely hidden away to test its accuracy later (X_test, y_test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Initialize our computational panel of 100 decision trees
    medical_panel = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # 5. Feed the training rows into the panel to let it learn the correlation metrics
    medical_panel.fit(X_train, y_train)
    
    # 6. Evaluate accuracy performance using our hidden test data rows
    test_predictions = medical_panel.predict(X_test)
    calculated_accuracy = accuracy_score(y_test, test_predictions)
    
    return medical_panel, calculated_accuracy

# Execute our background loading and training logic pipeline
trained_model, model_accuracy = train_medical_model()

# =====================================================================
# STEP 2: DESIGNING THE GRAPHICAL INTERACTIVE WEB USER INTERFACE
# =====================================================================
# Configure standard web browser view layouts
st.set_page_config(page_title="AI Disease Predictor", layout="centered")

st.title("🩺 AI Medical Disease Prediction Dashboard")
st.markdown("This intelligent diagnostic panel evaluates user-submitted vitals to assess historical probabilities of metabolic diabetes metrics.")
st.sidebar.info(f"🧬 **Model Training Performance Metrics:** {model_accuracy * 100:.2f}% Verified Testing Accuracy Score.")

st.subheader("📋 Input Current Patient Vitals Matrix:")

# Establish dual-column layout structures on the webpage
left_column, right_column = st.columns(2)

with left_column:
    val_pregnancies = st.slider("Total Pregnancies Experience Rate", 0, 17, 2)
    val_glucose = st.slider("Plasma Glucose Concentration (mg/dL)", 0, 200, 110)
    val_blood_press = st.slider("Diastolic Blood Pressure (mm Hg)", 0, 122, 70)
    val_skin_thick = st.slider("Triceps Skin Fold Thickness (mm)", 0, 99, 20)

with right_column:
    val_insulin = st.slider("2-Hour Serum Insulin Metrics (mu U/ml)", 0, 846, 79)
    val_bmi = st.slider("Body Mass Index Ratio Scale (Weight/Height^2)", 0.0, 67.1, 31.4)
    val_pedigree = st.slider("Diabetes Pedigree Family History Score Function", 0.078, 2.420, 0.471, step=0.001)
    val_age = st.slider("Current Chronological Patient Age (Years)", 21, 81, 33)

# =====================================================================
# STEP 3: RUNNING THE CLINICAL INFERENCE AND PREDICTION CALCULATION
# =====================================================================
# Package individual webpage input values into a matching layout array for the model
processed_input_array = np.array([[val_pregnancies, val_glucose, val_blood_press, val_skin_thick, 
                                   val_insulin, val_bmi, val_pedigree, val_age]])

st.write("") # Clear space layout break

# Execute prediction logic exclusively upon interactive mouse click events
if st.button("Execute Diagnostic Evaluation Strategy", type="primary"):
    # Run the user inputs through our 100 decision trees to determine classification
    final_output_prediction = trained_model.predict(processed_input_array)
    # Compute precise probability weight factors
    probability_distribution = trained_model.predict_proba(processed_input_array)[0][1]
    
    st.markdown("### 🔍 Model Diagnostic Evaluation Response:")
    
    if final_output_prediction[0] == 1:
        st.error(f"⚠️ **High Clinical Risk Vector Detected:** The analytical matrix displays high statistical correlation with diabetic profiles. (Mathematical Probability Matrix Weight: {probability_distribution * 100:.2f}%)")
    else:
        st.success(f"✅ **Low Risk Baseline Parameters Confirmed:** The patient's vitals sit safely within expected normal parameters. (Probability of Absence Score: {(1 - probability_distribution) * 100:.2f}%)")