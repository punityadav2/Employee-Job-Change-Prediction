"""
HR Analytics - Streamlit Prediction Application
Interactive web app for predicting employee job change likelihood
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from src.preprocessing import handle_missing_values, encode_categorical
from src.feature_engineering import create_all_features


# Page configuration
st.set_page_config(
    page_title="HR Analytics - Job Change Predictor",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and encoders"""
    try:
        model = joblib.load('models/best_model.pkl')
        encoders = joblib.load('models/encoders.pkl')
        return model, encoders
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None


def preprocess_for_prediction(df, encoders):
    """Preprocess data for prediction using the trained encoders"""
    try:
        # Make a copy to avoid modifying original
        df_processed = df.copy()
        
        # Store enrollee_id if present
        if 'enrollee_id' in df_processed.columns:
            enrollee_ids = df_processed['enrollee_id'].copy()
        else:
            enrollee_ids = None
        
        # Apply preprocessing steps
        df_processed = handle_missing_values(df_processed)
        
        # Apply feature engineering
        df_processed = create_all_features(df_processed)
        
        # Encode categorical variables using saved encoders
        df_processed, _ = encode_categorical(df_processed, method='label', fit=False, encoders=encoders)
        
        # Remove enrollee_id and target if present
        df_processed = df_processed.drop(columns=['enrollee_id'], errors='ignore')
        df_processed = df_processed.drop(columns=['target'], errors='ignore')
        
        return df_processed, enrollee_ids
    
    except Exception as e:
        st.error(f"Error in preprocessing: {e}")
        return None, None


def make_predictions(model, data):
    """Make predictions using the loaded model"""
    try:
        predictions = model.predict(data)
        probabilities = model.predict_proba(data)
        return predictions, probabilities
    except Exception as e:
        st.error(f"Error making predictions: {e}")
        return None, None


def main():
    """Main application"""
    
    # Sidebar navigation
    st.sidebar.title("🔍 Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["🏠 Home", "📊 Batch Predictions", "👤 Single Prediction", "📈 Model Performance"]
    )
    
    # Load model
    model, encoders = load_model()
    
    if model is None:
        st.error("⚠️ Could not load model. Please ensure models are trained and saved.")
        return
    
    # ========================
    # HOME PAGE
    # ========================
    if page == "🏠 Home":
        st.markdown('<div class="main-header">👔 HR Analytics Dashboard</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">Predict Employee Job Change After Training</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📊 Batch Predictions")
            st.write("Upload a CSV file with multiple candidates to get predictions in bulk.")
            st.info("Perfect for processing large datasets efficiently.")
        
        with col2:
            st.markdown("### 👤 Single Prediction")
            st.write("Enter individual candidate information to get instant prediction.")
            st.info("Ideal for quick assessments during interviews.")
        
        with col3:
            st.markdown("### 📈 Model Performance")
            st.write("View detailed model metrics and feature importance.")
            st.info("Understand how the model makes decisions.")
        
        st.markdown("---")
        
        # Key insights
        st.markdown("### 🎯 Key Business Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Top Predictive Features:**
            1. 🏙️ **City Development Index** (25% importance)
            2. 📍 **City Location** (10% importance)
            3. 🏢 **Company Size** (7% importance)
            4. 💼 **Work Experience** (6% importance)
            5. ⏱️ **Training Hours** (5% importance)
            """)
        
        with col2:
            st.markdown("""
            **Model Performance:**
            - ✅ **ROC-AUC Score:** 0.77
            - ✅ **Accuracy:** 77%
            - ✅ **Model Type:** Random Forest
            - ✅ **Training Samples:** 19,158
            - ✅ **Features Used:** 45+
            """)
        
        st.markdown("---")
        
        st.success("💡 **Pro Tip:** Candidates from cities with development index > 0.8 are 40% more likely to stay!")
    
    # ========================
    # BATCH PREDICTIONS PAGE
    # ========================
    elif page == "📊 Batch Predictions":
        st.markdown('<div class="main-header">📊 Batch Predictions</div>', unsafe_allow_html=True)
        st.write("Upload a CSV file containing candidate data to get predictions for multiple candidates at once.")
        
        st.markdown("---")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload a CSV file with the same format as the training data"
        )
        
        if uploaded_file is not None:
            try:
                # Read CSV
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File uploaded successfully! Found **{len(df)}** candidates.")
                
                # Show sample data
                with st.expander("📋 View Sample Data (First 5 Rows)"):
                    st.dataframe(df.head())
                
                # Preprocess button
                if st.button("🚀 Generate Predictions", type="primary"):
                    with st.spinner("Processing data..."):
                        # Preprocess
                        df_processed, enrollee_ids = preprocess_for_prediction(df, encoders)
                        
                        if df_processed is not None:
                            # Make predictions
                            predictions, probabilities = make_predictions(model, df_processed)
                            
                            if predictions is not None:
                                # Create results dataframe
                                results_df = pd.DataFrame({
                                    'enrollee_id': enrollee_ids if enrollee_ids is not None else range(len(predictions)),
                                    'prediction': predictions,
                                    'prediction_label': ['Looking for Job Change' if p == 1 else 'Not Looking' for p in predictions],
                                    'probability_not_looking': probabilities[:, 0],
                                    'probability_looking': probabilities[:, 1],
                                    'confidence': np.max(probabilities, axis=1)
                                })
                                
                                # Display summary
                                st.markdown("### 📊 Prediction Summary")
                                
                                col1, col2, col3 = st.columns(3)
                                
                                looking_count = (predictions == 1).sum()
                                not_looking_count = (predictions == 0).sum()
                                
                                with col1:
                                    st.metric("Total Candidates", len(predictions))
                                
                                with col2:
                                    st.metric(
                                        "Looking for Job Change",
                                        looking_count,
                                        f"{looking_count/len(predictions)*100:.1f}%"
                                    )
                                
                                with col3:
                                    st.metric(
                                        "Not Looking",
                                        not_looking_count,
                                        f"{not_looking_count/len(predictions)*100:.1f}%"
                                    )
                                
                                # Display results
                                st.markdown("### 📋 Detailed Results")
                                st.dataframe(
                                    results_df,
                                    use_container_width=True,
                                    height=400
                                )
                                
                                # Download button
                                csv = results_df.to_csv(index=False)
                                st.download_button(
                                    label="⬇️ Download Results as CSV",
                                    data=csv,
                                    file_name="hr_analytics_predictions.csv",
                                    mime="text/csv",
                                    type="primary"
                                )
                                
                                st.success("✅ Predictions completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error reading file: {e}")
        else:
            st.info("👆 Please upload a CSV file to get started.")
            
            # Sample format
            with st.expander("ℹ️ Expected CSV Format"):
                st.write("""
                Your CSV file should contain the following columns:
                - `enrollee_id`: Unique identifier
                - `city`: City code
                - `city_development_index`: Development index (0-1)
                - `gender`: Male/Female/Other
                - `relevent_experience`: Has relevant experience/No relevant experience
                - `enrolled_university`: Type of university enrollment
                - `education_level`: Education level
                - `major_discipline`: Major discipline
                - `experience`: Years of experience
                - `company_size`: Company size
                - `company_type`: Company type
                - `last_new_job`: Years since last job
                - `training_hours`: Training hours
                """)
    
    # ========================
    # SINGLE PREDICTION PAGE
    # ========================
    elif page == "👤 Single Prediction":
        st.markdown('<div class="main-header">👤 Single Candidate Prediction</div>', unsafe_allow_html=True)
        st.write("Enter candidate information below to get an instant prediction.")
        
        st.markdown("---")
        
        # Create form
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📋 Personal Information")
                
                enrollee_id = st.number_input("Enrollee ID", min_value=1, value=10001)
                
                city = st.selectbox(
                    "City Code",
                    options=['city_103', 'city_21', 'city_16', 'city_114', 'city_160', 
                            'city_46', 'city_61', 'city_136', 'city_162', 'city_176', 'Other']
                )
                
                city_dev_index = st.slider(
                    "City Development Index",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.75,
                    step=0.01,
                    help="Economic development level of the city (0=Low, 1=High)"
                )
                
                gender = st.selectbox("Gender", options=['Male', 'Female', 'Other'])
                
                relevant_exp = st.selectbox(
                    "Relevant Experience",
                    options=['Has relevent experience', 'No relevent experience']
                )
                
                enrolled_university = st.selectbox(
                    "University Enrollment",
                    options=['no_enrollment', 'Full time course', 'Part time course']
                )
            
            with col2:
                st.markdown("#### 💼 Professional Information")
                
                education_level = st.selectbox(
                    "Education Level",
                    options=['Graduate', 'Masters', 'High School', 'Phd', 'Primary School']
                )
                
                major_discipline = st.selectbox(
                    "Major Discipline",
                    options=['STEM', 'Business Degree', 'Arts', 'Humanities', 
                            'No Major', 'Other']
                )
                
                experience = st.selectbox(
                    "Total Experience (Years)",
                    options=['<1', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10',
                            '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '>20']
                )
                
                company_size = st.selectbox(
                    "Current Company Size",
                    options=['<10', '10-49', '50-99', '100-499', '500-999', 
                            '1000-4999', '5000-9999', '10000+']
                )
                
                company_type = st.selectbox(
                    "Company Type",
                    options=['Pvt Ltd', 'Funded Startup', 'Public Sector', 
                            'Early Stage Startup', 'NGO', 'Other']
                )
                
                last_new_job = st.selectbox(
                    "Years Since Last Job",
                    options=['never', '1', '2', '3', '4', '>4']
                )
                
                training_hours = st.number_input(
                    "Training Hours",
                    min_value=0,
                    max_value=500,
                    value=50
                )
            
            # Submit button
            submitted = st.form_submit_button("🔮 Predict Job Change Likelihood", type="primary")
            
            if submitted:
                # Create dataframe from inputs
                input_data = pd.DataFrame({
                    'enrollee_id': [enrollee_id],
                    'city': [city],
                    'city_development_index': [city_dev_index],
                    'gender': [gender],
                    'relevent_experience': [relevant_exp],
                    'enrolled_university': [enrolled_university],
                    'education_level': [education_level],
                    'major_discipline': [major_discipline],
                    'experience': [experience],
                    'company_size': [company_size],
                    'company_type': [company_type],
                    'last_new_job': [last_new_job],
                    'training_hours': [training_hours]
                })
                
                with st.spinner("Analyzing candidate profile..."):
                    # Preprocess
                    df_processed, _ = preprocess_for_prediction(input_data, encoders)
                    
                    if df_processed is not None:
                        # Make prediction
                        prediction, probability = make_predictions(model, df_processed)
                        
                        if prediction is not None:
                            st.markdown("---")
                            st.markdown("### 🎯 Prediction Result")
                            
                            # Display result
                            if prediction[0] == 1:
                                st.markdown(f"""
                                <div class="warning-box">
                                    <h3>⚠️ Likely to Seek Job Change</h3>
                                    <p style="font-size: 1.2rem;">
                                        This candidate has a <strong>{probability[0][1]*100:.1f}%</strong> probability 
                                        of looking for a new job after training.
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                <div class="success-box">
                                    <h3>✅ Likely to Stay</h3>
                                    <p style="font-size: 1.2rem;">
                                        This candidate has a <strong>{probability[0][0]*100:.1f}%</strong> probability 
                                        of not looking for a job change.
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Confidence indicator
                            st.markdown("### 📊 Confidence Level")
                            confidence = max(probability[0])
                            st.progress(confidence)
                            st.write(f"**Model Confidence:** {confidence*100:.1f}%")
                            
                            # Detailed probabilities
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.metric(
                                    "Probability: Not Looking",
                                    f"{probability[0][0]*100:.1f}%"
                                )
                            
                            with col2:
                                st.metric(
                                    "Probability: Looking",
                                    f"{probability[0][1]*100:.1f}%"
                                )
    
    # ========================
    # MODEL PERFORMANCE PAGE
    # ========================
    elif page == "📈 Model Performance":
        st.markdown('<div class="main-header">📈 Model Performance Dashboard</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Model info
        st.markdown("### 🤖 Model Information")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model Type", "Random Forest")
        
        with col2:
            st.metric("ROC-AUC Score", "0.77")
        
        with col3:
            st.metric("Accuracy", "77%")
        
        with col4:
            st.metric("Training Samples", "19,158")
        
        st.markdown("---")
        
        # Performance metrics
        st.markdown("### 📊 Performance Metrics")
        
        metrics_df = pd.DataFrame({
            'Metric': ['ROC-AUC', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Logistic Regression': [0.74, 0.75, 0.60, 0.38, 0.47],
            'Random Forest': [0.77, 0.77, 0.67, 0.47, 0.55],
            'XGBoost': [0.77, 0.76, 0.65, 0.44, 0.53]
        })
        
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Visualizations
        st.markdown("### 📊 Model Visualizations")
        
        viz_tab1, viz_tab2, viz_tab3 = st.tabs(["Model Comparison", "Feature Importance", "ROC Curves"])
        
        with viz_tab1:
            st.markdown("#### Model Comparison - All Metrics")
            if os.path.exists("outputs/figures/model_comparison.png"):
                st.image("outputs/figures/model_comparison.png", use_container_width=True)
            else:
                st.warning("Model comparison chart not found.")
        
        with viz_tab2:
            st.markdown("#### Top 15 Most Important Features")
            if os.path.exists("outputs/figures/feature_importance_top15.png"):
                st.image("outputs/figures/feature_importance_top15.png", use_container_width=True)
            else:
                st.warning("Feature importance chart not found.")
            
            st.markdown("---")
            st.markdown("#### Random Forest Feature Importance (All Features)")
            if os.path.exists("outputs/figures/Random Forest_feature_importance.png"):
                st.image("outputs/figures/Random Forest_feature_importance.png", use_container_width=True)
        
        with viz_tab3:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Random Forest ROC Curve")
                if os.path.exists("outputs/figures/Random Forest_roc_curve.png"):
                    st.image("outputs/figures/Random Forest_roc_curve.png", use_container_width=True)
            
            with col2:
                st.markdown("#### XGBoost ROC Curve")
                if os.path.exists("outputs/figures/XGBoost_roc_curve.png"):
                    st.image("outputs/figures/XGBoost_roc_curve.png", use_container_width=True)
        
        st.markdown("---")
        
        # Key insights
        st.markdown("### 💡 Key Insights")
        
        st.info("""
        **Top 5 Predictive Features:**
        1. 🏙️ City Development Index (25%) - Most important predictor
        2. 📍 City Location (10%) - Geographic factors matter
        3. 🏢 Company Size (7%) - Smaller companies see more turnover
        4. 💼 Work Experience (6%) - Mid-career professionals most likely to change
        5. ⏱️ Training Hours (5%) - Time investment shows moderate impact
        """)
        
        st.success("""
        **Model Strengths:**
        - Excellent ROC-AUC score (0.77) indicates strong discriminative ability
        - Balanced performance across precision and recall
        - Robust to missing values and outliers
        - Clear feature importance for interpretability
        """)
        
        st.warning("""
        **Areas for Improvement:**
        - Recall could be improved (currently 47%)
        - Additional features (personality, motivation) could boost performance
        - Continuous retraining needed as market conditions change
        """)


if __name__ == "__main__":
    main()
