import streamlit as st
import pickle
import numpy as np

# Loading the Linear Regression model from the pickle file
def load_model():
    with open('C:\\Users\\hp\\Documents\\data science file\\Birthrate analysis PROJECT\\archive (13)\\tuned_linear_regression_model.pkl', 'rb') as file:
        model = pickle.load(file)  # Corrected this line
    return model

# Function to make predictions
def predict(model, features):
    # Ensure the features are in the right format for prediction
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    return prediction[0]

# Streamlit web app
def main():
    # Adding custom CSS for green and white background
    st.markdown(
        """
        <style>
        .title-stripe {
            background-color: #008000;  /* Green color */
            padding: 10px;
            border-radius: 10px;
            text-align: center;
            color: white;
        }
        .reportview-container {
            background-color: white;
            color: black;
        }
        </style>
        """, 
        unsafe_allow_html=True
    )

    # Title with green background
    st.markdown('<div class="title-stripe"><h1>Nigerian Birthrate Prediction</h1></div>', unsafe_allow_html=True)
    
    # Load the model
    model = load_model()
    
    st.write("Enter the input values (features) for prediction:")
    
    # Input fields for the features (assuming the model expects multiple features)
    feature1 = st.number_input("Input Year starting from 1950", value=0.0)
    
    # Collect the input values into a list
    features = [feature1]
    
    # When the user clicks "Predict"
    if st.button("Predict"):
        # Make the prediction
        prediction = predict(model, features)
        
        # Display the predicted result
        st.success(f"The predicted birthrate this year: {prediction}")

if __name__ == "__main__":
    main()
