import streamlit as st
import pickle
import numpy as np

with open("iris_svm_model.pkl", "rb") as file:
    model = pickle.load(file)
    
st.title("Iris Flower Classification")
st.write("Enter flower measurements to predict species")

sepal_length = st.number_input("Sepal Length", min_value=0.0)
sepal_width = st.number_input("Sepal Width", min_value=0.0)
petal_length = st.number_input("Petal Length", min_value=0.0)
petal_width = st.number_input("Petal Width", min_value=0.0)

if  st.button("Predict Species"):
    input_data = np.array([[sepal_length,
                            sepal_width,
                            petal_length,
                            petal_width]])    
    
    predicition = model.predict(input_data)
    
    if predicition == 0:
        st.success("Setosa")
    elif predicition == 1:
        st.success("Versicolor")
    else:
        st.success("Virginica")