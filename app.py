import os
import streamlit as st
import pandas as pd
import pickle
import requests

# ==============================
# 🔑 Groq API Key
# ==============================
GROQ_API_KEY = " "
# Instead, use environment variables:
GROQ_API_KEY = os.getenv("GROQ_API_KEY")



model = pickle.load(open("placement_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ==============================
# Theme selection
# ==============================
theme = st.selectbox(
    "Select Theme", ["Light", "Dark", "Blue", "Green"], index=0)

# Apply theme styles
if theme == "Dark":
    st.markdown("""
        <style>
        .stApp { background-color: #0e1117; color: #ffffff; }
        .stTextInput>div>div>input { background-color: #1c1f26; color: #ffffff; }
        .stSlider>div>div>div { color: #ffffff; }
        .stButton>button { background-color: #4CAF50; color: #ffffff; }
        </style>
        """, unsafe_allow_html=True)

elif theme == "Blue":
    st.markdown("""
        <style>
        .stApp { background-color: #e6f0ff; color: #001f4d; }
        .stTextInput>div>div>input { background-color: #cce0ff; color: #001f4d; }
        .stButton>button { background-color: #0040ff; color: #ffffff; }
        </style>
        """, unsafe_allow_html=True)

elif theme == "Green":
    st.markdown("""
        <style>
        .stApp { background-color: #e8f5e9; color: #1b5e20; }
        .stTextInput>div>div>input { background-color: #c8e6c9; color: #1b5e20; }
        .stButton>button { background-color: #388e3c; color: #ffffff; }
        </style>
        """, unsafe_allow_html=True)

else:  
    st.markdown("""
        <style>
        .stApp { background-color: #ffffff; color: #000000; }
        .stTextInput>div>div>input { background-color: #f0f2f6; color: #000000; }
        .stButton>button { background-color: #4CAF50; color: #ffffff; }
        </style>
        """, unsafe_allow_html=True)


st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🎓 Campus Placement Prediction</h1>",
            unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Fill student details and click Predict</p>",
            unsafe_allow_html=True)
st.write("---")


col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    ssc_b = st.selectbox("SSC Board", ["Central", "Others"])
    hsc_b = st.selectbox("HSC Board", ["Central", "Others"])
    workex = st.selectbox("Work Experience", ["Yes", "No"])
with col2:
    hsc_s = st.selectbox("HSC Stream", ["Commerce", "Science", "Arts"])
    degree_t = st.selectbox("Degree Type", ["Sci&Tech", "Comm&Mgmt", "Others"])
    specialisation = st.selectbox("MBA Specialisation", ["Mkt&HR", "Mkt&Fin"])

with st.expander("📊 Academic Scores"):
    ssc_p = st.slider("SSC Percentage", 0, 100, 60)
    hsc_p = st.slider("HSC Percentage", 0, 100, 60)
    degree_p = st.slider("Degree Percentage", 0, 100, 60)
    etest_p = st.slider("E-Test Percentage", 0, 100, 60)
    mba_p = st.slider("MBA Percentage", 0, 100, 60)


gender_map = {"Male": 1, "Female": 0}
ssc_b_map = {"Central": 1, "Others": 0}
hsc_b_map = {"Central": 1, "Others": 0}
hsc_s_map = {"Commerce": 0, "Science": 1, "Arts": 2}
degree_t_map = {"Sci&Tech": 0, "Comm&Mgmt": 1, "Others": 2}
workex_map = {"Yes": 1, "No": 0}
specialisation_map = {"Mkt&HR": 0, "Mkt&Fin": 1}

gender_encoded = gender_map[gender]
ssc_b_encoded = ssc_b_map[ssc_b]
hsc_b_encoded = hsc_b_map[hsc_b]
hsc_s_encoded = hsc_s_map[hsc_s]
degree_t_encoded = degree_t_map[degree_t]
workex_encoded = workex_map[workex]
specialisation_encoded = specialisation_map[specialisation]


if st.button("🔮 Predict Placement", use_container_width=True):
    feature_order = model.feature_names_in_
    salary = 0
    input_df = pd.DataFrame([[gender_encoded, ssc_b_encoded, hsc_b_encoded, hsc_s_encoded,
                              degree_t_encoded, workex_encoded, specialisation_encoded,
                              ssc_p, hsc_p, degree_p, etest_p, mba_p, salary]],
                            columns=feature_order)
    num_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    prediction = model.predict(input_df)
    if prediction[0] == 1:
        st.success("🎉 Placement Status:  Placed")
        st.info("💡 Tip: Good scores and work experience improve placement chances!")
    else:
        st.error("Placement Status: Not Placed")
        st.warning(
            "💡 Tip: Improve scores or gain work experience to increase chances!")

st.write("---")


st.subheader("🤖 Career Guidance Chatbot")
user_input = st.text_input("Ask anything about placements, skills, or career:")

if st.button("Chat"):
    if user_input.strip() != "":
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": "You are a helpful career counselor for campus placements."},
                {"role": "user", "content": user_input}
            ],
            "temperature": 0.7
        }
        response = requests.post("https://api.groq.com/openai/v1/chat/completions",
                                 headers=headers, json=data)
        if response.status_code == 200:
            reply = response.json()["choices"][0]["message"]["content"]
            st.markdown(f"*Chatbot 🤖:* {reply}")
        else:
            st.error(f"Groq API Error: {response.text}")