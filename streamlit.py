import streamlit as st
import pandas as pd
import numpy as np
import pickle

import joblib

# Model yükleme fonksiyonu
@st.cache_data
def load_model():
    return joblib.load("C:/Users/HP/Desktop/xgb_model.joblib")  # Model dosyanızın yolu

model = load_model()


# Modelin beklediği sütunlar
REQUIRED_COLUMNS = [
    'age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week',
    'workclass_?', 'workclass_Federal-gov', 'workclass_Local-gov', 'workclass_Never-worked',
    'workclass_Private', 'workclass_Self-emp-inc', 'workclass_Self-emp-not-inc',
    'workclass_State-gov', 'workclass_Without-pay', 'education_10th', 'education_11th',
    'education_12th', 'education_1st-4th', 'education_5th-6th', 'education_7th-8th',
    'education_9th', 'education_Assoc-acdm', 'education_Assoc-voc', 'education_Bachelors',
    'education_Doctorate', 'education_HS-grad', 'education_Masters', 'education_Preschool',
    'education_Prof-school', 'education_Some-college', 'marital-status_Divorced',
    'marital-status_Married-AF-spouse', 'marital-status_Married-civ-spouse',
    'marital-status_Married-spouse-absent', 'marital-status_Never-married',
    'marital-status_Separated', 'marital-status_Widowed', 'occupation_?',
    'occupation_Adm-clerical', 'occupation_Armed-Forces', 'occupation_Craft-repair',
    'occupation_Exec-managerial', 'occupation_Farming-fishing', 'occupation_Handlers-cleaners',
    'occupation_Machine-op-inspct', 'occupation_Other-service', 'occupation_Priv-house-serv',
    'occupation_Prof-specialty', 'occupation_Protective-serv', 'occupation_Sales',
    'occupation_Tech-support', 'occupation_Transport-moving', 'relationship_Husband',
    'relationship_Not-in-family', 'relationship_Other-relative', 'relationship_Own-child',
    'relationship_Unmarried', 'relationship_Wife', 'race_Amer-Indian-Eskimo',
    'race_Asian-Pac-Islander', 'race_Black', 'race_Other', 'race_White', 'sex_Female',
    'sex_Male', 'native-country_?', 'native-country_Cambodia', 'native-country_Canada',
    'native-country_China', 'native-country_Columbia', 'native-country_Cuba',
    'native-country_Dominican-Republic', 'native-country_Ecuador', 'native-country_El-Salvador',
    'native-country_England', 'native-country_France', 'native-country_Germany',
    'native-country_Greece', 'native-country_Guatemala', 'native-country_Haiti',
    'native-country_Holand-Netherlands', 'native-country_Honduras', 'native-country_Hong',
    'native-country_Hungary', 'native-country_India', 'native-country_Iran',
    'native-country_Ireland', 'native-country_Italy', 'native-country_Jamaica',
    'native-country_Japan', 'native-country_Laos', 'native-country_Mexico',
    'native-country_Nicaragua', 'native-country_Outlying-US(Guam-USVI-etc)',
    'native-country_Peru', 'native-country_Philippines', 'native-country_Poland',
    'native-country_Portugal', 'native-country_Puerto-Rico', 'native-country_Scotland',
    'native-country_South', 'native-country_Taiwan', 'native-country_Thailand',
    'native-country_Trinadad&Tobago', 'native-country_United-States',
    'native-country_Vietnam', 'native-country_Yugoslavia'
]

# Kullanıcıdan girdi alma
st.title("Gelir Tahmin Uygulaması")

def get_user_input():
    age = st.number_input("Yaş",min_value=0, step=1, value=25)

    education_num = st.number_input("Eğitim Yılı", min_value=0, step=1, value=12)
    capital_gain = st.number_input("Sermaye Kazancı", min_value=0, step=1, value=0)
    capital_loss = st.number_input("Sermaye Kaybı", min_value=0, step=1, value=0)
    hours_per_week = st.number_input("Haftalık Çalışma Saati", min_value=0, step=1, value=40)

    workclass = st.selectbox("Çalışma Sınıfı", ["Private", "State-gov", "Federal-gov", "Self-emp-inc", "Self-emp-not-inc", "Without-pay", "Local-gov", "Never-worked", "?"])
    education = st.selectbox("Eğitim Durumu", ["Bachelors", "HS-grad", "Masters", "Some-college", "Assoc-acdm", "Assoc-voc", "Doctorate", "10th", "11th", "12th", "1st-4th", "5th-6th", "7th-8th", "9th", "Preschool", "Prof-school"])
    marital_status = st.selectbox("Medeni Durum", ["Never-married", "Married-civ-spouse", "Divorced", "Widowed", "Separated", "Married-spouse-absent", "Married-AF-spouse"])
    occupation = st.selectbox("Meslek", ["Exec-managerial", "Prof-specialty", "Craft-repair", "Adm-clerical", "Sales", "Machine-op-inspct", "Handlers-cleaners", "Other-service", "Transport-moving", "Farming-fishing", "Tech-support", "Protective-serv", "Priv-house-serv", "Armed-Forces", "?"])
    relationship = st.selectbox("İlişki Durumu", ["Husband", "Not-in-family", "Other-relative", "Own-child", "Unmarried", "Wife"])
    race = st.selectbox("Irk", ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"])
    sex = st.selectbox("Cinsiyet", ["Male", "Female"])
    native_country = st.selectbox("Doğduğu Ülke", [
        "United-States", "Mexico", "Philippines", "Germany", "Canada", "Puerto-Rico", "El-Salvador", "India", "Cuba", "China", "South", "Jamaica", "Italy", "Dominican-Republic", "Vietnam", "Guatemala", "Columbia", "Japan", "Poland", "Haiti", "Taiwan", "Iran", "Honduras", "England", "Peru", "Nicaragua", "Ecuador", "Thailand", "Ireland", "France", "Cambodia", "Hong", "Trinadad&Tobago", "Laos", "Outlying-US(Guam-USVI-etc)", "Scotland", "Hungary", "Greece", "Yugoslavia", "Portugal", "Holand-Netherlands", "?"])

    user_data = {
        'age': age,
        'fnlwgt': 70000,
        'education-num': education_num,
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours_per_week,
        'workclass': workclass,
        'education': education,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'sex': sex,
        'native-country': native_country,
    }
    return user_data

data = get_user_input()

data_df = pd.DataFrame([data])
data_encoded = pd.get_dummies(data_df)

for col in REQUIRED_COLUMNS:
    if col not in data_encoded.columns:
        data_encoded[col] = 0

# Sütun sırasını modele göre düzenle
data_encoded = data_encoded[REQUIRED_COLUMNS]

if st.button("Tahmin Yap"):
    prediction = model.predict(data_encoded)
    if prediction[0] > 0:
        sonuc = "Yüksek Gelir"
    else:
        sonuc= "Düşük Gelir"
    st.success(f"Tahmin Yapıldı! Sonuç: {sonuc}")
