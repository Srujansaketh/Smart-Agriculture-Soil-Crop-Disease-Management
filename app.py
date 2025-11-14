# import streamlit as st
# import joblib
# import numpy as np


# fertility_bundle = joblib.load("models/fertility_model.joblib")
# fertility_model = fertility_bundle["model"]
# fertility_imputer = fertility_bundle["imputer"]
# fertility_encoder = fertility_bundle.get("encoder", None)

# crop_bundle = joblib.load("models/crop_model.joblib")
# crop_model = crop_bundle["model"]
# crop_imputer = crop_bundle["imputer"]
# crop_encoder = crop_bundle.get("encoder", None)


# st.set_page_config(page_title="Soil & Crop Prediction", layout="wide")
# st.title("🌾 Soil Fertility , crop recommendation , Disease mitigation")
# st.markdown("### Modules: Soil Fertility • Crop Recommendation • Disease Prediction")

# tab1, tab2, tab3 = st.tabs(["🌱 Soil Fertility", "🌾 Crop Recommendation", "🧫 Disease Prediction"])


# with tab1:
#     st.header("🌱 Soil Fertility Prediction")
#     st.write("Enter your soil parameters manually:")

#     col1, col2, col3 = st.columns(3)

#     with col1:
#         N = st.number_input("Nitrogen (N)", value=None, step=1.0)
#         P = st.number_input("Phosphorus (P)", value=None, step=0.1)
#         K = st.number_input("Potassium (K)", value=None, step=1.0)
#         pH = st.number_input("pH", value=None, step=0.01)

#     with col2:
#         EC = st.number_input("Electrical Conductivity (EC)", value=None, step=0.01)
#         OC = st.number_input("Organic Carbon (OC)", value=None, step=0.01)
#         S = st.number_input("Sulphur (S)", value=None, step=0.1)
#         Zn = st.number_input("Zinc (Zn)", value=None, step=0.01)

#     with col3:
#         Fe = st.number_input("Iron (Fe)", value=None, step=0.01)
#         Cu = st.number_input("Copper (Cu)", value=None, step=0.01)
#         Mn = st.number_input("Manganese (Mn)", value=None, step=0.1)
#         B = st.number_input("Boron (B)", value=None, step=0.01)

#     if st.button("🔍 Predict Fertility"):
#         inputs = [N, P, K, pH, EC, OC, S, Zn, Fe, Cu, Mn, B]
#         if any(v is None for v in inputs):
#             st.warning("Please enter all soil parameters")
#         else:
#             input_data = np.array([inputs])
#             input_imp = fertility_imputer.transform(input_data)
#             pred = fertility_model.predict(input_imp)[0]

#             if fertility_encoder is not None:
#                 pred_label = fertility_encoder.inverse_transform([pred])[0]
#             else:
#                 pred_label = "Fertile" if pred == 1 else "Non-Fertile"

#             if pred_label.lower() == "fertile":
#                 st.markdown(f"<h2 style='color:green; text-align:center;'>✅ SOIL STATUS: FERTILE</h2>", unsafe_allow_html=True)
#             else:
#                 st.markdown(f"<h2 style='color:red; text-align:center;'>⚠️ SOIL STATUS: NOT FERTILE</h2>", unsafe_allow_html=True)


# with tab2:
#     st.header("🌾 Crop Recommendation System")
#     st.write("Enter soil and weather parameters manually:")

#     col1, col2, col3 = st.columns(3)

#     with col1:
#         N = st.number_input("Nitrogen (N)", value=None, step=1.0, key="crop_N")
#         P = st.number_input("Phosphorus (P)", value=None, step=0.1, key="crop_P")
#         K = st.number_input("Potassium (K)", value=None, step=1.0, key="crop_K")

#     with col2:
#         temperature = st.number_input("Temperature (°C)", value=None, step=0.1)
#         humidity = st.number_input("Humidity (%)", value=None, step=0.1)

#     with col3:
#         ph = st.number_input("pH", value=None, step=0.01, key="crop_pH")
#         rainfall = st.number_input("Rainfall (mm)", value=None, step=0.1)

#     if st.button("🌾 Recommend Crop"):
#         inputs = [N, P, K, temperature, humidity, ph, rainfall]
#         if any(v is None for v in inputs):
#             st.warning("Please enter all parameters")
#         else:
#             input_data = np.array([inputs])
#             input_imp = crop_imputer.transform(input_data)
#             pred = crop_model.predict(input_imp)[0]
#             crop_name = crop_encoder.inverse_transform([pred])[0]

#             st.markdown(f"<h2 style='color:green; text-align:center;'>🌿 Recommended Crop: {crop_name.upper()}</h2>", unsafe_allow_html=True)


# with tab3:
#     st.header("🧫 Disease Prediction")
#     st.write("Upload a leaf image to predict disease (Backend still in progress).")

    
#     uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

#     if uploaded_file is not None:
#         st.image(uploaded_file, caption="Uploaded Leaf Image", use_column_width=True)
#         st.info("🚧 Backend still working... Disease prediction not available yet.")
#     else:
#         st.warning("Please upload a leaf image to continue.")
    
import streamlit as st
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image

# ---------------------- Load Models ----------------------
fertility_bundle = joblib.load("models/fertility_model.joblib")
fertility_model = fertility_bundle["model"]
fertility_imputer = fertility_bundle["imputer"]
fertility_encoder = fertility_bundle.get("encoder", None)

crop_bundle = joblib.load("models/crop_model.joblib")
crop_model = crop_bundle["model"]
crop_imputer = crop_bundle["imputer"]
crop_encoder = crop_bundle.get("encoder", None)

# ---------------------- Streamlit UI ----------------------
st.set_page_config(page_title="Soil & Crop Prediction", layout="wide")
st.title("🌾 Soil Fertility, Crop Recommendation & Disease Mitigation")
st.markdown("### Modules: Soil Fertility • Crop Recommendation • Disease Prediction")

tab1, tab2, tab3 = st.tabs(["🌱 Soil Fertility", "🌾 Crop Recommendation", "🧫 Disease Prediction"])


# =========================================================
#                        TAB 1: SOIL FERTILITY
# =========================================================
with tab1:
    st.header("🌱 Soil Fertility Prediction")
    st.write("Enter your soil parameters manually:")

    col1, col2, col3 = st.columns(3)

    with col1:
        N = st.number_input("Nitrogen (N)", step=1.0)
        P = st.number_input("Phosphorus (P)", step=0.1)
        K = st.number_input("Potassium (K)", step=1.0)
        pH = st.number_input("pH", step=0.01)

    with col2:
        EC = st.number_input("Electrical Conductivity (EC)", step=0.01)
        OC = st.number_input("Organic Carbon (OC)", step=0.01)
        S = st.number_input("Sulphur (S)", step=0.1)
        Zn = st.number_input("Zinc (Zn)", step=0.01)

    with col3:
        Fe = st.number_input("Iron (Fe)", step=0.01)
        Cu = st.number_input("Copper (Cu)", step=0.01)
        Mn = st.number_input("Manganese (Mn)", step=0.1)
        B = st.number_input("Boron (B)", step=0.01)

    if st.button("🔍 Predict Fertility"):
        inputs = [N, P, K, pH, EC, OC, S, Zn, Fe, Cu, Mn, B]

        if any(v is None for v in inputs):
            st.warning("Please enter all soil parameters.")
        else:
            input_data = np.array([inputs])
            input_imp = fertility_imputer.transform(input_data)
            pred = fertility_model.predict(input_imp)[0]

            if fertility_encoder:
                pred_label = fertility_encoder.inverse_transform([pred])[0]
            else:
                pred_label = "Fertile" if pred == 1 else "Non-Fertile"

            color = "green" if pred_label.lower() == "fertile" else "red"
            st.markdown(f"<h2 style='color:{color}; text-align:center;'>✅ SOIL STATUS: {pred_label.upper()}</h2>", unsafe_allow_html=True)


# =========================================================
#                    TAB 2: CROP RECOMMENDATION
# =========================================================
with tab2:
    st.header("🌾 Crop Recommendation System")

    col1, col2, col3 = st.columns(3)

    with col1:
        N = st.number_input("Nitrogen (N)", step=1.0, key="crop_N")
        P = st.number_input("Phosphorus (P)", step=0.1, key="crop_P")
        K = st.number_input("Potassium (K)", step=1.0, key="crop_K")

    with col2:
        temperature = st.number_input("Temperature (°C)", step=0.1)
        humidity = st.number_input("Humidity (%)", step=0.1)

    with col3:
        ph = st.number_input("pH", step=0.01, key="crop_pH")
        rainfall = st.number_input("Rainfall (mm)", step=0.1)

    if st.button("🌾 Recommend Crop"):
        inputs = [N, P, K, temperature, humidity, ph, rainfall]

        if any(v is None for v in inputs):
            st.warning("Please enter all parameters.")
        else:
            input_data = np.array([inputs])
            input_imp = crop_imputer.transform(input_data)
            pred = crop_model.predict(input_imp)[0]
            crop_name = crop_encoder.inverse_transform([pred])[0]

            st.markdown(f"<h2 style='color:green; text-align:center;'>🌿 Recommended Crop: {crop_name.upper()}</h2>", unsafe_allow_html=True)


# =========================================================
#                    TAB 3: DISEASE DETECTION
# =========================================================
with tab3:
    st.header("🧫 Disease Prediction (Image Based)")
    st.write("Upload a leaf image to detect disease using EfficientNet model.")

    # Model Prediction Function
    def model_prediction(test_image):
        model = tf.keras.models.load_model("5BlockscnnBest.keras")
        image = Image.open(test_image).convert("RGB")
        image = image.resize((224, 224))
        input_arr = np.expand_dims(tf.keras.preprocessing.image.img_to_array(image), axis=0)
        prediction = model.predict(input_arr)
        result_index = np.argmax(prediction)
        confidence = prediction[0][result_index]
        return result_index, confidence

    class_name = ['Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust','Apple___healthy',
                  'Corn___Common_rust','Corn___Northern_Leaf_Blight','Corn___healthy','Cotton___Bacterial_blight',
                  'Cotton___Curl_virus','Cotton___Fusarium_wilt','Cotton___healthy','Grape___Black_rot',
                  'Grape___Esca','Grape___Leaf_blight','Grape___healthy','Pepper___Bacterial_spot',
                  'Pepper___healthy','Potato___Early_blight','Potato___Late_blight','Potato___healthy',
                  'Rice___Bacterial_leaf_blight','Rice___Brown_spot','Rice___Leaf_blast','Rice___healthy',
                  'Sugarcane___Mosaic','Sugarcane___Red_rot','Sugarcane___Rust','Sugarcane___healthy',
                  'Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight','Tomato___Leaf_Mold',
                  'Tomato___Septoria_leaf_spot','Tomato___Spider_mites','Tomato___Target_Spot','Tomato___Yellow_Leaf_Curl_Virus',
                  'Tomato___Mosaic_virus','Tomato___healthy']

    test_image = st.file_uploader("📤 Upload a Plant Leaf Image", type=["jpg", "jpeg", "png"])

    if test_image:
        st.image(test_image, caption="Uploaded Leaf Image", use_column_width=True)

        if st.button("🔎 Predict Disease"):
            with st.spinner("Analyzing Image..."):
                result_index, confidence = model_prediction(test_image)
                st.success(f"✅ Prediction: **{class_name[result_index]}**")
                st.info(f"📊 Confidence: **{confidence*100:.2f}%**")

