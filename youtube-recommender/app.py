import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from tensorflow.keras import layers

# ---------------- LOAD DATA ----------------
with open("data.pkl", "rb") as f:
    data = pickle.load(f)

pandas_df = data["pandas_df"]
user_encoder = data["user_encoder"]
video_encoder = data["video_encoder"]

# ---------------- BUILD MODEL ----------------
num_users = pandas_df["user_encoded"].nunique()
num_videos = pandas_df["video_encoded"].nunique()

user_input = layers.Input(shape=(1,))
video_input = layers.Input(shape=(1,))

user_embedding = layers.Embedding(num_users, 50)(user_input)
video_embedding = layers.Embedding(num_videos, 50)(video_input)

user_vec = layers.Flatten()(user_embedding)
video_vec = layers.Flatten()(video_embedding)

x = layers.Concatenate()([user_vec, video_vec])
x = layers.Dense(128, activation='relu')(x)
x = layers.Dense(64, activation='relu')(x)

output = layers.Dense(1, activation='sigmoid')(x)

model = tf.keras.Model(inputs=[user_input, video_input], outputs=output)

# Load weights
model.load_weights("model.weights.h5")

# ---------------- UI ----------------
st.title("🎥 YouTube Recommendation System")

# Select user (SAFE input)
user_id = st.selectbox("Select User ID", pandas_df["user_id"].unique())

# Button
if st.button("Recommend Videos"):

    user_encoded = user_encoder.transform([user_id])[0]

    video_ids = pandas_df["video_encoded"].unique()
    user_array = np.array([user_encoded] * len(video_ids))

    predictions = model.predict([user_array, video_ids])

    top_n = 5
    top_indices = predictions.flatten().argsort()[-top_n:][::-1]

    recommended_videos = video_ids[top_indices]
    recommended_video_ids = video_encoder.inverse_transform(recommended_videos)

    recommended_df = pandas_df[
        pandas_df["video_id"].isin(recommended_video_ids)
    ][["video_id", "category_id", "views"]]

    recommended_df = recommended_df.drop_duplicates(subset="video_id")
    recommended_df = recommended_df.sort_values(by="views", ascending=False)

    st.subheader(f"🎯 Recommendations for User {user_id}")

    for i, row in enumerate(recommended_df.itertuples(), 1):
        st.write(f"{i}. Video ID: {row.video_id} | Category: {row.category_id} | Views: {row.views}")