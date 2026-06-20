import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Multilingual Song Recommender", page_icon="🎵")

@st.cache_data
def load_data():
    df = pd.read_csv("song_dataset.csv")
    genre_dummies = pd.get_dummies(df["genre"], prefix="genre")
    mood_dummies = pd.get_dummies(df["mood"], prefix="mood")
    scaler = MinMaxScaler()
    numeric_scaled = pd.DataFrame(
        scaler.fit_transform(df[["tempo", "energy", "danceability"]]),
        columns=["tempo_s", "energy_s", "dance_s"]
    )
    features = pd.concat([genre_dummies, mood_dummies, numeric_scaled], axis=1)
    sim_matrix = cosine_similarity(features)
    return df, sim_matrix

df, sim_matrix = load_data()

st.title("🎵 Multilingual Song Recommender")
st.write("Get song recommendations across English, Hindi, Tamil & Malayalam — based on genre, mood, and audio style, not just language.")

song_choice = st.selectbox("Pick a song:", df["title"].tolist())
cross_lang = st.checkbox("Only show recommendations in OTHER languages", value=False)
top_n = st.slider("How many recommendations?", 3, 10, 5)

if st.button("Recommend"):
    idx = df.index[df["title"] == song_choice][0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    st.subheader(f"Songs similar to '{song_choice}':")
    count = 0
    for i, score in scores:
        if i == idx:
            continue
        if cross_lang and df.loc[i, "language"] == df.loc[idx, "language"]:
            continue
        st.write(f"**{df.loc[i,'title']}** — {df.loc[i,'artist']} ({df.loc[i,'language']}) · similarity {score:.2f}")
        count += 1
        if count == top_n:
            break

st.caption("Built with Python, pandas, scikit-learn (cosine similarity) — Streamlit for the UI.")
