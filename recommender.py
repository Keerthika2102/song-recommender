import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# Curated multilingual song dataset
# (title, artist, language, genre, mood, tempo_bpm, energy, danceability)
# tempo/energy/danceability are approximate illustrative values (0-1 scale for energy/danceability)
data = [
# ---- English ----
("Shape of You","Ed Sheeran","English","Pop","Happy",96,0.65,0.83),
("Blinding Lights","The Weeknd","English","Pop","Energetic",171,0.8,0.51),
("Someone Like You","Adele","English","Ballad","Sad",67,0.3,0.35),
("Uptown Funk","Bruno Mars","English","Funk","Energetic",115,0.85,0.86),
("Bohemian Rhapsody","Queen","English","Rock","Energetic",72,0.6,0.4),
("Rolling in the Deep","Adele","English","Pop","Energetic",105,0.7,0.5),
("Levitating","Dua Lipa","English","Pop","Happy",103,0.78,0.85),
("Stay","Justin Bieber, The Kid Laroi","English","Pop","Happy",169,0.6,0.6),
("Counting Stars","OneRepublic","English","Pop Rock","Energetic",122,0.7,0.6),
("Perfect","Ed Sheeran","English","Ballad","Romantic",95,0.3,0.4),
("Happy","Pharrell Williams","English","Pop","Happy",160,0.85,0.8),
("Sweet Child O Mine","Guns N Roses","English","Rock","Energetic",125,0.85,0.45),
("Lose Yourself","Eminem","English","Hip-Hop","Energetic",86,0.8,0.55),
("HUMBLE","Kendrick Lamar","English","Hip-Hop","Energetic",150,0.75,0.7),
("Someone You Loved","Lewis Capaldi","English","Ballad","Sad",110,0.3,0.4),
("Stairway to Heaven","Led Zeppelin","English","Rock","Chill",82,0.4,0.3),
("Despacito","Luis Fonsi","English","Latin Pop","Happy",89,0.7,0.85),
("Closer","The Chainsmokers","English","EDM","Happy",95,0.6,0.65),
("Wake Me Up","Avicii","English","EDM","Energetic",124,0.8,0.7),
("All of Me","John Legend","English","Ballad","Romantic",63,0.25,0.4),
# ---- Hindi ----
("Kesariya","Arijit Singh","Hindi","Romantic","Romantic",90,0.4,0.5),
("Tum Hi Ho","Arijit Singh","Hindi","Romantic","Sad",75,0.3,0.4),
("Channa Mereya","Arijit Singh","Hindi","Romantic","Sad",80,0.3,0.4),
("Kal Ho Naa Ho","Sonu Nigam","Hindi","Melody","Sad",70,0.3,0.35),
("Malang","Ved Sharma","Hindi","Romantic","Romantic",95,0.45,0.5),
("Lungi Dance","Yo Yo Honey Singh","Hindi","Dance","Energetic",128,0.85,0.9),
("Kala Chashma","Badshah","Hindi","Dance","Happy",130,0.85,0.9),
("Ghungroo","Arijit Singh, Shilpa Rao","Hindi","Dance","Energetic",125,0.8,0.85),
("London Thumakda","Labh Janjua","Hindi","Dance","Happy",132,0.8,0.88),
("Tujhe Dekha To","Lata, Kumar Sanu","Hindi","Romantic","Romantic",85,0.35,0.45),
("Apna Time Aayega","Ranveer Singh, DIVINE","Hindi","Hip-Hop","Energetic",95,0.8,0.7),
("Zinda","Siddharth Mahadevan","Hindi","Rock","Energetic",140,0.85,0.5),
("Ilahi","Arijit Singh","Hindi","Pop","Happy",118,0.6,0.6),
("Gerua","Arijit Singh, Antara Mitra","Hindi","Romantic","Romantic",80,0.35,0.4),
("Senorita","Farhan Akhtar, Shankar Mahadevan","Hindi","Pop","Happy",120,0.65,0.7),
("Dil Diyan Gallan","Atif Aslam","Hindi","Romantic","Romantic",78,0.3,0.4),
("Nashe Si Chadh Gayi","Arijit Singh","Hindi","Romantic","Chill",90,0.35,0.45),
("Badtameez Dil","Benny Dayal","Hindi","Dance","Happy",125,0.78,0.85),
("Sooraj Dooba Hain","Arijit Singh, Antara Mitra","Hindi","Dance","Energetic",128,0.8,0.85),
("Tera Yaar Hoon Main","Arijit Singh","Hindi","Friendship","Sad",90,0.35,0.4),
# ---- Tamil ----
("Rowdy Baby","Dhanush, Dhee","Tamil","Mass","Happy",128,0.85,0.9),
("Vaathi Coming","Anirudh Ravichander","Tamil","Mass","Energetic",135,0.9,0.85),
("Why This Kolaveri Di","Dhanush","Tamil","Pop","Happy",100,0.6,0.7),
("Arabic Kuthu","Anirudh Ravichander","Tamil","Mass","Energetic",130,0.85,0.9),
("Master The Blaster","Anirudh Ravichander","Tamil","Mass","Energetic",132,0.85,0.88),
("Aaromale","Vijay Yesudas, Alka Yagnik","Tamil","Melody","Romantic",70,0.3,0.4),
("Munbe Vaa","Shreya Ghoshal, Naresh Iyer","Tamil","Melody","Romantic",75,0.3,0.4),
("Kannamoochi Yenada","Sid Sriram","Tamil","Melody","Romantic",80,0.35,0.45),
("Mersal Arasan","Anirudh Ravichander","Tamil","Mass","Energetic",140,0.9,0.85),
("Vaa Vaathi","Anirudh Ravichander","Tamil","Mass","Happy",125,0.8,0.85),
("Enjoy Enjaami","Dhee, Arivu","Tamil","Folk","Energetic",105,0.7,0.75),
("Nenjukku Needhi","Anthony Daasan","Tamil","Pop","Happy",110,0.6,0.7),
("Surviva","Sid Sriram","Tamil","Pop","Romantic",95,0.5,0.55),
("Po Nee Po","Hariharan, Sadhana Sargam","Tamil","Melody","Sad",72,0.3,0.35),
("Megham Karukatha","Sid Sriram","Tamil","Melody","Romantic",78,0.3,0.4),
("Marana Mass","Anirudh Ravichander","Tamil","Mass","Energetic",138,0.88,0.85),
("Naa Ready","Anirudh Ravichander","Tamil","Mass","Energetic",136,0.87,0.85),
("Sago Sago","Anirudh Ravichander","Tamil","Mass","Happy",128,0.8,0.85),
("Yaarukkagathaan","Anirudh Ravichander","Tamil","Pop","Happy",112,0.65,0.7),
("Vinveli Vellila","K.S Chithra","Tamil","Melody","Chill",68,0.25,0.3),
# ---- Malayalam ----
("Jimikki Kammal","Vineeth Sreenivasan","Malayalam","Pop","Happy",115,0.7,0.8),
("Aaromalanu","Vineeth Sreenivasan","Malayalam","Melody","Romantic",75,0.3,0.4),
("Entammede Jimikki","Various","Malayalam","Pop","Happy",118,0.7,0.78),
("Mukundamukunda","Vineeth Sreenivasan","Malayalam","Dance","Energetic",125,0.8,0.85),
("Premam Title Track","Rajesh Murugesan","Malayalam","Romantic","Romantic",80,0.35,0.45),
("Malare","Vijay Yesudas","Malayalam","Melody","Romantic",70,0.3,0.35),
("Kudukku Pira","Sooraj Santhosh","Malayalam","Dance","Happy",120,0.75,0.8),
("Entha Mahaanagaram","Vineeth Sreenivasan","Malayalam","Pop","Happy",110,0.65,0.7),
("Aathma Raagam","K.S Harisankar","Malayalam","Melody","Sad",65,0.25,0.3),
("Aaro Nee Aaro","Sushin Shyam","Malayalam","Melody","Sad",68,0.28,0.32),
("Jeevamshamayi","Sid Sriram","Malayalam","Romantic","Romantic",78,0.32,0.4),
("Kalakkatha","Various","Malayalam","Dance","Energetic",128,0.8,0.85),
("Nenjodu Cherthu","Vineeth Sreenivasan","Malayalam","Romantic","Romantic",82,0.35,0.42),
("Ayudha Pooja","Sushin Shyam","Malayalam","Mass","Energetic",135,0.85,0.8),
("Manju Peyyunnu","Vineeth Sreenivasan","Malayalam","Melody","Chill",72,0.28,0.35),
("Uyiril Thodum","Vineeth Sreenivasan","Malayalam","Romantic","Romantic",76,0.3,0.4),
("Pularve","Vineeth Sreenivasan","Malayalam","Melody","Chill",70,0.28,0.32),
("Kuttanadan Punjayile","Various","Malayalam","Folk","Happy",100,0.6,0.75),
("Karutha Penne","Vineeth Sreenivasan","Malayalam","Melody","Romantic",74,0.3,0.38),
("Aaradi Pole","Sushin Shyam","Malayalam","Romantic","Romantic",79,0.33,0.4),
]

df = pd.DataFrame(data, columns=["title","artist","language","genre","mood","tempo","energy","danceability"])
print("Total songs:", len(df))
print(df["language"].value_counts())

# ---- Build feature vectors ----
# One-hot encode genre + mood (captures "style"), keep language separate so we can show cross-language matches
genre_dummies = pd.get_dummies(df["genre"], prefix="genre")
mood_dummies = pd.get_dummies(df["mood"], prefix="mood")

# Scale numeric audio features
scaler = MinMaxScaler()
numeric_scaled = pd.DataFrame(
    scaler.fit_transform(df[["tempo","energy","danceability"]]),
    columns=["tempo_s","energy_s","dance_s"]
)

features = pd.concat([genre_dummies, mood_dummies, numeric_scaled], axis=1)
sim_matrix = cosine_similarity(features)

def recommend(song_title, top_n=5, cross_language_only=False):
    idx = df.index[df["title"].str.lower() == song_title.lower()]
    if len(idx) == 0:
        return f"Song '{song_title}' not found."
    idx = idx[0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    results = []
    for i, score in scores:
        if i == idx:
            continue
        if cross_language_only and df.loc[i,"language"] == df.loc[idx,"language"]:
            continue
        results.append((df.loc[i,"title"], df.loc[i,"artist"], df.loc[i,"language"], round(score,3)))
        if len(results) == top_n:
            break
    return results

# ---- Demo recommendations ----
print("\n=== Recommendations for 'Kesariya' (Hindi, Romantic) ===")
for r in recommend("Kesariya"):
    print(r)

print("\n=== Cross-language recs for 'Vaathi Coming' (Tamil, Mass/Energetic) ===")
for r in recommend("Vaathi Coming", cross_language_only=True):
    print(r)

print("\n=== Recommendations for 'Shape of You' (English, Pop/Happy) ===")
for r in recommend("Shape of You"):
    print(r)

df.to_csv("/home/claude/song_project/song_dataset.csv", index=False)
print("\nSaved dataset.")
