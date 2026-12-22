"""Movie Grouping GUI - Streamlit
Run:  streamlit run app.py     (keep netflix_movies_MLproject.csv in the same folder)
Uses the winning model (K-Means, k=7) with the same preprocessing as the notebooks."""
import glob, os
import numpy as np, pandas as pd, streamlit as st
from collections import Counter
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, RobustScaler, normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
_found = (glob.glob(os.path.join(HERE, "*netflix*.csv")) or glob.glob(os.path.join(HERE, "*.csv")))
CSV = _found[0] if _found else None
RATING_MAP = {"TV-Y":"Kids","TV-Y7":"Kids","TV-Y7-FV":"Kids","TV-G":"Kids","G":"Kids","PG":"Family","TV-PG":"Family",
              "PG-13":"Teen","TV-14":"Teen","R":"Adult","TV-MA":"Adult","NC-17":"Adult"}
RATING_GROUPS = ["Adult", "Family", "Kids", "NR", "Teen"]          # alphabetical, same as get_dummies
NUM_COLS = ["duration_min", "release_year", "year_added"]
split_list = lambda s: [x.strip() for x in s.split(",") if x.strip()]

@st.cache_resource(show_spinner="Training the model (first run only)...")
def build():
    df = pd.read_csv(CSV)
    sh = df["rating"].astype(str).str.contains("min", na=False)
    df.loc[sh, "duration"] = df.loc[sh, "rating"]; df.loc[sh, "rating"] = np.nan
    df = df.drop_duplicates(subset=["title", "release_year", "description"]).reset_index(drop=True)
    df["rating"] = df["rating"].fillna("NR")
    df["duration_min"] = df["duration"].str.extract(r"(\d+)")[0].astype(float)
    df["duration_min"] = df["duration_min"].fillna(df["duration_min"].median())
    df["year_added"] = pd.to_datetime(df["date_added"], unit="D", origin="1899-12-30").dt.year
    for c in ["duration_min", "release_year"]:
        q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
        df[c] = df[c].clip(q1 - 1.5 * i, q3 + 1.5 * i)
    df["rating_group"] = df["rating"].map(RATING_MAP).fillna("NR")
    g = df["listed_in"].map(split_list); cnt = Counter(x for l in g for x in l)
    rare = {k for k, v in cnt.items() if v < 100}
    df["genres"] = g.map(lambda l: sorted({("Other Genre" if x in rare else x) for x in l}))

    tfidf = TfidfVectorizer(max_features=2000, stop_words="english", min_df=3)
    mlb = MultiLabelBinarizer(); scaler = RobustScaler(); svd = TruncatedSVD(50, random_state=42)
    def stack(text, genre, rating, num):
        return sparse.hstack([text * 1.0, sparse.csr_matrix(genre) * 1.0,
                              sparse.csr_matrix(rating) * 0.5, sparse.csr_matrix(num) * 0.3]).tocsr()
    rating = pd.get_dummies(df["rating_group"], dtype=int).reindex(columns=RATING_GROUPS, fill_value=0).values
    M = stack(tfidf.fit_transform(df["description"]), mlb.fit_transform(df["genres"]), rating,
              scaler.fit_transform(df[NUM_COLS]))
    X = normalize(svd.fit_transform(M))
    km = KMeans(n_clusters=7, init="k-means++", n_init=10, random_state=42).fit(X)
    df["cluster"] = km.labels_
    names = {}
    for c in range(7):
        s = df[df.cluster == c]
        tg = pd.Series([x for l in s.genres for x in l]).value_counts().head(2).index.tolist()
        names[c] = f"{' / '.join(tg)} ({s.rating_group.mode()[0]}, ~{int(s.duration_min.median())} min)"
    return dict(df=df, X=X, km=km, tfidf=tfidf, mlb=mlb, scaler=scaler, svd=svd, stack=stack, names=names)

def predict(m, desc, genres, rating_group, duration, year, year_added):
    row = pd.DataFrame([[duration, year, year_added]], columns=NUM_COLS)
    gl = [g for g in genres if g in m["mlb"].classes_]
    rating = np.array([[int(r == rating_group) for r in RATING_GROUPS]])
    M = m["stack"](m["tfidf"].transform([desc]), m["mlb"].transform([gl]), rating, m["scaler"].transform(row))
    v = normalize(m["svd"].transform(M))
    return int(m["km"].predict(v)[0]), v

if __name__ == "__main__" or True:
    st.set_page_config(page_title="Movie Grouping", page_icon="🎬", layout="wide")
    st.title("🎬 Netflix Movie Grouping (K-Means)")
    st.caption("Enter a movie's details and see which cluster it belongs to and its most similar movies.")
    if CSV is None:
        st.error("CSV file not found. Put netflix_movies_MLproject.csv in the same folder as app.py: " + HERE)
        st.stop()
    m = build(); df = m["df"]

    c1, c2 = st.columns([2, 1])
    with c1:
        desc = st.text_area("Plot description", "A young detective races against time to stop a serial killer terrorizing the city.", height=120)
        genres = st.multiselect("Genres", list(m["mlb"].classes_), default=["Thrillers"] if "Thrillers" in m["mlb"].classes_ else [])
    with c2:
        rating = st.selectbox("Audience rating", RATING_GROUPS, index=RATING_GROUPS.index("Adult"))
        duration = st.slider("Duration (min)", 40, 154, 100)
        year = st.slider("Release year", 2003, 2021, 2019)
        year_added = st.slider("Year added to Netflix", 2008, 2021, 2020)

    if st.button("Predict cluster", type="primary"):
        if not desc.strip():
            st.warning("Please write a description.")
        else:
            c, v = predict(m, desc, genres, rating, duration, year, year_added)
            st.success(f"Cluster {c}: {m['names'][c]}")
            sims = m["X"] @ v.ravel()
            top = np.argsort(-sims)[:5]
            st.subheader("5 most similar movies")
            st.dataframe(pd.DataFrame({"Title": df.title.iloc[top].values,
                                       "Genres": df.genres.iloc[top].map(", ".join).values,
                                       "Year": df.release_year.iloc[top].astype(int).values,
                                       "Similarity": sims[top].round(3)}), hide_index=True, width="stretch")
    with st.expander("About the clusters"):
        sizes = df.cluster.value_counts().sort_index()
        st.table(pd.DataFrame({"Cluster": sizes.index, "Name": [m["names"][i] for i in sizes.index], "Movies": sizes.values}))
