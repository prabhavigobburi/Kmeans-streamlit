import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="K-Means Clustering",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation using K-Means Clustering")

df = pd.read_csv("Mall_Customers.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Dataset Information")
st.write("Shape:", df.shape)

features = st.multiselect(
    "Select Features",
    df.columns.tolist(),
    default=["Annual Income (k$)", "Spending Score (1-100)"]
)

if len(features) >= 2:

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = st.slider("Number of Clusters", 2, 10, 5)

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)

    df["Cluster"] = clusters

    score = silhouette_score(X_scaled, clusters)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Clusters", k)

    with col2:
        st.metric("Silhouette Score", round(score, 3))

    st.subheader("Clustered Data")
    st.dataframe(df.head())

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        X.iloc[:, 0],
        X.iloc[:, 1],
        c=clusters,
        cmap="viridis"
    )

    centers = scaler.inverse_transform(
        model.cluster_centers_
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        s=250
    )

    ax.set_xlabel(features[0])
    ax.set_ylabel(features[1])
    ax.set_title("K-Means Clusters")

    st.pyplot(fig)

    csv = df.to_csv(index=False)

    st.download_button(
        "Download Results",
        csv,
        "kmeans_results.csv",
        "text/csv"
    )

    st.subheader("Interpretation")

    st.write("""
    K-Means partitions customers into groups based on similarity.
    Customers in the same cluster exhibit similar spending behavior and income patterns.
    """)

else:
    st.warning("Select at least two features.")