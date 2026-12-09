import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("customer_clustering_data.csv")

features = ["Annual_Income", "Spending_Score"]
X = data[features]

# Scale selected features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means model using selected K = 3
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

data["Cluster"] = kmeans.fit_predict(X_scaled)

# Display first customers
print("First ten customers with cluster labels:")
print(data.head(10))

# Cluster count and percentage
cluster_summary = data.groupby("Cluster").agg(
    Customer_Count=("Customer_ID", "count"),
    Percentage=("Customer_ID", lambda x: round(len(x) / len(data) * 100, 2)),
    Average_Age=("Age", "mean"),
    Average_Income=("Annual_Income", "mean"),
    Average_Spending=("Spending_Score", "mean")
).round(2)

print("\nCluster profile table:")
print(cluster_summary)

# Save labelled dataset and profile
data.to_csv("customer_segmentation_labeled.csv", index=False)
cluster_summary.to_csv("cluster_profile_summary.csv")

print("\nSaved files:")
print("- customer_segmentation_labeled.csv")
print("- cluster_profile_summary.csv")

# Scatter plot
plt.figure(figsize=(8, 6))

for cluster in sorted(data["Cluster"].unique()):
    cluster_data = data[data["Cluster"] == cluster]

    plt.scatter(
        cluster_data["Annual_Income"],
        cluster_data["Spending_Score"],
        label=f"Cluster {cluster}",
        alpha=0.7
    )

# Convert centroids back to original scale
centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    marker="X",
    s=250,
    color="black",
    label="Centroids"
)

plt.title("Customer Segmentation by Income and Spending")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("customer_clusters_scatter.png")
plt.show()

# Average income chart
cluster_summary["Average_Income"].plot(
    kind="bar",
    figsize=(8, 5),
    color="steelblue"
)

plt.title("Average Annual Income by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Annual Income")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("average_income_by_cluster.png")
plt.show()

# Average spending chart
cluster_summary["Average_Spending"].plot(
    kind="bar",
    figsize=(8, 5),
    color="darkorange"
)

plt.title("Average Spending Score by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Spending Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("average_spending_by_cluster.png")
plt.show()

# Business insights
print("\nBusiness insights and recommendations:")

for cluster, row in cluster_summary.iterrows():
    income = row["Average_Income"]
    spending = row["Average_Spending"]

    if income >= data["Annual_Income"].median() and spending >= data["Spending_Score"].median():
        profile = "High-income, high-spending customers"
        actions = [
            "Offer loyalty rewards and premium products.",
            "Provide exclusive membership benefits."
        ]

    elif income >= data["Annual_Income"].median() and spending < data["Spending_Score"].median():
        profile = "High-income, low-spending customers"
        actions = [
            "Use personalised promotions to increase engagement.",
            "Investigate reasons for low spending."
        ]

    elif income < data["Annual_Income"].median() and spending >= data["Spending_Score"].median():
        profile = "Low-income, high-spending customers"
        actions = [
            "Offer affordable products and discount bundles.",
            "Promote suitable payment or instalment options."
        ]

    else:
        profile = "Low-income, low-spending customers"
        actions = [
            "Use low-cost marketing campaigns.",
            "Offer basic products and entry-level discounts."
        ]

    print(f"\nCluster {cluster}: {profile}")
    print("Action 1:", actions[0])
    print("Action 2:", actions[1])

print("\nLimitation:")
print(
    "The clusters depend on the selected features and K value. "
    "They show customer patterns, but they do not prove the reasons behind customer behaviour."
)