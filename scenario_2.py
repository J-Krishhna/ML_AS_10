# =========================
# 1. Import Libraries
# =========================
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# =========================
# 2. Load Dataset
# =========================
ratings = pd.read_csv("ratings.csv")

print("Dataset Shape:", ratings.shape)
print("\nSample Data:\n", ratings.head())

# =========================
# 3. Create User-Item Matrix
# =========================
ratings = ratings[['userId', 'movieId', 'rating']]

user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating')

print("\nUnique Users:", ratings['userId'].nunique())
print("Unique Movies:", ratings['movieId'].nunique())
print("\nUser-Item Matrix Shape:", user_item_matrix.shape)

# =========================
# 4. Handle Missing Values
# =========================
matrix_filled = user_item_matrix.fillna(0)

sparsity = 1.0 - np.count_nonzero(matrix_filled.values) / matrix_filled.size
print("\nMatrix Sparsity:", round(sparsity, 4))

# =========================
# 5. Apply NMF Model
# =========================
k_values = [10, 20, 50]

results = []

for k in k_values:
    print(f"\n===== Using k = {k} latent factors =====")
    
    nmf_model = NMF(n_components=k, init='random', random_state=42, max_iter=200)
    
    # =========================
    # 6. Factorization
    # =========================
    W = nmf_model.fit_transform(matrix_filled)   # User-feature
    H = nmf_model.components_                    # Item-feature


    
    # =========================
    # 7. Reconstruction
    # =========================
    reconstructed = np.dot(W, H)

    
    pred_df = pd.DataFrame(reconstructed, 
                           index=user_item_matrix.index,
                           columns=user_item_matrix.columns)
    
    # =========================
    # 8. RMSE Calculation
    # =========================
    actual = user_item_matrix.values[user_item_matrix.notna()]
    predicted = pred_df.values[user_item_matrix.notna()]
    
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    print("RMSE:", rmse)
    
    # =========================
    # Precision@K and Recall@K
    # =========================
    def precision_recall_at_k(user_id, k_recs=5, threshold=3.5):
        user_actual = user_item_matrix.loc[user_id]
        user_pred = pred_df.loc[user_id]
        
        relevant = user_actual[user_actual >= threshold].index
        recommended = user_pred.sort_values(ascending=False).head(k_recs).index
        
        true_positive = len(set(recommended) & set(relevant))
        
        precision = true_positive / k_recs
        recall = true_positive / len(relevant) if len(relevant) > 0 else 0
        
        return precision, recall
    
    precisions = []
    recalls = []
    
    for user in user_item_matrix.index[:50]:  # sample users
        p, r = precision_recall_at_k(user)
        precisions.append(p)
        recalls.append(r)
    
    avg_precision = np.mean(precisions)
    avg_recall = np.mean(recalls)
    
    print("Precision@5:", round(avg_precision, 4))
    print("Recall@5:", round(avg_recall, 4))
    
    results.append((k, rmse, avg_precision, avg_recall, pred_df))

# =========================
# 9. Top-N Recommendations
# =========================
def recommend_movies(user_id, pred_df, n=5):
    user_row = pred_df.loc[user_id]
    already_rated = user_item_matrix.loc[user_id].dropna().index
    
    recs = user_row.drop(already_rated).sort_values(ascending=False).head(n)
    return recs

best_model = results[-1][4]  # use highest k

# =========================
# Before vs After Sparsity (Best Model)
# =========================
original_nonzero = np.count_nonzero(user_item_matrix.fillna(0).values)
reconstructed_nonzero = np.count_nonzero(best_model.values)

print("\nNon-zero values BEFORE NMF:", original_nonzero)
print("Non-zero values AFTER NMF:", reconstructed_nonzero)


# =========================
# Original vs Reconstructed (Sample)
# =========================
print("\n===== ORIGINAL MATRIX (Sample) =====")
print(user_item_matrix.iloc[:5, :5])

print("\n===== RECONSTRUCTED MATRIX (Sample) =====")
print(best_model.iloc[:5, :5])

# =========================
# Latent Feature Visualization (Best k)
# =========================

# Recompute W for best k (since you didn't store it)
nmf_best = NMF(n_components=50, init='random', random_state=42, max_iter=200)
W_best = nmf_best.fit_transform(matrix_filled)

plt.figure()
plt.scatter(W_best[:, 0], W_best[:, 1], alpha=0.5)

plt.title("User Latent Features (k=50)")
plt.xlabel("Latent Feature 1")
plt.ylabel("Latent Feature 2")

plt.show()

# =========================
# Reconstruction Comparison
# =========================
actual_vals = []
pred_vals = []

rows, cols = np.where(~np.isnan(user_item_matrix.values))

for i in range(200):
    r = rows[i]
    c = cols[i]
    
    actual_vals.append(user_item_matrix.values[r, c])
    pred_vals.append(best_model.values[r, c])

plt.figure()
plt.scatter(actual_vals, pred_vals, alpha=0.5)

plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")
plt.title("Actual vs Predicted Ratings")

plt.plot([0, 5], [0, 5])  # ideal line
plt.show()

print("\n===== Top Recommendations for User 1 =====")
print(recommend_movies(1, best_model, 5))

# =========================
# 10. Performance Table
# =========================
print("\n===== Performance Table =====")
for k, rmse, p, r, _ in results:
    print(f"k = {k} | RMSE = {rmse:.4f} | Precision@5 = {p:.4f} | Recall@5 = {r:.4f}")

# =========================
# 11. Predicted vs Actual
# =========================
print("\n===== Predicted vs Actual Ratings (Sample) =====")

rows, cols = np.where(~np.isnan(user_item_matrix.values))

for i in range(10):
    r = rows[i]
    c = cols[i]
    
    actual_val = user_item_matrix.values[r, c]
    predicted_val = best_model.values[r, c]
    
    print(f"User {user_item_matrix.index[r]}, Movie {user_item_matrix.columns[c]} -> Actual: {actual_val}, Predicted: {predicted_val:.2f}")

# =========================
# Dimensionality Reduction Details
# =========================
print("\n===== DIMENSIONALITY REDUCTION =====")
print("Original matrix:", matrix_filled.shape)

# Recreate W and H for best k (50)
nmf_best = NMF(n_components=50, init='random', random_state=42, max_iter=200)
W_best = nmf_best.fit_transform(matrix_filled)
H_best = nmf_best.components_

print("User-feature matrix W:", W_best.shape)
print("Item-feature matrix H:", H_best.shape)

print("Reconstructed matrix:", best_model.shape)

# =========================
# 13. Visualization
# =========================

# RMSE vs k
k_list = [x[0] for x in results]
rmse_list = [x[1] for x in results]

plt.figure()
plt.plot(k_list, rmse_list, marker='o')
plt.title("RMSE vs Latent Factors (NMF)")
plt.xlabel("k")
plt.ylabel("RMSE")
plt.show()

# Recommendation scores (User 1)
recs = recommend_movies(1, best_model, 5)

# =========================
# Recommendation Ranking Chart
# =========================
recs = recommend_movies(1, best_model, 5)

plt.figure()

sorted_recs = recs.sort_values()

plt.barh(range(len(sorted_recs)), sorted_recs.values)
plt.yticks(range(len(sorted_recs)), sorted_recs.index)

plt.xlabel("Predicted Rating")
plt.ylabel("Movie ID")
plt.title("Top 5 Recommendations for User 1")

plt.show()



