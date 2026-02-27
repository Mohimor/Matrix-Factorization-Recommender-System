

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple
from sklearn.cluster import KMeans
import seaborn as sns


sns.set_style("whitegrid", {'axes.grid': True, 'grid.linestyle': '--'})
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'serif'


# 1. Data Loading & Preparation

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads train/test data and movie titles."""
    if not os.path.exists("C:\\Users\\SSZ\\Desktop\\gabr project\\data.csv") or not os.path.exists("C:\\Users\\SSZ\\Desktop\\gabr project\\test.csv"):
        raise FileNotFoundError("Fatal Error: 'data.csv' or 'test.csv' not found.")
    
    train_df = pd.read_csv("C:\\Users\\SSZ\\Desktop\\gabr project\\data.csv")
    test_df = pd.read_csv("C:\\Users\\SSZ\\Desktop\\gabr project\\test.csv")
    item_titles = train_df[["item_id", "title"]].drop_duplicates().set_index("item_id")
    
    print(" Data loaded successfully.")
    return train_df, test_df, item_titles

def build_indexers(full_df: pd.DataFrame) -> Tuple[Dict, Dict, int, int]:
    
    users = sorted(full_df["user_id"].unique())
    items = sorted(full_df["item_id"].unique())
    user_map = {uid: i for i, uid in enumerate(users)}
    item_map = {iid: i for i, iid in enumerate(items)}
    return user_map, item_map, len(users), len(items)

#  2. Core SVD Logic 

def fit_biases(df: pd.DataFrame, user_map: Dict, item_map: Dict, n_users: int, n_items: int, reg: float = 10.0, n_iters: int = 10) -> Tuple[float, np.ndarray, np.ndarray]:
   
    mu = df["rating"].mean()
    bu = np.zeros(n_users, dtype=float)
    bi = np.zeros(n_items, dtype=float)

    u_idx = df['user_id'].map(user_map).values
    i_idx = df['item_id'].map(item_map).values
    ratings = df['rating'].values

    for _ in range(n_iters):
        # Update item biases
        for i in range(n_items):
            # Find all ratings for item i
            item_ratings_indices = np.where(i_idx == i)[0]
            if len(item_ratings_indices) > 0:
                user_indices = u_idx[item_ratings_indices]
                residuals = ratings[item_ratings_indices] - mu - bu[user_indices]
                bi[i] = np.sum(residuals) / (len(item_ratings_indices) + reg)
        
        # Update user biases
        for u in range(n_users):
            # Find all ratings from user u
            user_ratings_indices = np.where(u_idx == u)[0]
            if len(user_ratings_indices) > 0:
                item_indices = i_idx[user_ratings_indices]
                residuals = ratings[user_ratings_indices] - mu - bi[item_indices]
                bu[u] = np.sum(residuals) / (len(user_ratings_indices) + reg)
                
    return mu, bu, bi

def build_centered_matrix(df: pd.DataFrame, user_map: Dict, item_map: Dict, n_users: int, n_items: int, mu: float, bu: np.ndarray, bi: np.ndarray) -> np.ndarray:
   
    M = np.zeros((n_users, n_items), dtype=float)
    for row in df.itertuples():
        u, i = user_map[row.user_id], item_map[row.item_id]
        M[u, i] = row.rating - (mu + bu[u] + bi[i])
    return M

def truncated_svd_manual(M: np.ndarray, k: int, n_iter: int = 20, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    m, n = M.shape
    U = np.zeros((m, k))
    S = np.zeros(k)
    Vt = np.zeros((k, n))
    A = M.copy()

    for j in range(k):
        v = np.random.randn(n)
        v /= np.linalg.norm(v)
        
        for _ in range(n_iter):
            v_new = A.T @ (A @ v)
            norm = np.linalg.norm(v_new)
            if norm < tol: break
            v_new /= norm
            
            if np.abs(np.dot(v, v_new)) > 1 - tol:
                v = v_new
                break
            v = v_new
        
        # Calculate u and sigma
        u = A @ v
        sigma = np.linalg.norm(u)
        if sigma < tol: break
        u /= sigma
        
        
        U[:, j] = u
        S[j] = sigma
        Vt[j, :] = v
        
        A -= sigma * np.outer(u, v)
        
    return U, S, Vt

def predict_ratings(df: pd.DataFrame, user_map: Dict, item_map: Dict, mu: float, bu: np.ndarray, bi: np.ndarray, U: np.ndarray, S: np.ndarray, Vt: np.ndarray) -> np.ndarray:
   
    R_hat_residuals = U @ np.diag(S) @ Vt
    
    preds = np.full(len(df), mu)
    for i, row in enumerate(df.itertuples()):
        u_idx, i_idx = user_map.get(row.user_id), item_map.get(row.item_id)
        
        
        if u_idx is not None and i_idx is not None:
            preds[i] = mu + bu[u_idx] + bi[i_idx] + R_hat_residuals[u_idx, i_idx]
        elif u_idx is not None:
            preds[i] = mu + bu[u_idx]
        elif i_idx is not None:
            preds[i] = mu + bi[i_idx]
            
    return np.clip(preds, 1, 5) 

# 3. Evaluation and Bonus Analysis 

def calculate_rmse(y_true, y_pred) -> float:
    
    return np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred))**2))

def analyze_and_visualize(S: np.ndarray, U: np.ndarray, Vt: np.ndarray, item_map: Dict, item_titles: pd.DataFrame):
    
    
    energy = S**2
    total_energy = np.sum(energy)
    explained_variance = energy / total_energy
    cumulative_variance = np.cumsum(explained_variance)
    
    
    
    print("\n--- Interpreting Top 3 Latent Factors ---")
    inv_item_map = {v: k for k, v in item_map.items()}
    item_factors = Vt.T  

    for i in range(min(3, S.shape[0])):
        print(f"\n- Factor {i+1} Analysis -")
        
        sorted_indices = np.argsort(item_factors[:, i])
        
        # Bottom 5 (most negative)
        bottom_5_ids = [inv_item_map[j] for j in sorted_indices[:5]]
        print("  Bottom 5 Items (e.g., potentially 'serious' or 'drama'):")
        print(f"    {item_titles.loc[bottom_5_ids]['title'].values}")
        
        # Top 5 (most positive)
        top_5_ids = [inv_item_map[j] for j in sorted_indices[-5:]]
        print("  Top 5 Items (e.g., potentially 'action' or 'comedy'):")
        print(f"    {item_titles.loc[top_5_ids]['title'].values}")
        
    plt.figure()
    plt.plot(range(1, len(S) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.title('Cumulative Variance Explained by SVD Components', fontsize=16, fontweight='bold')
    plt.xlabel('Number of Components (k)', fontsize=12)
    plt.ylabel('Cumulative Variance Explained', fontsize=12)
    plt.grid(True)
    plt.savefig("variance_explained_final.png", dpi=150, bbox_inches='tight')
    plt.tight_layout()
    plt.show()        
    plt.close()

    
    user_factors = U
    n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    user_clusters = kmeans.fit_predict(user_factors)
    



if __name__ == "__main__":
    train_df, test_df, item_titles = load_data()
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    user_map, item_map, n_users, n_items = build_indexers(full_df)

   
    K_RANK = 12  
    
    
    mu, bu, bi = fit_biases(train_df, user_map, item_map, n_users, n_items)
    print("  Biases calculated.")
    
    
    M_centered = build_centered_matrix(train_df, user_map, item_map, n_users, n_items, mu, bu, bi)
    
    U, S, Vt = truncated_svd_manual(M_centered, k=K_RANK)
    print(f"  Manual SVD complete with k={K_RANK}.")
    
    
    final_predictions = predict_ratings(test_df, user_map, item_map, mu, bu, bi, U, S, Vt)
    rmse = calculate_rmse(test_df["rating"].values, final_predictions)
    
    print(f" Final Test RMSE: {rmse:.4f}")
    
    
    analyze_and_visualize(S, U, Vt.T, item_map, item_titles)