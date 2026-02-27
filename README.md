# 🎬 Matrix Factorization Recommender System (SVD)

**Linear Algebra in Data Science Course Project**  
**Shahid Beheshti University – Spring 1404 (2025)**  
**Instructor: Dr. [Instructor's Name]**

---

## 📌 Overview

This project implements a **movie recommendation system** using **matrix factorization techniques** from linear algebra. The core idea is to decompose the user-item rating matrix into lower-dimensional latent factors that represent underlying characteristics of users and movies.

The implementation uses **Singular Value Decomposition (SVD)** to predict missing ratings and provide personalized recommendations.

---

## ✨ Key Features

- ✅ **Full SVD implementation from scratch** (no external libraries for decomposition)
- ✅ **Bias modeling** (global mean, user bias, item bias)
- ✅ **Centered matrix construction** (ratings adjusted for biases)
- ✅ **Truncated SVD** with power iteration method
- ✅ **RMSE evaluation** on test data
- ✅ **Latent factor interpretation** (identifying movie genres/themes)
- ✅ **Variance analysis** (explained variance by components)
- ✅ **User clustering** using k-means on latent factors
- ✅ **Visualization** of cumulative variance

---

## 🧠 Mathematical Foundation

### 1. Problem Formulation

Given a user-item rating matrix **R** of size `(n_users × n_items)` with many missing entries, we want to find two low-rank matrices **U** and **V** such that:
R ≈ U · Σ · Vᵀ

Where:
- **U**: User latent factor matrix (n_users × k)
- **Σ**: Diagonal matrix of singular values (k × k)
- **Vᵀ**: Item latent factor matrix (k × n_items)
- **k**: Number of latent factors (rank of approximation)

### 2. Bias Modeling

Before factorization, we model three types of biases:

| Bias | Symbol | Description |
| :--- | :--- | :--- |
| Global Mean | `μ` | Average rating across all users and items |
| User Bias | `bᵤ` | How much user u deviates from global average |
| Item Bias | `bᵢ` | How much item i deviates from global average |

The centered rating matrix is:R_centered[u,i] = R[u,i] - (μ + bᵤ + bᵢ)

### 3. Prediction Formula

The predicted rating for user u and item i is:
r̂ᵤᵢ = μ + bᵤ + bᵢ + (U · Σ · Vᵀ)[u,i]

---

## 🔧 Implementation Details

### 1. Bias Calculation

```python
def fit_biases(df, user_map, item_map, n_users, n_items, reg=10.0, n_iters=10):
    mu = df["rating"].mean()
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    
    for _ in range(n_iters):
        # Update item biases
        for i in range(n_items):
            item_ratings_indices = np.where(i_idx == i)[0]
            if len(item_ratings_indices) > 0:
                user_indices = u_idx[item_ratings_indices]
                residuals = ratings[item_ratings_indices] - mu - bu[user_indices]
                bi[i] = np.sum(residuals) / (len(item_ratings_indices) + reg)
        
        # Update user biases
        for u in range(n_users):
            user_ratings_indices = np.where(u_idx == u)[0]
            if len(user_ratings_indices) > 0:
                item_indices = i_idx[user_ratings_indices]
                residuals = ratings[user_ratings_indices] - mu - bi[item_indices]
                bu[u] = np.sum(residuals) / (len(user_ratings_indices) + reg)
    
    return mu, bu, bi
def truncated_svd_manual(M, k, n_iter=20, tol=1e-6):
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
        
        u = A @ v
        sigma = np.linalg.norm(u)
        u /= sigma
        
        U[:, j] = u
        S[j] = sigma
        Vt[j, :] = v
        
        A -= sigma * np.outer(u, v)
    
    return U, S, Vt
