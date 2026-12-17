# Part C1 Report — Customer Segmentation (`1,800` Customers)

## 1. Zero-Order Customer Handling & Input Data

- **Customers source:** `data/customers.csv` (**1,800** unique `customer_id`s)
- **Order history source:** Part A cleaned orders (`data/train_imputed.csv` + `data/test_imputed.csv` = **11,960** orders; `refund_issued` and `delivery_time_min` excluded)
- **Zero-order customers identified:** `[220]` (**1** customer out of 1,800 had 0 orders)
- **Explicit zero-order representation:** Left-joined aggregated orders onto all `1,800` customers, set `is_zero_order = 1`, and filled behavioral metrics (`total_orders=0`, `avg_order_value=0.0`, `total_spending=0.0`, `avg_delivery_distance=0.0`, `avg_items_per_order=0.0`, `cancellation_rate=0.0`) instead of silently dropping the customer.
- **Result for `customer_id = 220`:** Cluster `3` — **Occasional Reliable Customers** (`city=Mumbai`, `is_zero_order=1`).

## 2. K-Means Evaluation for `K = 2..7` (`random_state = 42`)

### Dunn Index Formula & Edge-Case Handling

$$\text{Dunn Index} = \frac{\min_{i \neq j} d_{\text{inter}}(C_i, C_j)}{\max_m \text{diam}(C_m)}$$

- **Inter-cluster distance:** Minimum pairwise Euclidean distance between standardized customer vectors across distinct clusters $C_i$ and $C_j$.
- **Intra-cluster diameter:** Maximum pairwise Euclidean distance between standardized points within cluster $C_m$.
- **Edge-case guards:** Clusters with fewer than 2 points contribute diameter `0.0`; if `len(clusters) < 2` or `max_intra_cluster_diam <= 1e-12`, Dunn Index returns `0.0` safely without division-by-zero.

| K | WCSS (Inertia) | Silhouette Score | Dunn Index | Min Inter-Cluster Dist | Max Intra-Cluster Diam |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 7,015.24 | 0.6296 | 0.0674 | 0.8957 | 13.2958 |
| 3 | 5,690.43 | 0.2763 | 0.0372 | 0.4946 | 13.2958 |
| 4 **(selected)** | 4,696.11 | 0.2753 | 0.0251 | 0.3340 | 13.2958 |
| 5 | 4,061.91 | 0.2797 | 0.0048 | 0.0634 | 13.2958 |
| 6 | 3,467.15 | 0.2836 | 0.0066 | 0.0634 | 9.6444 |
| 7 | 3,209.48 | 0.2820 | 0.0057 | 0.0532 | 9.2536 |

### Selection & Justification of `K = 4` (Multi-Metric + Business Rationale)

- **Why not `K = 2` despite highest Silhouette (`0.6296`) and Dunn (`0.0674`)?** `K = 2` merely separates the ~115 extreme-basket bulk buyers from the other 1,685 customers, leaving 93.6% of the user base undifferentiated.
- **Why `K = 4` over `K = 5..7`?** After `K = 4` (`WCSS = 4,696.11`, `Silhouette = 0.2753`, `Dunn = 0.0251`), **Dunn Index collapses more than 5x** at `K = 5` (`0.0048`), `K = 6` (`0.0066`), and `K = 7` (`0.0057`), showing that higher K splits create overlapping clusters with poor separation while delivering diminishing WCSS gains.
- **Business usefulness:** `K = 4` cleanly isolates Bulk VIPs, Frequent Loyalists, High-Cancellation At-Risk users, and Occasional Reliable customers.

## 3. Cluster Profiles & Business Interpretation (`K = 4`)

| Cluster | Segment Name | Customers | Avg Orders | Avg Order Value (INR) | Avg Total Spend (INR) | Avg Distance (km) | Avg Items | Cancel Rate |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **Frequent Loyal Customers** | 523 | 9.52 | 756.70 | 7,231.01 | 4.08 | 3.47 | 5.00% |
| 1 | **High-Cancellation / At-Risk** | 359 | 5.99 | 802.01 | 4,817.46 | 4.48 | 3.65 | 23.00% |
| 2 | **Bulk / High-Spend VIPs** | 112 | 7.27 | 5,162.69 | 32,584.90 | 4.30 | 8.23 | 7.00% |
| 3 | **Occasional Reliable Customers** | 806 | 4.98 | 756.23 | 3,758.27 | 4.00 | 3.49 | 0.00% |

### Simple Business Interpretation

- **Cluster 0 — Frequent Loyal Customers:** Highest order frequency (~9.5 orders) and strong cumulative spend with low cancellation risk. Ideal for subscription/membership upsells.
- **Cluster 1 — High-Cancellation / At-Risk:** Highest cancellation rate (~23%) and longest average delivery distance. Target with proactive ETA alerts, rider priority, and prepaid incentives.
- **Cluster 2 — Bulk / High-Spend VIPs:** Very high average order value, large basket sizes (~8+ items), and highest total spend. Prioritize white-glove delivery and VIP loyalty perks.
- **Cluster 3 — Occasional Reliable Customers:** Lower order frequency (~5 orders), standard basket sizes, and near-zero cancellations (also includes any dormant/zero-order accounts). Engage via targeted re-order promos.

## 4. PCA Visualization

- **Chart:** `reports/partC_customer_segmentation_pca.png` (and `reports/partC_customer_segmentation_metrics.png`)
- **Variance explained by first two principal components:** **PC1 = 44.39%**, **PC2 = 19.47%**, **Total = 63.86%**.

## 5. Saved Part C1 Outputs

- `data/partC_customer_segments.csv` (**1,800** unique customers)
- `experiments/partC_kmeans_metrics.csv` (`K = 2..7` metrics)
- `models/partC_customer_kmeans.joblib`
- `reports/partC_customer_segmentation_metrics.png`
- `reports/partC_customer_segmentation_pca.png`
- `reports/partC_customer_intelligence.md`

---

## Part C3 — Item-Based Collaborative Filtering Recommendation System

### 1. Data Understanding & Matrix Sparsity

- **Interactions source (`data/interactions.csv`):** **19,694** rows (`user_id`, `restaurant_id`, `rating` in `1..5`).
- **Duplicate `(user_id, restaurant_id)` pairs found:** **0** (pipeline enforces deterministic mean aggregation `groupby(['user_id', 'restaurant_id'])['rating'].mean()` to guard against duplicate pairs cleanly).
- **Clean interaction matrix:** **2,996** unique panel `user_id`s (`1..3000`) × **80** active restaurants (`1..80`), yielding matrix sparsity = **91.78%**.
- **Restaurants with zero interactions:** **160** of **240** catalog rows (`restaurant_id` `81..240` in `data/restaurants.csv`) have `0` ratings and are excluded from recommendation candidates.
- **ID space & metadata note:** Panel `user_id` (`1..3000`, `2,996` active) is distinct from `data/customers.csv`'s `customer_id` (`1,800` rows). Because `data/restaurants.csv` stores `cuisine`, `rating`, `avg_prep_min`, and `price_tier` without a literal name column, a descriptive `restaurant_name` label is formatted as `Restaurant #<id> (<cuisine>, Tier <price_tier>)`.

### 2. Item-Based Collaborative Filtering Design

- **Similarity matrix:** Restaurant-to-restaurant cosine similarity (`80 × 80`) computed over sparse user-restaurant rating columns, with diagonal self-similarities zeroed (`similarity(i, i) = 0`).
- **Prediction formula:**

$$\hat{r}_{u, i} = \frac{\sum_{j \in I_u} \text{similarity}(i, j) \cdot \text{rating}(u, j)}{\sum_{j \in I_u} |\text{similarity}(i, j)|}$$

- **Safety guards:** Already-interacted restaurants `I_u` are masked out before Top-5 ranking; restaurants with zero interactions or zero denominator (`sum(|sim|) <= 1e-12`) and users with zero history cannot be scored or recommended.

### 3. Offline Evaluation (`random_state = 42`, Leakage-Free Train/Test Split)

- **Split summary:** `16,275` training interactions / `3,419` held-out test interactions (`25%` per eligible user with `>= 5` interactions and `>= 2` liked items `rating >= 4`, evaluated on **1,115** users).
- **No test leakage:** Both Item-Based similarity (`cosine_similarity`) and the Popularity Baseline (`mean rating`) were built strictly from training interactions only.

| Model | Precision@5 | Recall@5 | Hit Rate@5 |
| :--- | ---: | ---: | ---: |
| **Item-Based Collaborative Filtering** | **0.0334** | **0.1383** | **16.32%** |
| Popularity Baseline (Train Mean Rating) | 0.0149 | 0.0629 | 7.35% |

- **Comparison result:** Item-Based CF outperforms the Popularity Baseline on every ranking metric (**Hit Rate@5 = 16.32%** vs **7.35%**, a **2.22x** lift; **Precision@5 = 0.0334** vs **0.0149**).

### 4. Top-5 Restaurant Recommendations (`user_id = 1, 2, 3`)

**User 1** — Rated history (7): #77 (Chinese: 3/5), #18 (Biryani: 2/5), #33 (Biryani: 2/5), #39 (North Indian: 2/5), #45 (South Indian: 2/5), #67 (Biryani: 2/5), #75 (Biryani: 2/5)

| Rank | Restaurant ID | Restaurant Name | Predicted Score | Cuisine | Rest Rating | Price Tier |
| ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| 1 | 58 | Restaurant #58 (Chinese, Tier 1) | 2.2552 | Chinese | 4.2 | 1 |
| 2 | 71 | Restaurant #71 (Chinese, Tier 2) | 2.2374 | Chinese | 3.8 | 2 |
| 3 | 11 | Restaurant #11 (Pizza, Tier 2) | 2.2332 | Pizza | 4.5 | 2 |
| 4 | 48 | Restaurant #48 (North Indian, Tier 3) | 2.2280 | North Indian | 4.3 | 3 |
| 5 | 4 | Restaurant #4 (Biryani, Tier 2) | 2.2271 | Biryani | 3.7 | 2 |

**User 2** — Rated history (6): #33 (Biryani: 5/5), #6 (Chinese: 4/5), #12 (Pizza: 3/5), #7 (North Indian: 2/5), #23 (Pizza: 2/5), #39 (North Indian: 2/5)

| Rank | Restaurant ID | Restaurant Name | Predicted Score | Cuisine | Rest Rating | Price Tier |
| ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| 1 | 10 | Restaurant #10 (Chinese, Tier 1) | 3.2824 | Chinese | 3.8 | 1 |
| 2 | 44 | Restaurant #44 (Chinese, Tier 2) | 3.2651 | Chinese | 3.9 | 2 |
| 3 | 9 | Restaurant #9 (Biryani, Tier 2) | 3.2239 | Biryani | 3.9 | 2 |
| 4 | 46 | Restaurant #46 (Biryani, Tier 2) | 3.2214 | Biryani | 4.3 | 2 |
| 5 | 35 | Restaurant #35 (Chinese, Tier 3) | 3.2165 | Chinese | 4.3 | 3 |

**User 3** — Rated history (3): #28 (Pizza: 4/5), #2 (South Indian: 2/5), #39 (North Indian: 2/5)

| Rank | Restaurant ID | Restaurant Name | Predicted Score | Cuisine | Rest Rating | Price Tier |
| ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| 1 | 11 | Restaurant #11 (Pizza, Tier 2) | 2.9479 | Pizza | 4.5 | 2 |
| 2 | 63 | Restaurant #63 (Desserts, Tier 1) | 2.9129 | Desserts | 3.4 | 1 |
| 3 | 46 | Restaurant #46 (Biryani, Tier 2) | 2.9091 | Biryani | 4.3 | 2 |
| 4 | 41 | Restaurant #41 (Desserts, Tier 3) | 2.8639 | Desserts | 3.8 | 3 |
| 5 | 54 | Restaurant #54 (South Indian, Tier 3) | 2.8616 | South Indian | 4.4 | 3 |

### 5. Method Notes & Limitations

- **Sparsity (`91.78%`):** Each active user averages ~`6.57` ratings across `80` interacted restaurants, leaving most user-item co-occurrences sparse.
- **Cold-start users and zero-interaction items:** `4` panel IDs (`1..3000`) and `160` catalog restaurants (`81..240`) have zero ratings in `interactions.csv`; collaborative filtering cannot score cold-start entities without external content features.
- **Score range under raw cosine formula:** Uncentered cosine similarity produces non-negative weights, so predicted scores fall within each user's observed rating range rather than extrapolating above their personal maximum rating.

### 6. Saved Part C3 Outputs

- `src/item_based_recommendation.py`
- `scripts/run_partC_recommendation.py`
- `scripts/verify_partC_recommendation.py`
- `data/partC_top5_recommendations.csv`
- `models/partC_item_similarity.joblib`
- `experiments/partC_recommendation_metrics.csv`
- `reports/partC_recommendation.md`
