# Recommendation System Report — User-Based Collaborative Filtering

## Data Inspection & Schema Notes

- **Interactions (`data\interactions.csv`):** **19,694** ratings (`user_id`, `restaurant_id`, `rating` in `1..5`)
- **Active panel users & restaurants:** **2,996** unique `user_id`s (`1..3000`) x **80** rated `restaurant_id`s (`1..80`), matrix sparsity = **91.78%**
- **Customers (`data\customers.csv`):** **1,800** rows (`customer_id` `1..1800`) — *separate ID space from `interactions.csv`'s `user_id`*
- **Restaurants (`data\restaurants.csv`):** **240** restaurants (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), used to enrich recommended items

## Model Design

- **Approach:** Sparse User-Based Collaborative Filtering (`scipy.sparse.csr_matrix` with neutral-centered ratings `rating - 3.0` and cosine user-user similarity)
- **Neighborhood size:** Top `k = 150` similar users
- **Filtering rule:** All restaurants a user already rated are masked out before ranking Top-5 recommendations

## Offline Ranking Evaluation (Holdout Liked Items, `rating >= 4`)

- **Evaluated users:** **1,115** users with `>= 5` total ratings and `>= 2` liked items

| Model | Precision@5 | Recall@5 | Hit Rate@5 |
| :--- | ---: | ---: | ---: |
| **User-Based CF (k=150)** | **0.0493** | **0.2076** | **23.86%** |
| Popularity Baseline | 0.0149 | 0.0629 | 7.35% |

## Generated Output Summary

- **Total recommendation rows (`data\recommendations.csv`):** **14,980** (2,996 users x 5 recommendations)
- **Saved model artefacts:** `recommendation_system\user_cf_model.joblib`

## Sample Top-5 Recommendations (`user_id = 1`)

| User ID | Rank | Restaurant ID | Predicted Score | Cuisine | Restaurant Rating | Price Tier |
| ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 1 | 1 | 15 | 3.0599 | Pizza | 4.7 | 2 |
| 1 | 2 | 73 | 3.0383 | Pizza | 4.5 | 3 |
| 1 | 3 | 47 | 3.0372 | Pizza | 4.4 | 1 |
| 1 | 4 | 57 | 3.0285 | South Indian | 4.7 | 2 |
| 1 | 5 | 13 | 3.0285 | Pizza | 4.7 | 1 |
