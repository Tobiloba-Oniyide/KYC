# KYC
Customer segmentation web app that classifies shoppers as High-Value or Budget using K-Means clustering.
# Shopper Segments

A web app that classifies shop customers into **High-Value Customers** or **Budget Customers** using a K-Means clustering model. Enter a customer's details and the app shows their predicted segment, how strongly they match each group, and suggested marketing actions.

## Features

- Predicts a customer's segment from six inputs, with a match-strength bar for each segment
- Suggests next steps for each segment (rewards, campaigns, pricing offers)
- Scatter plot showing where the customer sits among 2,236 real customers
- Sample customers to try, plus dark mode
- Runs entirely in the browser: no server, no installation, no data leaves your device

## The model

**Algorithm:** K-Means clustering (k = 2) on standardised features.
**Silhouette score:** 0.37 (two clusters scored highest compared with 3 to 6).

**Input features**

| Feature | Description |
|---|---|
| Income | Yearly household income |
| TotalSpending | Sum of spending on wine, fruit, meat, fish, sweets and gold products |
| TotalPurchases | Web, catalog and store purchases combined |
| Recency | Days since last purchase |
| TotalChildren | Kids and teens at home |
| NumWebVisitsMonth | Website visits per month |

**Segments**

| | High-Value Customers | Budget Customers |
|---|---|---|
| Customers | 956 (43%) | 1,280 (57%) |
| Avg. income | ~$71k | ~$37k |
| Avg. spending | ~$1,184 | ~$174 |
| Avg. purchases | 19.3 | 7.5 |
| Avg. children at home | 0.5 | 1.3 |
| Avg. web visits / month | 3.7 | 6.6 |
| Accepted last campaign | 21% | 11% |

## Data and preprocessing

Dataset: `customer_segmentation.csv` (2,240 customers, 29 columns).

1. Removed duplicate rows
2. Filled missing income values with the median
3. Created `TotalChildren`, `TotalSpending` and `TotalPurchases`
4. Dropped one extreme income outlier and implausible birth years
5. Standardised the six features (z-score) before clustering

## How prediction works

The scaler's means and standard deviations and the two cluster centroids are stored in the app. A new customer is standardised the same way and assigned to the nearest centroid by Euclidean distance. The match-strength percentages come from a softmax over the negative distances to each centroid.

## Usage

Open `index.html` in any modern browser, move the sliders or pick a sample customer, and read the result.

## Project structure

```
├── index.html                       # The app (model parameters embedded)
├── customer_segmentation.csv        # Original dataset
└── PMrojectL_Colab.ipynb            # Data exploration, cleaning and visualisation
```

## Limitations

- Segments are based on one retail dataset and may not generalise to other shops
- With only two groups, customers near the boundary can be classified either way, so check the match-strength bars
- The marketing suggestions are interpretations of the segment averages, not tested recommendations

## Tech

HTML, CSS and JavaScript for the app. Python (pandas, scikit-learn) for cleaning and training.
