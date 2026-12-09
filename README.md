# OTTO — Multi-Objective Session-Based Recommendation System

A two-stage recommendation architecture designed for the **OTTO – Multi-Objective Recommender System** Kaggle competition.

The project combines large-scale item-to-item collaborative filtering, session-based candidate generation, and gradient-boosted learning-to-rank models to predict users' next interactions across three behavioral objectives: clicks, carts, and orders.

<p align="center">
  <a href="https://www.kaggle.com/competitions/otto-recommender-system">
    <img src="https://img.shields.io/badge/Kaggle-OTTO%20Challenge-20BEFF?style=for-the-badge&logo=kaggle" />
  </a>
  <img src="https://img.shields.io/badge/Framework-LightGBM-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Approach-Two--Stage%20Recommendation-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Task-Learning%20to%20Rank-orange?style=for-the-badge" />
</p>

---

## 1. Problem Overview

The OTTO competition focuses on predicting the next user interactions within e-commerce sessions.

Given a sequence of historical events from a session, the objective is to recommend the most relevant items for three different interaction types:

- **Clicks:** Items the user is likely to interact with.
- **Carts:** Items the user is likely to add to their shopping cart.
- **Orders:** Items the user is likely to purchase.

For every test session, the system must generate three independent recommendation lists, each containing up to 20 item identifiers.

### Evaluation Metric

The competition uses a weighted Recall@20 metric:

\[
Score =
0.10 \times R@20_{clicks}
+
0.30 \times R@20_{carts}
+
0.60 \times R@20_{orders}
\]

The weighting reflects the importance of different user actions:

| Target | Weight | Objective |
|---|---:|---|
| Clicks | 0.10 | Predict browsing interest. |
| Carts | 0.30 | Predict purchase consideration. |
| Orders | 0.60 | Predict purchase intent. |

Consequently, predicting purchase behavior has a substantially greater impact on the final competition score than predicting clicks.

---

## 2. Solution Architecture

The proposed solution follows a **two-stage recommendation architecture**.

Instead of scoring every possible item for every session, the system first generates a limited set of relevant candidates and then uses machine learning to rank them.

This separates the recommendation problem into two complementary components:

1. **Candidate Generation:** Retrieve potentially relevant items using collaborative filtering and session information.
2. **Candidate Ranking:** Estimate the relevance of each candidate using LightGBM learning-to-rank models.

### Overall Pipeline

```text
                 OTTO Dataset
                       |
                       v
              Data Preparation
                       |
                       v
             Session Event Sequences
                       |
                       v
              Candidate Generation
                       |
          +------------+-------------+
          |            |             |
          v            v             v
       Click         Buy            C2B
      Matrix       Matrix          Matrix
          |            |             |
          +------------+-------------+
                       |
                       v
              Session-Based Candidates
                       |
                       v
              Top 150 Candidates
                       |
                       v
              Feature Engineering
                       |
          +------------+-------------+
          |            |             |
          v            v             v
       Click         Cart          Order
      Ranker        Ranker         Ranker
          |            |             |
          +------------+-------------+
                       |
                       v
              Top 20 Recommendations
                       |
                       v
                 Submission.csv
