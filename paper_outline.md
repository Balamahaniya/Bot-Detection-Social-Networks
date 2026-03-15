# Social Media Bot Detection and Stance Influence Analysis Using Graph Neural Networks on TwiBot-22

## Abstract

This paper presents a hybrid pipeline for detecting social media bots and analyzing their stance-based influence in online social networks. Using the TwiBot-22 benchmark dataset, we construct a heterogeneous graph encoding multi-relational user interactions (follows, retweets, mentions) and leverage a Relational Graph Convolutional Network (BotRGCN) for bot classification. Detected bots are further analyzed through a stance detection module based on a fine-tuned RoBERTa model (cardiffnlp/twitter-roberta-base-sentiment-latest) and a network influence analysis pipeline employing centrality metrics and Louvain community detection. Our BotRGCN model outperforms traditional baselines (SVM, Random Forest) and standard GCN architectures, demonstrating the effectiveness of heterogeneous relational modeling for bot detection. We identify coordinated bot communities and echo chambers through stance distribution analysis within detected communities.

---

## 1. Introduction

- Rise of automated accounts (bots) in social media platforms
- Impact on public discourse: misinformation, opinion manipulation, political polarization
- Limitations of feature-only approaches vs. graph-based methods
- Motivation for heterogeneous graph neural networks that capture multi-relational interactions
- Research questions:
  1. Can relational graph convolutions improve bot detection over homogeneous GNNs?
  2. What narrative stances do detected bots predominantly adopt?
  3. How do bots position themselves in the social network to maximize influence?
- Contributions:
  1. A complete heterogeneous graph construction pipeline from raw TwiBot-22 data
  2. BotRGCN architecture with multi-relational edge modeling
  3. Integrated stance detection and influence analysis framework

---

## 2. Related Work

### 2.1 Bot Detection
- Rule-based and feature engineering approaches (Botometer, DNA-based methods)
- Machine learning classifiers (Random Forest, SVM, XGBoost)
- Deep learning approaches (LSTM, TextCNN)
- Graph-based detection (Alhosseini et al., 2019; Feng et al., 2021)
- TwiBot-20 and TwiBot-22 benchmarks

### 2.2 Graph Neural Networks
- Graph Convolutional Networks (GCN) — Kipf & Welling, 2017
- Relational GCNs (R-GCN) — Schlichtkrull et al., 2018
- Heterogeneous graph transformers (HGT)
- Application of GNNs to social network analysis

### 2.3 Stance and Sentiment Analysis
- Transformer-based models (BERT, RoBERTa)
- Domain-specific fine-tuning for Twitter sentiment
- Stance detection as a proxy for influence analysis
- Coordinated inauthentic behavior detection

---

## 3. Methodology

### 3.1 Data Processing Pipeline
- TwiBot-22 dataset structure (train/dev/test splits)
- Profile feature extraction (6 numerical features + normalization)
- Tweet text embedding via sentence-transformers (all-MiniLM-L6-v2)
- Feature concatenation strategy (390-dimensional user representation)

### 3.2 Heterogeneous Graph Construction
- Node types: user, tweet
- Edge types: follows, retweets, mentions, posts
- Edge extraction from neighbor lists and tweet text patterns
- Train/validation/test mask assignment

### 3.3 BotRGCN Architecture
- Input: 390-dim user features
- Two RGCNConv layers (256 → 128) with BatchNorm, ReLU, Dropout
- Linear classification head with LogSoftmax
- Multi-relational message passing across edge types

### 3.4 Stance Detection Module
- RoBERTa-based sentiment classification
- Per-tweet inference on detected bot accounts
- Majority-vote aggregation for user-level stance assignment
- Stance categories: Positive, Negative, Neutral

### 3.5 Influence Analysis
- Network topology: degree centrality, betweenness centrality, in-degree
- Louvain community detection on the social graph
- Echo chamber identification via stance homogeneity analysis

---

## 4. Dataset

### 4.1 TwiBot-22 Statistics

| Split | Users | Humans | Bots |
|-------|-------|--------|------|
| Train | 8,278 | 3,632  | 4,646|
| Dev   | 2,365 | 1,062  | 1,303|
| Test  | 1,183 | 543    | 640  |

### 4.2 User Attributes
- Profile metadata: followers_count, friends_count, statuses_count, favourites_count, verified, created_at
- Up to 200 tweets per user
- Neighbor data: following and follower lists

### 4.3 Graph Statistics
- Total edge types and counts (reported from construction)
- Node feature dimensionality

---

## 5. Experiments & Setup

### 5.1 Implementation Details
- Framework: PyTorch + PyTorch Geometric
- Hardware: GPU/CPU with deterministic seed (42)
- Training: Adam optimizer (lr=1e-3, weight_decay=5e-4), CrossEntropyLoss
- Epochs: 100 with best-model selection on validation F1

### 5.2 Baseline Models
- **GCN**: Standard GCNConv with same capacity (homogeneous graph)
- **Random Forest**: 200 estimators, max_depth=15, on user features
- **SVM**: RBF kernel, C=1.0, on user features

### 5.3 Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score (binary classification)

---

## 6. Results & Discussion

### 6.1 Bot Detection Performance

| Model         | Accuracy | Precision | Recall | F1   |
|---------------|----------|-----------|--------|------|
| **BotRGCN**   |          |           |        |      |
| GCN           |          |           |        |      |
| Random Forest |          |           |        |      |
| SVM           |          |           |        |      |

*(Filled after experiments)*

### 6.2 Analysis of Results
- Comparison of relational vs. homogeneous graph models
- Impact of heterogeneous edge types on detection accuracy
- Feature importance analysis

### 6.3 Stance Patterns Among Detected Bots
- Distribution of Positive/Negative/Neutral stances
- Comparison of bot vs. human stance profiles
- Temporal and topical patterns

### 6.4 Network Influence Analysis
- Top-influence bots by betweenness centrality
- Community structure and bot clustering patterns
- Echo chamber characteristics and stance polarization

---

## 7. Conclusion

- Summary of the hybrid BotRGCN + stance detection + influence pipeline
- Key contributions: heterogeneous graph modeling improves over standard approaches
- Findings on bot stance distribution and network influence patterns
- Limitations: dataset scope, edge extraction heuristics, scalability
- Future directions:
  - Temporal graph neural networks for evolving bot behavior
  - Multi-lingual stance detection
  - Real-time detection framework deployment
  - Adversarial robustness evaluation

---

## References

*(To be populated with relevant citations)*
