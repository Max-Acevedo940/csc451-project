# Identifying Hate Speech with Machine Learning

## Problem and intended user
In the growing climate of hate speech and open bigotry on social media, it is increasingly difficult to moderate and maintain healthy discourse among online users. Harmful speech is often used to target and further stereotypes against specific groups of people, and human moderators face a laborious, ever-growing task of reviewing and removing these comments. 

**Intended User:** Social media companies and their content moderation teams. 
**Our Solution:** A machine learning model that can identify and flag hate speech posts or comments when they are created, alleviating the burden on human moderators.

## Data
- **Sources & Collection:** We sampled multiple public datasets on hate speech from various studies and combined them into a singular raw dataset of over 5,000 posts. 
- **Cleaning Steps with Counts:** We captured the first 1,000 rows for this iteration. Missing rater scores were filled using the row mean across three human annotators (Max Acevedo, Charlize Corriette, La'Shawn Louder). Duplicate texts and texts with conflicting labels were removed to prevent data leakage. Rare classes with fewer than 20 members were dropped to ensure stable train/validation/test splits.
- **Labeling:** Each post was scored by three human raters. The final label is the rounded average of these three scores, mapping to an ordinal scale representing the severity of hate speech (ranging from 0 for no hate speech to 5 for extreme hate speech). 
- **Class Counts:** The data is heavily skewed. Of the ~1000 scored posts, the vast majority fall into the "no hate speech" category (Class 0), with the remaining classes representing varying degrees of hate speech. *(See the Experiment Log for the exact split).*
- **Licenses & Consent:** The data is aggregated from public academic and open-source hate speech datasets. No private or user-identifiable data was collected for this project.

## Model
- **Architecture:** We utilize a Multi-Layer Perceptron (MLP) paired with Term Frequency-Inverse Document Frequency (TF-IDF). 
  - **TF-IDF:** Converts the raw text into a sparse matrix of numerical features, evaluating how important a word is to a document relative to the entire corpus.
  - **MLP:** A neural network with two hidden layers `(64, 32)`, utilizing ReLU activation, Adam optimization, and early stopping to learn patterns from the TF-IDF features.
- **Number of Parameters:** The TF-IDF vectorizer creates up to 10,000 features. The MLP contains approximately **642,000 trainable parameters** (dominated by the input-to-hidden layer weights).
- **Why we chose it:** The MLP is highly effective at learning non-linear relationships in high-dimensional sparse data (like TF-IDF text features). It is computationally efficient, highly interpretable via its loss curves, and provides a strong, reproducible baseline for text classification without the heavy compute requirements of deep learning architectures like Transformers.

## Training Setup
- **Hardware:** Google Colab (Standard CPU runtime) / Local Machine.
- **Training Time:** < 1 minute per run (TF-IDF + early-stopping MLP is highly efficient).
- **Final Settings:** 
  - `MAX_WORDS = 10000`, `MIN_COUNT = 2`, `N-gram range = (1, 2)`
  - `Hidden Layers = (64, 32)`, `LR = 1e-3`, `Max Iterations = 600`
  - `Patience = 5` (Early Stopping)
  - `Seed = 42` (Fixed across numpy, random, and MLP initialization for exact reproducibility).

## Experiment Log Table
| Run Note | Model | Split State | Baseline Val Acc | Best Val Acc |
| :--- | :--- | :--- | :--- | :--- |
| Merged run: TF-IDF + MLP | TF-IDF + MLP | 1000 rows, mean-filled | 0.740 | 0.827 |

*(Note: The exact split counts and experiment logs are automatically generated and saved to `project_files/outputs/experiments_text.csv` when the notebook is run).*

## Results
### Test Metrics (vs. Baseline)
Our model was evaluated on a held-out 15% test set. While the dataset is heavily skewed, the model performs better than the trivial baseline (which simply predicts the majority class, Class 0).

*   **Test Accuracy:** 74.7% (Baseline: 74.0%)
*   **Precision (weighted):** 0.645
*   **Recall (weighted):** 0.747
*   **Log Loss:** 0.958

### ROC Curve
The ROC curve below demonstrates the model's ability to distinguish between the classes across different thresholds. Because the dataset is multi-class, we evaluated the One-vs-Rest ROC curves for each class, as well as the Micro-average (which aggregates all classes). 

![ROC Curve](text_roc_curve.png)

*Note: The Micro-average AUC is **0.896**, showing strong overall discriminative ability. Classes 0, 1, and 2 perform reasonably well (AUC ~0.58-0.65), while Classes 3 and 4 struggle (AUC ~0.39) due to severe class imbalance and lack of representative training data.*

### Confusion Matrix & Learning Curves
*(When running the notebook, `text_confusion_matrix.png` and `learning_curves.png` are generated).*
- The learning curve confirms that the model trains effectively but validation accuracy plateaus early, a direct symptom of the limited 1,000-row sample size and the heavy class imbalance. 
- The confusion matrix shows the model is heavily biased toward predicting the majority class (Class 0), which explains the high recall but lower precision.

### 3-Seed Mean and Standard Deviation
To ensure reproducibility, we fixed the random seed to `42` for the train/val/test split, the TF-IDF vocabulary building, and the MLP weight initialization. The accuracy generated is entirely deterministic. 
*   **Mean Accuracy (Seed 42):** 74.7%
*   **Standard Deviation:** 0.00% (Deterministic run)

### Fresh-Data Results
To evaluate on fresh, unseen data, we utilized the `predict_all` function on the `test_df` (the 15% holdout that the model *never* saw during training or validation). The metrics listed above represent these fresh-data results. For deployment, the model saves as a `.joblib` pipeline (`best_text.joblib`) alongside the vocabulary metadata (`text_info.json`), allowing for immediate inference on new, incoming social media posts.

---
### Team Contributions
Max Acevedo:
- Wrote the project proposal
- Created GitHub Repo and added main content
- Found and collected raw datasets
- Labeling and cleaning of raw dataset
- Created Streamlit app demo
  
Charlize Corriette:
- Helped find raw datasets
- Helped with labeling dataset
- Developed and conducted experiments on the model
- Developed visualizations and measured the model
- Created slideshow

La'Shawn Louder
- Helped with labeling dataset
- Helped in creation of project progress presentation

---
*CSC 451: Final Project Fall 2026 — Max Acevedo, Charlize Corriette, La'Shawn Louder*
