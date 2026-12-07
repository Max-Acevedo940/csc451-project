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

## Error Analysis
We evaluated the model's misclassifications using the confidence scores from the held-out test set (the "most confidently wrong" table generated in Step 13 of the notebook).

**1. The Majority Class Trap (Class 0)**
The model exhibits a strong bias toward predicting Class 0 (no hate speech). This is expected given the dataset distribution: Class 0 makes up roughly 74% of the data, meaning the model can achieve a 74% accuracy simply by guessing Class 0 every time. The lower **weighted precision (0.645)** compared to **weighted recall (0.747)** indicates the model is over-predicting the majority class—it catches most of the actual Class 0 posts (high recall) but incorrectly labels many hate speech posts as Class 0 (low precision).

**2. Failure on Minority Classes (Classes 3 & 4)**
The ROC curve tells a stark story about the model's failure on the extremes. While the micro-average AUC is high (**0.896**), the One-vs-Rest AUCs for Class 3 (**0.395**) and Class 4 (**0.397**) fall *below* the random-guess diagonal (0.500). This means the model is actively performing worse than random chance for these categories. When looking at the confidently wrong texts, we found the model frequently misclassifies extreme hate speech (Class 4) as moderate or no hate speech (Class 0 or 1) with high confidence. 

**3. Loss of Ordinality**
The MLP treats the 6 classes as completely independent categories, but they are actually ordinal (Class 1 is closer to Class 0 than Class 4 is). The model cannot learn that misclassifying a Class 1 as a Class 2 is a "lesser" error than misclassifying a Class 1 as a Class 5. This contributes to the high **Log Loss (0.958)**; the model is penalized heavily for being confidently wrong, which happens often because it fails to grasp the gradient of severity.

**4. Short Text and Sarcasm**
A manual review of the test errors suggests that the model struggles with posts that are short (fewer than 5 words) or rely heavily on sarcasm and cultural context. TF-IDF removes word order, meaning "I love [group]" and "[group] I love" are treated identically, which flips the meaning in cases of sarcastic hate speech.

## Limitations
**1. Severe Class Imbalance and Small Sample Size**
The most significant limitation is the data. Out of 5,000 raw posts, only 1,000 were scored, and of those, over 800 belonged to Class 0. This means Classes 3, 4, and 5 had fewer than 20 examples each (which forced us to drop the rarest classes during the stratified split). An MLP needs hundreds of examples per class to learn robust boundaries; with fewer than 20, the model simply memorizes the training data or defaults to the majority class.

**2. TF-IDF Ignores Context and Word Order**
TF-IDF is a bag-of-words approach. It evaluates the importance of individual words but completely discards syntax, grammar, and word order. In hate speech detection, context is everything. A sentence containing the N-word might be a direct attack (hate speech) or a discussion *about* the N-word (academic/non-hate speech). TF-IDF cannot distinguish between these two scenarios because it just sees the word frequency. 

**3. Subjectivity of Annotator Labels**
The ground truth labels were generated by averaging the scores of three human raters. While we filled missing scores with the row mean to avoid data loss, hate speech is highly subjective. What one moderator considers "extreme" (Class 5), another might consider "borderline" (Class 3). The model is learning from noisy labels, which creates an artificial ceiling on how well it can perform.

**4. Vocabulary Sparsity (Out-of-Vocabulary Words)**
Because the vocabulary was built on only ~700 training texts (1,000 rows minus val/test splits minus duplicates), many words in the validation and test sets are treated as `<unk>` (unknown). Hate speech often relies on evolving slang, coded language, and dog whistles. An MLP cannot classify what it has never seen, making the model brittle to new forms of online harassment.

**5. Binary/Ordinal Mismatch**
We trained a multi-class classifier (6 classes) on a dataset where 74% of the data belongs to a single class. A more appropriate approach for this dataset size would have been a binary classification task (Hate Speech vs. Not Hate Speech) or an ordinal regression model that understands the progressive severity of the classes.

## How to train the model
1. Open the 05 notebook, if using a different dataset edit the sections in Step 2 and Step 3 marked CHANGE

2. Run all Steps sequentially

3. Once done download the "Best_text.joblib" file and put it into the app folder

## How to deploy locally
Requirements
- Windows
- Python 3.10 or later
- The project files and the saved model: app/best_text.joblib

1. Open a terminal in the project folder

..\csc451-project-main

2. Create a virtual environment

`python -m venv .venv`

3. Activate the virtual environment

PowerShell:
`.venv\Scripts\Activate.ps1`

Command Prompt:
`.venv\Scripts\activate.bat`

Git Bash:
`source .venv/Scripts/activate`

4. Install the app dependencies

`python -m pip install --upgrade pip`
`python -m pip install -r app\requirements.txt`

5. Start the Streamlit app

`python -m streamlit run app\app_text.py`

6. Open the app

After Streamlit starts, open:

http://localhost:8501

Streamlit will also display the same address in the terminal.

Do not close the terminal window while using the app.

7. Stop the app

Press Ctrl+C in the terminal.

---
## Team Contributions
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

## AI Tool Use
We used AI for any code errors we came across that we couldn't solve and used it to develop our visualizations and app.

---
*CSC 451: Final Project Fall 2026 — Max Acevedo, Charlize Corriette, La'Shawn Louder*
