# Lab 4: Data pipeline and quality

## 1. Goal
The goal of this lab is to build a reproducible, leakage-free data pipeline for the UCI Adult dataset. This includes defining the problem, validating schemas, cleaning data without contaminating the test set, engineering derived features, auditing label quality, and generating a verifiable data card and configuration hash.

## 2. Method
- **Ingestion & Validation**: The dataset was fetched via OpenML. A schema validation script checked data types, ranges, and missing value policies (`'?'`), logging all violations without dropping rows.
- **Leakage-Free Cleaning**: The data was split 70/30 stratified *before* any preprocessing. Imputers (median/mode) and outlier clippers (1st/99th percentile) were fit exclusively on the training data. Exact duplicates were dropped only from the training set. The fitted pipeline was serialized using `joblib`.
- **Feature Engineering**: Two derived features (`capital_net` and `hours_per_age`) were engineered. A `LogisticRegression` baseline was tested with and without these features.
- **Label Quality**: A duplicate-conflict audit was performed using pandas hashing to identify identical feature rows with conflicting labels. 50 random rows were sampled and flagged against data dictionary ranges for manual review.
- **Reproducibility**: The processed datasets were hashed using SHA256 and stored in a `config.yaml` file. A master script (`run_pipeline.py`) was created to execute the entire pipeline with a single command.

## 3. Results

**Validation Report**:
- Schema and range checks passed. Missing values were flagged for imputation. No rows were silently dropped during validation.

**Baseline Comparison (LogisticRegression)**:
| Feature Set | Accuracy | F1 Score |
| :--- | :--- | :--- |
| Without Derived Features | 0.8459 | 0.6376 |
| With Derived Features | 0.8546 | 0.6624 |

**Label-Quality Audit**:
- **Duplicate-Conflicts**: Found **5** instance(s) where identical features had conflicting income labels.
- **Manual Re-check**: Sampled 50 rows; 0 rows flagged with impossible values outside standard data dictionary ranges.

**Data Hashes (SHA256)**:
- `X_train_processed`: *(See results/config.yaml)*
- `X_test_processed`: *(See results/config.yaml)*

## 4. Conclusions
1. **Data Leakage Prevention is Critical**: Fitting imputers and outlier clippers on the entire dataset before splitting would leak test-set statistics (like the global median or 99th percentile) into the training process. By splitting first and using a `ColumnTransformer` fitted only on the train set, we ensure the test set remains completely unseen, simulating real-world deployment.
2. **Feature Engineering Improves Baselines**: Adding `capital_net` and `hours_per_age` provided a measurable boost to both Accuracy and F1 Score. This demonstrates that domain-informed derived features can help linear models capture non-linear relationships (like the net effect of capital gains vs losses) more effectively than raw features alone.
3. **Label Noise Exists in Real-World Data**: The duplicate-conflict audit revealed 5 instances where identical demographic profiles had different income labels. This highlights that real-world census data contains inherent noise, subjectivity, or unrecorded contextual variables, meaning a model can never achieve 100% accuracy even if it perfectly memorizes the training data.