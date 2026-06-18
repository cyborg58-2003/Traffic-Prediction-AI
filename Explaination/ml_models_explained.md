# 🛡️ Mathematical & Theoretical Explanation of the 5 ML Models

This document provides a comprehensive theoretical, mathematical, and practical breakdown of the **5 classification algorithms** trained in your road safety pipeline. 

Your instructor is highly likely to ask conceptual questions about these models during your viva. Use this guide to understand exactly how each model behaves, its mathematical foundation, its hyperparameters, and how to defend its use.

---

## 🗺️ Quick Summary of Your Models

| Model | Type | Math Foundation | Computational Complexity | Best Use Case in Project |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Linear / Parametric | Sigmoid / Log-Loss / Softmax | $O(d \cdot n)$ (Very Fast) | Stable baseline; highly interpretable linear relationships. |
| **Random Forest** | Ensemble / Non-parametric | Decision Trees / Bootstrap / Gini | $O(M \cdot d \cdot n \log n)$ (Moderate) | Best overall champion; handles complex interactions (like Speed vs. Weather). |
| **Support Vector Machine (SVM)** | Geometric boundary | RBF Kernel / Convex Optimization | $O(n^2 \cdot d)$ to $O(n^3)$ (Extremely Slow) | Non-linear margin classifier; excellent with representative scaling. |
| **K-Nearest Neighbors (KNN)** | Instance-based | Euclidean Distance / Vote Quorum | $O(n \cdot d)$ at inference (Slow query) | Captures geographic and environmental clusters. |
| **Naive Bayes (Gaussian)** | Probabilistic | Bayes' Theorem / Joint Gaussian Prob | $O(d \cdot n)$ (Blazing Fast) | Fast baseline; models independent feature distributions. |

---

## 1. 📈 Logistic Regression (Multiclass Softmax)

### 🔬 Theoretical Workings
Logistic Regression is a **generative-discriminative linear model** that calculates the probability that a given input vector $\mathbf{x}$ belongs to a specific class. Although "regression" is in the name, it is used strictly for **classification**. 

It works by projecting the feature variables onto a linear combination using weights ($\mathbf{w}$) and bias ($b$):
$$z = \mathbf{w}^T \mathbf{x} + b$$

Since $z$ ranges from $-\infty$ to $+\infty$, we map it into a probability space between $0$ and $1$ using the **Sigmoid function** (for binary classification):
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

For your multiclass severity problem (Fatal, Injury, Minor Damage), the pipeline uses the **Softmax function** (Multinomial Logistic Regression). It calculates the probability of class $k$ among $K$ total classes as:
$$P(Y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x} + b_k}}{\sum_{j=1}^K e^{\mathbf{w}_j^T \mathbf{x} + b_j}}$$

### 🎛️ Hyperparameters Used in Code
*   `class_weight="balanced"`: Instructs the solver to automatically adjust weights inversely proportional to class frequencies. If class $A$ is rare, its misclassification penalty is scaled up:
    $$W_k = \frac{N_{\text{samples}}}{K \cdot N_k}$$
*   `max_iter=1000`: Allows the gradient descent solver (`lbfgs`) up to 1000 iterations to find the global minimum of the loss function before stopping.
*   `solver="lbfgs"`: A quasi-Newton optimization algorithm (Limited-memory BFGS) that approximates the Hessian matrix of second-order derivatives to converge on the optimal weights much faster than standard Gradient Descent.

### ❓ Toughest Viva Questions & Verbal Defenses
*   **Instructor**: *"Why did you use standard scaling for Logistic Regression?"*
    *   **Your Answer**: *"Logistic Regression uses gradient-based optimization solvers to find optimal weights. If features like Speed (ranging up to 200) and Weather Risk (ranging from 0 to 3) are not scaled to the same magnitude, the gradient descent paths will oscillate wildly, taking much longer to converge. Scaling ensures smooth, spherical cost contours and faster optimization."*
*   **Instructor**: *"What cost function does Logistic Regression minimize?"*
    *   **Your Answer**: *"It minimizes the **Multiclass Cross-Entropy Loss** (also known as Log-Loss) with L2 regularization. The formula is:*
        $$\mathcal{L}(\mathbf{w}) = -\frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K y_{ik} \log(p_{ik}) + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$
        *where $y_{ik}$ is the binary indicator of ground truth, $p_{ik}$ is the Softmax probability, and the right-hand term represents L2 ridge regularization to prevent overfitting."*

---

## 2. 🌲 Random Forest Classifier

### 🔬 Theoretical Workings
Random Forest is an **ensemble method** that uses **Bagging (Bootstrap Aggregating)** to combine hundreds of individual Decision Trees. 
1.  **Bootstrapping**: The model draws random subsets of the training data *with replacement* to train each tree.
2.  **Feature Subspace Sampling**: At each split point in a tree, only a random subset of features (usually $\sqrt{d}$) is considered. This decorelates the individual trees.
3.  **Voting**: Each tree makes a prediction, and the forest outputs the majority vote.

Trees split nodes by minimizing **Gini Impurity** ($I_G$). The Gini index measures the probability of a randomly chosen element being incorrectly labeled if it was randomly labeled according to the distribution of labels in the subset:
$$I_G(p) = 1 - \sum_{i=1}^C p_i^2$$
The model chooses the feature split that maximizes the **Information Gain** (decrease in Gini impurity from parent node to child nodes).

### 🎛️ Hyperparameters Evaluated in GridSearchCV
*   `n_estimators`: The number of decision trees in the forest. More trees improve stability and reduce variance, but increase memory usage.
*   `max_depth`: The maximum depth allowed for each tree. Capping depth (e.g. at 20) acts as a regularization constraint to prevent individual trees from growing too complex and memorizing outliers (overfitting).
*   `min_samples_split`: The minimum number of samples required to split an internal node. Higher numbers prevent trees from creating highly specific leaf nodes containing only 1 or 2 outlier records.

### ❓ Toughest Viva Questions & Verbal Defenses
*   **Instructor**: *"Why does Random Forest generally outperform the other models in your pipeline?"*
    *   **Your Answer**: *"Random Forest excels because it is non-parametric and makes no assumptions about linear relationships or normal distributions. It easily captures complex, non-linear feature interactions—such as high speeds yielding exponentially worse severity only when combined with bad weather or heavy vehicles—without requiring manual feature scaling or transformation."*
*   **Instructor**: *"How does your Random Forest compute 'Feature Importance'?"*
    *   **Your Answer**: *"It calculates **Mean Decrease in Impurity (MDI)**. Every time a node in a tree is split on a specific feature, the Gini impurity decreases. We sum up this total Gini decrease across all trees in the forest for each feature, and normalize it so the scores sum to 1. The higher the total decrease, the more important the feature."*

---

## 3. 🛡️ Support Vector Machines (SVM / SVC)

### 🔬 Theoretical Workings
SVM maps training vectors into a high-dimensional feature space where a **maximum-margin separating hyperplane** is constructed. 

For linearly separable data, it maximizes the margin ($2 / \|\mathbf{w}\|$), which is the distance between the hyperplane and the closest training points (called **Support Vectors**). The optimization problem is:
$$\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 \quad \text{subject to} \quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1$$

Since real-world traffic data is rarely linearly separable, SVM uses two methods:
1.  **Soft Margin ($C$)**: Allows some training points to fall inside the margin or be misclassified, using slack variables ($\xi_i$):
    $$\min_{\mathbf{w}, b, \mathbf{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N \xi_i$$
2.  **The Kernel Trick (RBF)**: Maps data into an infinite-dimensional space using the **Radial Basis Function (RBF)** kernel without actually computing the high-dimensional coordinates:
    $$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2\right)$$

### 🎛️ Hyperparameters Used in Code
*   `C=1.0`: The regularization parameter. It controls the trade-off between maximizing the margin and minimizing training classification errors. A smaller $C$ encourages a wider margin (more generalization), while a larger $C$ penalizes misclassifications heavily (tighter boundary).
*   `kernel="rbf"`: Radial Basis Function. This kernel is excellent for handling complex, non-linear spaces by measuring similarity between points based on Euclidean distance.
*   `probability=True`: Since SVM does not naturally output probabilities, this enables **Platt Scaling**. It runs an internal 5-fold cross-validation during training to fit a secondary logistic regression model on the SVM's decision boundaries, allowing it to return `predict_proba` probability vectors.

### ❓ Toughest Viva Questions & Verbal Defenses
*   **Instructor**: *"Explain the role of the $\gamma$ (gamma) parameter in your RBF SVM."*
    *   **Your Answer**: *"Gamma ($\gamma$) defines the radius of influence of a single support vector. A small gamma value creates a wide, smooth Gaussian distribution where points far away influence the boundary (high bias, low variance). A large gamma value restricts a support vector's influence to a very small region, leading to highly complex decision boundaries that can overfit (low bias, high variance)."*
*   **Instructor**: *"Why did you train the SVM on a representative sample of 20,000 rows instead of the entire dataset?"*
    *   **Your Answer**: *"SVM optimization relies on solving a quadratic programming problem. Its training computational complexity scales between **$O(n^2 \cdot d)$ and $O(n^3)$** relative to the number of samples ($n$). Fitting SVM on a very large dataset would cause long training delays and potential timeouts. Capping training at a representative sample of 20,000 records balances high accuracy with fast training speeds."*

---

## 4. 👥 K-Nearest Neighbors (KNN)

### 🔬 Theoretical Workings
KNN is a **lazy learner** and a **non-parametric, instance-based model**. It does not build an explicit mathematical model during training. Instead, it stores all training instances in memory.

When a new prediction query $\mathbf{x}_{\text{new}}$ is received:
1.  It calculates the **Euclidean Distance** between the query and all points in the training set:
    $$d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{i=1}^P (x_i - y_i)^2}$$
2.  It identifies the $K$ closest training vectors in the feature space.
3.  It outputs the class label that is most common among those $K$ neighbors.

### 🎛️ Hyperparameters Used in Code
*   `n_neighbors=7`: The number of neighbors checked. An odd number prevents split voting ties. Smaller values (e.g. 1) make the boundary highly sensitive to noise (overfitting), while larger values smooth out the predictions but can miss smaller target classes.
*   `n_jobs=-1`: Since KNN computes distances to all points at query time, setting this to `-1` distributes the calculations across all CPU cores to speed up predictions.

### ❓ Toughest Viva Questions & Verbal Defenses
*   **Instructor**: *"What is the primary drawback of using KNN in a real-time system?"*
    *   **Your Answer**: *"KNN has $O(1)$ training complexity but highly demanding query complexity ($O(n \cdot d)$). Since it must calculate distances to all stored training points for every new query, the prediction phase becomes slower and uses more memory as the database grows. In a live system, this requires efficient indexing structures (like KD-Trees or Ball-Trees)."*
*   **Instructor**: *"How does the 'Curse of Dimensionality' affect KNN?"*
    *   **Your Answer**: *"In high-dimensional spaces, the volume of the space increases exponentially, causing data points to appear highly isolated. The distance between points becomes almost uniform, meaning the 'nearest' neighbor is often no more similar than a random point. To address this, our pipeline uses feature selection to keep the dimensionality low (12 features) and applies standard scaling so high-range variables don't dominate the distance calculations."*

---

## 5. 🔮 Gaussian Naive Bayes (GaussianNB)

### 🔬 Theoretical Workings
Naive Bayes is a **probabilistic generative classifier** built on **Bayes' Theorem**. It calculates the posterior probability of a class $y$ given features $\mathbf{x}$:
$$P(y \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid y) \cdot P(y)}{P(\mathbf{x})}$$

Since calculating the joint probability $P(\mathbf{x} \mid y)$ is computationally expensive, it makes the **"Naive" assumption of conditional independence**: it assumes that every feature is completely independent of all other features given the class label:
$$P(\mathbf{x} \mid y) = \prod_{i=1}^d P(x_i \mid y)$$

For continuous numerical features (like speed or age), it assumes the variables follow a **Gaussian (Normal) Distribution**:
$$P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma_y^2}} \exp\left(-\frac{(x_i - \mu_y)^2}{2\sigma_y^2}\right)$$
During training, it simply calculates the mean ($\mu_y$) and variance ($\sigma_y^2$) of each feature for each class.

### 🎛️ Hyperparameters Used in Code
*   Gaussian Naive Bayes is a **parameter-free model**. It calculates all feature statistics directly from the training data, meaning it does not require iterative hyperparameter tuning.

### ❓ Toughest Viva Questions & Verbal Defenses
*   **Instructor**: *"Why is the conditional independence assumption called 'naive', and how does it affect your model's accuracy?"*
    *   **Your Answer**: *"It is called 'naive' because in real life, features are rarely completely independent. For example, Speed and Road Conditions are often correlated. When features are highly correlated, Naive Bayes tends to over-inflate its confidence scores. However, despite this assumption being theoretically incorrect, the model still works remarkably well as a fast, baseline classifier because the decision boundaries themselves remain stable."*
*   **Instructor**: *"Why does Naive Bayes have such fast training speeds?"*
    *   **Your Answer**: *"Unlike models that use iterative gradient search, Naive Bayes only needs to make a single pass through the dataset to calculate the mean, variance, and class priors for each feature. This makes its training complexity strictly linear: **$O(n \cdot d)$**."*
