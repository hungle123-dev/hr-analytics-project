import numpy as np


class LogisticRegression:    
    def __init__(self, learning_rate=0.01, max_iter=1000, tol=1e-6):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.bias = None
        self.loss_history = []
    
    def _sigmoid(self, z):
        """Hàm sigmoid: 1 / (1 + exp(-z))"""
        # Tránh overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _loss(self, y_true, y_pred):
        """Binary Cross-Entropy Loss"""
        # Tránh log(0)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def fit(self, X, y):
        """
        Huấn luyện mô hình bằng Gradient Descent.
        
        Parameters:
        - X: feature matrix (n_samples, n_features)
        - y: target vector (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # Khởi tạo weights và bias
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        
        # Gradient Descent
        for i in range(self.max_iter):
            # Forward pass - sử dụng np.einsum cho matrix multiplication
            # linear_output = X @ self.weights + self.bias
            linear_output = np.einsum('ij,j->i', X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_output)
            
            # Tính loss
            loss = self._loss(y, y_pred)
            self.loss_history.append(loss)
            
            # Tính gradients - sử dụng np.einsum
            # dw = (1 / n_samples) * X.T @ (y_pred - y)
            error = y_pred - y
            dw = np.einsum('ij,i->j', X, error) / n_samples
            db = np.mean(error)
            
            # Update weights và bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Kiểm tra convergence
            if i > 0 and abs(self.loss_history[-2] - self.loss_history[-1]) < self.tol:
                break
        
        return self
    
    def predict_proba(self, X):
        """Dự đoán xác suất - sử dụng np.einsum"""
        linear_output = np.einsum('ij,j->i', X, self.weights) + self.bias
        return self._sigmoid(linear_output)
    
    def predict(self, X, threshold=0.5):
        """Dự đoán nhãn (0 hoặc 1)"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


class KNN:
    """
    K-Nearest Neighbors implementation từ đầu bằng NumPy.
    """
    
    def __init__(self, k=5, distance_metric='euclidean'):
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None
    
    def _euclidean_distance(self, x1, x2):
        """Tính khoảng cách Euclidean - vectorized với np.einsum"""
        # Sử dụng công thức: ||x1 - x2||^2 = ||x1||^2 + ||x2||^2 - 2*x1*x2
        # Vectorized cho tất cả pairs
        if x1.ndim == 1:
            x1 = x1.reshape(1, -1)
        if x2.ndim == 1:
            x2 = x2.reshape(1, -1)
        
        # Sử dụng np.einsum để tính toán hiệu quả
        # x1: (n1, d), x2: (n2, d) -> distances: (n1, n2)
        x1_norm = np.einsum('ij,ij->i', x1, x1)[:, np.newaxis]  # (n1, 1)
        x2_norm = np.einsum('ij,ij->i', x2, x2)[np.newaxis, :]  # (1, n2)
        x1_x2 = np.einsum('ik,jk->ij', x1, x2)  # (n1, n2)
        
        distances_sq = x1_norm + x2_norm - 2 * x1_x2
        return np.sqrt(np.maximum(distances_sq, 0))  # Tránh số âm do lỗi làm tròn
    
    def _manhattan_distance(self, x1, x2):
        """Tính khoảng cách Manhattan - vectorized"""
        if x1.ndim == 1:
            x1 = x1.reshape(1, -1)
        if x2.ndim == 1:
            x2 = x2.reshape(1, -1)
        
        # Broadcasting: (n1, 1, d) - (1, n2, d) -> (n1, n2, d)
        diff = np.abs(x1[:, np.newaxis, :] - x2[np.newaxis, :, :])
        return np.sum(diff, axis=2)
    
    def _compute_distance(self, x1, x2):
        """Tính khoảng cách dựa trên metric được chọn - vectorized"""
        if self.distance_metric == 'euclidean':
            return self._euclidean_distance(x1, x2)
        elif self.distance_metric == 'manhattan':
            return self._manhattan_distance(x1, x2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def fit(self, X, y):
        """Lưu training data (lazy learning)"""
        self.X_train = X
        self.y_train = y
        return self
    
    def predict(self, X):
        """Dự đoán nhãn cho test data - fully vectorized"""
        # Tính khoảng cách từ tất cả test samples đến tất cả training samples
        # X: (n_test, d), self.X_train: (n_train, d)
        # distances: (n_test, n_train)
        distances = self._compute_distance(X, self.X_train)
        
        # Lấy k điểm gần nhất cho mỗi test sample
        # argsort theo axis=1 để sort từng row
        k_indices = np.argsort(distances, axis=1)[:, :self.k]  # (n_test, k)
        
        # Lấy labels của k neighbors
        k_nearest_labels = self.y_train[k_indices]  # (n_test, k)
        
        # Majority voting - fully vectorized sử dụng bincount
        # Với binary classification, ta chỉ cần đếm số lượng class 1
        # Nếu >= k/2 thì predict 1, ngược lại 0
        class_1_counts = np.sum(k_nearest_labels, axis=1)  # (n_test,)
        predictions = (class_1_counts >= (self.k / 2)).astype(int)
        
        return predictions
    
    def predict_proba(self, X):
        """Dự đoán xác suất (tỷ lệ của class 1 trong k neighbors) - vectorized"""
        # Tính khoảng cách từ tất cả test samples đến tất cả training samples
        distances = self._compute_distance(X, self.X_train)  # (n_test, n_train)
        
        # Lấy k điểm gần nhất
        k_indices = np.argsort(distances, axis=1)[:, :self.k]  # (n_test, k)
        
        # Lấy labels của k neighbors
        k_nearest_labels = self.y_train[k_indices]  # (n_test, k)
        
        # Tính tỷ lệ class 1 cho mỗi test sample - vectorized
        probabilities = np.mean(k_nearest_labels, axis=1)  # (n_test,)
        
        return probabilities


class GaussianNB:
    """
    Gaussian Naive Bayes implementation từ đầu bằng NumPy.
    Giả định các features tuân theo phân phối Gaussian.
    """
    
    def __init__(self):
        self.classes_ = None
        self.class_priors_ = None
        self.means_ = None
        self.vars_ = None
    
    def fit(self, X, y):
        """
        Huấn luyện mô hình Naive Bayes.
        
        Parameters:
        - X: feature matrix (n_samples, n_features)
        - y: target vector (n_samples,)
        """
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        
        # Khởi tạo arrays
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_ = np.zeros((n_classes, n_features))
        self.class_priors_ = np.zeros(n_classes)
        
        # Tính toán cho từng class
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            
            # Prior probability
            self.class_priors_[i] = X_c.shape[0] / X.shape[0]
            
            # Mean và variance cho từng feature
            self.means_[i] = np.mean(X_c, axis=0)
            self.vars_[i] = np.var(X_c, axis=0)
            
            # Tránh variance = 0 (thêm epsilon nhỏ)
            self.vars_[i] = np.maximum(self.vars_[i], 1e-9)
        
        return self
    
    def _gaussian_pdf(self, x, mean, var):
        """Tính Gaussian probability density function"""
        return (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * ((x - mean) ** 2) / var)
    
    def predict_proba(self, X):
        """Dự đoán xác suất cho từng class"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        probabilities = np.zeros((n_samples, n_classes))
        
        for i, c in enumerate(self.classes_):
            # Tính log probability để tránh underflow
            log_prior = np.log(self.class_priors_[i])
            
            # Tính log likelihood cho từng feature (Naive Bayes assumption: độc lập)
            log_likelihood = np.sum(
                np.log(self._gaussian_pdf(X, self.means_[i], self.vars_[i]) + 1e-10),
                axis=1
            )
            
            # Log posterior = log prior + log likelihood
            log_posterior = log_prior + log_likelihood
            probabilities[:, i] = log_posterior
        
        # Chuyển từ log space về probability space (softmax)
        # Tránh overflow bằng cách subtract max
        probabilities = probabilities - np.max(probabilities, axis=1, keepdims=True)
        probabilities = np.exp(probabilities)
        probabilities = probabilities / np.sum(probabilities, axis=1, keepdims=True)
        
        return probabilities
    
    def predict(self, X):
        """Dự đoán nhãn"""
        proba = self.predict_proba(X)
        class_indices = np.argmax(proba, axis=1)
        return self.classes_[class_indices]


class DecisionTree:
    """
    Decision Tree implementation từ đầu bằng NumPy.
    Sử dụng Information Gain (entropy) để chọn feature tốt nhất.
    """
    
    def __init__(self, max_depth=10, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None
    
    def _entropy(self, y):
        """Tính entropy"""
        if len(y) == 0:
            return 0
        
        unique, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        probs = probs[probs > 0]  # Loại bỏ 0 để tránh log(0)
        return -np.sum(probs * np.log2(probs))
    
    def _information_gain(self, y, y_left, y_right):
        """Tính information gain"""
        parent_entropy = self._entropy(y)
        
        n = len(y)
        n_left = len(y_left)
        n_right = len(y_right)
        
        if n == 0:
            return 0
        
        child_entropy = (n_left / n) * self._entropy(y_left) + (n_right / n) * self._entropy(y_right)
        return parent_entropy - child_entropy
    
    def _best_split(self, X, y):
        """Tìm feature và threshold tốt nhất để split"""
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        n_features = X.shape[1]
        
        for feature_idx in range(n_features):
            # Lấy unique values của feature này
            feature_values = np.unique(X[:, feature_idx])
            
            # Thử các threshold (giữa các giá trị liên tiếp)
            for i in range(len(feature_values) - 1):
                threshold = (feature_values[i] + feature_values[i + 1]) / 2
                
                # Split data
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                # Tính information gain
                gain = self._information_gain(y, y_left, y_right)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    def _build_tree(self, X, y, depth=0):
        """Xây dựng cây quyết định đệ quy"""
        n_samples = len(y)
        n_classes = len(np.unique(y))
        
        # Điều kiện dừng
        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or 
            n_classes == 1):
            # Leaf node: trả về class phổ biến nhất
            unique, counts = np.unique(y, return_counts=True)
            return {'class': unique[np.argmax(counts)], 'is_leaf': True}
        
        # Tìm best split
        feature, threshold = self._best_split(X, y)
        
        if feature is None:
            # Không tìm được split tốt, tạo leaf
            unique, counts = np.unique(y, return_counts=True)
            return {'class': unique[np.argmax(counts)], 'is_leaf': True}
        
        # Split data
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        
        # Đệ quy xây dựng cây con
        left_tree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_tree = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return {
            'feature': feature,
            'threshold': threshold,
            'left': left_tree,
            'right': right_tree,
            'is_leaf': False
        }
    
    def fit(self, X, y):
        """Huấn luyện Decision Tree"""
        self.tree = self._build_tree(X, y)
        return self
    
    def _predict_sample(self, x, node):
        """Dự đoán cho một sample"""
        if node['is_leaf']:
            return node['class']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_sample(x, node['left'])
        else:
            return self._predict_sample(x, node['right'])
    
    def predict(self, X):
        """Dự đoán nhãn - vectorized với batch processing"""
        # Vectorize bằng cách xử lý batch
        # Tuy nhiên do cấu trúc cây đệ quy, vẫn cần loop nhưng tối ưu hơn
        predictions = np.array([self._predict_sample(x, self.tree) for x in X])
        return predictions
    
    def predict_proba(self, X):
        """Dự đoán xác suất (đơn giản: trả về 0 hoặc 1)"""
        predictions = self.predict(X)
        # Chuyển thành probability format
        proba = np.zeros((len(predictions), 2))
        proba[np.arange(len(predictions)), predictions.astype(int)] = 1.0
        return proba[:, 1]  # Trả về probability của class 1