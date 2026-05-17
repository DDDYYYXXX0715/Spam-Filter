import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("="*50)
print("开始阶段 3: 双模型训练与对比分析")
print("="*50)

# ==========================================
# 1. 加载数据并划分训练集/测试集
# ==========================================
print("正在加载 TF-IDF 特征矩阵和标签...")
X = joblib.load('D:/code/C++/Python/垃圾邮件过滤/X_features.pkl')
y = joblib.load('D:/code/C++/Python/垃圾邮件过滤/y_labels.pkl')

# 将数据划分为 80% 训练集，20% 测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"数据划分完成: 训练集包含 {X_train.shape[0]} 条，测试集包含 {X_test.shape[0]} 条\n")

# ==========================================
# 2. 模型 A：传统基准模型 - 朴素贝叶斯 (Naive Bayes)
# ==========================================
print(">>> 正在训练 模型A: 朴素贝叶斯 (Baseline)...")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

# 预测并评估
y_pred_nb = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, y_pred_nb)
nb_f1 = f1_score(y_test, y_pred_nb)
print(f"[模型A] 训练完成！准确率(Accuracy): {nb_acc:.4f}, F1-Score: {nb_f1:.4f}\n")

# ==========================================
# 3. 模型 B：进阶深度学习模型 - PyTorch MLP
# ==========================================
print(">>> 正在准备 模型B: PyTorch 多层感知机 (MLP)...")

# 将 scipy 的稀疏矩阵转换为 PyTorch 可以处理的稠密 Tensor
X_train_tensor = torch.FloatTensor(X_train.toarray())
y_train_tensor = torch.LongTensor(y_train.values)
X_test_tensor = torch.FloatTensor(X_test.toarray())
y_test_tensor = torch.LongTensor(y_test.values)

# 定义一个简单的三层神经网络
class SpamMLP(nn.Module):
    def __init__(self, input_dim):
        super(SpamMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128) # 第一层隐藏层
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)       # 防止过拟合
        self.fc2 = nn.Linear(128, 32)        # 第二层隐藏层
        self.fc3 = nn.Linear(32, 2)          # 输出层 (2个类别：0或1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

input_dimension = X_train_tensor.shape[1]
mlp_model = SpamMLP(input_dimension)

# 定义损失函数(交叉熵)和优化器(Adam)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(mlp_model.parameters(), lr=0.001)

print("开始训练 PyTorch 网络 (共 15 Epochs)...")
epochs = 15
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = mlp_model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 5 == 0:
        print(f"  - Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# PyTorch 模型评估
mlp_model.eval() # 切换到评估模式
with torch.no_grad():
    test_outputs = mlp_model(X_test_tensor)
    _, y_pred_mlp = torch.max(test_outputs.data, 1)

mlp_acc = accuracy_score(y_test_tensor, y_pred_mlp.numpy())
mlp_f1 = f1_score(y_test_tensor, y_pred_mlp.numpy())
print(f"[模型B] 训练完成！准确率(Accuracy): {mlp_acc:.4f}, F1-Score: {mlp_f1:.4f}\n")

# ==========================================
# 4. 绘制终极对比图：混淆矩阵 (Confusion Matrix)
# ==========================================
print("正在生成双模型混淆矩阵对比图...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 绘制朴素贝叶斯混淆矩阵
cm_nb = confusion_matrix(y_test, y_pred_nb)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], annot_kws={"size": 14})
axes[0].set_title(f'Naive Bayes\nAccuracy: {nb_acc:.2%}', fontsize=16, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=12)
axes[0].set_xlabel('Predicted Label', fontsize=12)

# 绘制 PyTorch MLP 混淆矩阵
cm_mlp = confusion_matrix(y_test_tensor, y_pred_mlp.numpy())
sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Oranges', ax=axes[1], 
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], annot_kws={"size": 14})
axes[1].set_title(f'PyTorch MLP\nAccuracy: {mlp_acc:.2%}', fontsize=16, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=12)
axes[1].set_xlabel('Predicted Label', fontsize=12)

plt.tight_layout()
plt.savefig('D:/code/C++/Python/垃圾邮件过滤/plot_4_confusion_matrices.png', dpi=300)
print("🎉 混淆矩阵对比图已保存为 plot_4_confusion_matrices.png")
print("="*50)