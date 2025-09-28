# 1. 导入必要的库 - 这是我们的工具箱
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 设置可视化风格
sns.set_style("whitegrid")
# 2. 加载数据
df = pd.read_csv('diabetes.csv')

# 3. 初步观察数据
print("数据集形状（行数, 列数）:", df.shape)
print("\n前5行数据:")
print(df.head())
print("\n数据集基本信息:")
df.info()

# 4. 检查是否存在不合理0值的列
zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("检查可能包含不合理0值的数量:")
print(df[zero_columns].eq(0).sum())


# 5. 可视化数据分布，决定填充策略
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()  # 将二维轴数组展平为一维

for i, column in enumerate(zero_columns):
    df[column].replace(0, np.nan).hist(bins=20, ax=axes[i]) # 将0转为NaN再绘图，避免0值影响
    axes[i].set_title(f'{column} Distribution')

plt.tight_layout()
plt.show()

# 6. 填充不合理0值（使用中位数填充，因为医疗数据可能有偏）
# 创建一个数据副本，避免修改原始数据
df_clean = df.copy()

# 对不同的列，我们可以采用不同的策略
# 例如，对于Insulin（胰岛素），我们按Outcome分组用中位数填充，更精确
for column in zero_columns:
    # 方法1: 整体中位数填充（简单）
    # df_clean[column] = df_clean[column].replace(0, df_clean[column].median())

    # 方法2: 按是否患病分组用中位数填充（更合理！）
    df_clean[column] = df_clean[column].apply(lambda x: df_clean[df_clean['Outcome'] == 0][column].median() if (
                x == 0 and df_clean[df_clean['Outcome'] == 0][column].median() is not np.nan) else x)
    df_clean[column] = df_clean[column].apply(lambda x: df_clean[df_clean['Outcome'] == 1][column].median() if (
                x == 0 and df_clean[df_clean['Outcome'] == 1][column].median() is not np.nan) else x)

print("填充0值后，检查是否还有0:")
print(df_clean[zero_columns].eq(0).sum())


# 7. 查看目标变量分布
plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df_clean)
plt.title('Outcome Distribution (0: No Diabetes, 1: Diabetes)')
plt.show()

print("目标变量分布:")
print(df_clean['Outcome'].value_counts())


# 8. 分析特征与目标的关系
plt.figure(figsize=(10, 8))
# 计算相关性矩阵
corr_matrix = df_clean.corr()
# 绘制热力图
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.show()

# 特别关注与Outcome的相关性
print("各特征与糖尿病结果(Outcome)的相关性排序:")
print(corr_matrix['Outcome'].sort_values(ascending=False))

# 9. 分割特征（X）和目标变量（y）
X = df_clean.drop('Outcome', axis=1)  # 特征矩阵
y = df_clean['Outcome']               # 目标向量

# 10. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")


# 11. 特征缩放（标准化）
scaler = StandardScaler()
# 只在训练集上拟合缩放器，然后转换训练集和测试集
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 将缩放后的数据转回DataFrame，方便查看
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

print("缩放后的训练集数据示例（均值为0，标准差为1）:")
print(X_train_scaled.describe())  # 使用print替代display
