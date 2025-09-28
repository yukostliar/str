# import pandas as pd
# import numpy as np
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# from sklearn.metrics import classification_report, confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns
# import warnings
#
# warnings.filterwarnings('ignore')
#
#
# class LogisticRegressionBaseline:
#     def __init__(self, random_state=42):
#         """初始化逻辑回归模型"""
#         self.models = {}
#         self.results = {}
#         self.random_state = random_state
#
#     def load_data(self):
#         """加载训练和测试数据"""
#         try:
#             # 加载标准化数据
#             train_scaled = pd.read_csv('train_data_scaled.csv')
#             test_scaled = pd.read_csv('test_data_scaled.csv')
#
#             # 加载非标准化数据
#             train_unscaled = pd.read_csv('train_data_unscaled.csv')
#             test_unscaled = pd.read_csv('test_data_unscaled.csv')
#
#             print("数据加载成功!")
#             print(f"标准化训练集形状: {train_scaled.shape}")
#             print(f"标准化测试集形状: {test_scaled.shape}")
#             print(f"非标准化训练集形状: {train_unscaled.shape}")
#             print(f"非标准化测试集形状: {test_unscaled.shape}")
#
#             return {
#                 'scaled': {'train': train_scaled, 'test': test_scaled},
#                 'unscaled': {'train': train_unscaled, 'test': test_unscaled}
#             }
#         except FileNotFoundError as e:
#             print(f"文件加载错误: {e}")
#             return None
#
#     def prepare_features_target(self, data_dict):
#         """准备特征和目标变量"""
#         # 假设最后一列是目标变量
#         datasets = {}
#
#         for data_type in ['scaled', 'unscaled']:
#             train_data = data_dict[data_type]['train']
#             test_data = data_dict[data_type]['test']
#
#             # 分离特征和目标变量
#             X_train = train_data.iloc[:, :-1]
#             y_train = train_data.iloc[:, -1]
#             X_test = test_data.iloc[:, :-1]
#             y_test = test_data.iloc[:, -1]
#
#             datasets[data_type] = {
#                 'X_train': X_train, 'y_train': y_train,
#                 'X_test': X_test, 'y_test': y_test
#             }
#
#             print(f"\n{data_type} 数据信息:")
#             print(f"特征数量: {X_train.shape[1]}")
#             print(f"训练集样本数: {X_train.shape[0]}")
#             print(f"测试集样本数: {X_test.shape[0]}")
#             print(f"目标变量分布:\n{y_train.value_counts()}")
#
#         return datasets
#
#     def train_models(self, datasets):
#         """训练逻辑回归模型"""
#         print("\n" + "=" * 50)
#         print("开始训练模型...")
#         print("=" * 50)
#
#         for data_type in ['scaled', 'unscaled']:
#             print(f"\n训练 {data_type} 数据模型...")
#
#             X_train = datasets[data_type]['X_train']
#             y_train = datasets[data_type]['y_train']
#
#             # 创建并训练逻辑回归模型
#             model = LogisticRegression(
#                 random_state=self.random_state,
#                 max_iter=1000,  # 增加迭代次数确保收敛
#                 solver='lbfgs'  # 适用于大多数情况
#             )
#
#             model.fit(X_train, y_train)
#             self.models[data_type] = model
#
#             print(f"{data_type} 模型训练完成!")
#             print(f"训练集准确率: {model.score(X_train, y_train):.4f}")
#
#     def evaluate_models(self, datasets):
#         """评估模型性能"""
#         print("\n" + "=" * 50)
#         print("模型评估结果")
#         print("=" * 50)
#
#         results = {}
#
#         for data_type in ['scaled', 'unscaled']:
#             print(f"\n{'=' * 30}")
#             print(f"{data_type.upper()} 数据评估结果")
#             print('=' * 30)
#
#             model = self.models[data_type]
#             X_test = datasets[data_type]['X_test']
#             y_test = datasets[data_type]['y_test']
#
#             # 预测
#             y_pred = model.predict(X_test)
#             y_pred_proba = model.predict_proba(X_test)
#
#             # 计算各项指标
#             accuracy = accuracy_score(y_test, y_pred)
#             precision = precision_score(y_test, y_pred, average='weighted')
#             recall = recall_score(y_test, y_pred, average='weighted')
#             f1 = f1_score(y_test, y_pred, average='weighted')
#
#             # 存储结果
#             results[data_type] = {
#                 'accuracy': accuracy,
#                 'precision': precision,
#                 'recall': recall,
#                 'f1_score': f1,
#                 'predictions': y_pred,
#                 'probabilities': y_pred_proba,
#                 'true_labels': y_test
#             }
#
#             # 打印结果
#             print(f"准确率 (Accuracy): {accuracy:.4f}")
#             print(f"精确率 (Precision): {precision:.4f}")
#             print(f"召回率 (Recall): {recall:.4f}")
#             print(f"F1分数 (F1-Score): {f1:.4f}")
#
#             # 详细分类报告
#             print(f"\n详细分类报告:")
#             print(classification_report(y_test, y_pred))
#
#         self.results = results
#         return results
#
#     def plot_comparison(self):
#         """绘制两种数据集的性能比较图"""
#         if not self.results:
#             print("请先训练和评估模型")
#             return
#
#         metrics = ['accuracy', 'precision', 'recall', 'f1_score']
#         scaled_scores = [self.results['scaled'][metric] for metric in metrics]
#         unscaled_scores = [self.results['unscaled'][metric] for metric in metrics]
#
#         x = np.arange(len(metrics))
#         width = 0.35
#
#         fig, ax = plt.subplots(figsize=(10, 6))
#         rects1 = ax.bar(x - width / 2, scaled_scores, width, label='标准化数据', alpha=0.8)
#         rects2 = ax.bar(x + width / 2, unscaled_scores, width, label='非标准化数据', alpha=0.8)
#
#         ax.set_xlabel('评估指标')
#         ax.set_ylabel('分数')
#         ax.set_title('标准化 vs 非标准化数据逻辑回归性能比较')
#         ax.set_xticks(x)
#         ax.set_xticklabels(metrics)
#         ax.legend()
#         ax.set_ylim(0, 1)
#
#         # 在柱子上添加数值标签
#         for rects in [rects1, rects2]:
#             for rect in rects:
#                 height = rect.get_height()
#                 ax.annotate(f'{height:.3f}',
#                             xy=(rect.get_x() + rect.get_width() / 2, height),
#                             xytext=(0, 3),
#                             textcoords="offset points",
#                             ha='center', va='bottom')
#
#         plt.tight_layout()
#         plt.show()
#
#     def plot_confusion_matrix(self):
#         """绘制混淆矩阵"""
#         fig, axes = plt.subplots(1, 2, figsize=(15, 6))
#
#         for idx, data_type in enumerate(['scaled', 'unscaled']):
#             y_true = self.results[data_type]['true_labels']
#             y_pred = self.results[data_type]['predictions']
#
#             cm = confusion_matrix(y_true, y_pred)
#             sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
#             axes[idx].set_title(f'{data_type} 数据混淆矩阵')
#             axes[idx].set_xlabel('预测标签')
#             axes[idx].set_ylabel('真实标签')
#
#         plt.tight_layout()
#         plt.show()
#
#     def get_feature_importance(self):
#         """获取特征重要性（系数）"""
#         print("\n" + "=" * 50)
#         print("特征重要性分析")
#         print("=" * 50)
#
#         for data_type in ['scaled', 'unscaled']:
#             model = self.models[data_type]
#
#             # 获取特征名称（假设有列名）
#             try:
#                 feature_names = model.feature_names_in_
#             except:
#                 feature_names = [f'Feature_{i}' for i in range(len(model.coef_[0]))]
#
#             # 创建特征重要性DataFrame
#             importance_df = pd.DataFrame({
#                 'feature': feature_names,
#                 'coefficient': model.coef_[0],
#                 'abs_coefficient': np.abs(model.coef_[0])
#             })
#
#             # 按绝对值排序
#             importance_df = importance_df.sort_values('abs_coefficient', ascending=False)
#
#             print(f"\n{data_type} 数据特征重要性（前10个）:")
#             print(importance_df.head(10))
#
#             # 保存到文件
#             importance_df.to_csv(f'feature_importance_{data_type}.csv', index=False)
#
#     def run_complete_analysis(self):
#         """运行完整的分析流程"""
#         # 1. 加载数据
#         data_dict = self.load_data()
#         if data_dict is None:
#             return None
#
#         # 2. 准备数据
#         datasets = self.prepare_features_target(data_dict)
#
#         # 3. 训练模型
#         self.train_models(datasets)
#
#         # 4. 评估模型
#         results = self.evaluate_models(datasets)
#
#         # 5. 可视化结果
#         self.plot_comparison()
#         self.plot_confusion_matrix()
#
#         # 6. 特征重要性分析
#         self.get_feature_importance()
#
#         return results
#
#
# # 使用示例
# if __name__ == "__main__":
#     # 创建模型实例
#     lr_baseline = LogisticRegressionBaseline(random_state=42)
#
#     # 运行完整分析
#     final_results = lr_baseline.run_complete_analysis()
#
#     if final_results is not None:
#         print("\n" + "=" * 50)
#         print("最终结果汇总")
#         print("=" * 50)
#
#         for data_type in ['scaled', 'unscaled']:
#             print(f"\n{data_type.upper()} 数据最终测试结果:")
#             for metric, value in final_results[data_type].items():
#                 if metric not in ['predictions', 'probabilities', 'true_labels']:
#                     print(f"{metric}: {value:.4f}")


import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')


class LogisticRegressionBaseline:
    def __init__(self, data_folder='processed_data', random_state=42):
        """初始化逻辑回归模型"""
        self.data_folder = data_folder
        self.models = {}
        self.results = {}
        self.random_state = random_state

    def load_data(self):
        """加载训练和测试数据"""
        try:
            # 构建完整的文件路径
            train_scaled_path = os.path.join(self.data_folder, 'train_data_scaled.csv')
            test_scaled_path = os.path.join(self.data_folder, 'test_data_scaled.csv')
            train_unscaled_path = os.path.join(self.data_folder, 'train_data_unscaled.csv')
            test_unscaled_path = os.path.join(self.data_folder, 'test_data_unscaled.csv')

            # 检查文件是否存在
            for path in [train_scaled_path, test_scaled_path, train_unscaled_path, test_unscaled_path]:
                if not os.path.exists(path):
                    print(f"警告: 文件 {path} 不存在")

            # 加载标准化数据
            train_scaled = pd.read_csv(train_scaled_path)
            test_scaled = pd.read_csv(test_scaled_path)

            # 加载非标准化数据
            train_unscaled = pd.read_csv(train_unscaled_path)
            test_unscaled = pd.read_csv(test_unscaled_path)

            print("数据加载成功!")
            print(f"数据文件夹: {self.data_folder}")
            print(f"标准化训练集形状: {train_scaled.shape}")
            print(f"标准化测试集形状: {test_scaled.shape}")
            print(f"非标准化训练集形状: {train_unscaled.shape}")
            print(f"非标准化测试集形状: {test_unscaled.shape}")

            return {
                'scaled': {'train': train_scaled, 'test': test_scaled},
                'unscaled': {'train': train_unscaled, 'test': test_unscaled}
            }
        except FileNotFoundError as e:
            print(f"文件加载错误: {e}")
            print("请检查以下文件路径:")
            print(f"- {os.path.join(self.data_folder, 'train_data_scaled.csv')}")
            print(f"- {os.path.join(self.data_folder, 'test_data_scaled.csv')}")
            print(f"- {os.path.join(self.data_folder, 'train_data_unscaled.csv')}")
            print(f"- {os.path.join(self.data_folder, 'test_data_unscaled.csv')}")
            return None
        except Exception as e:
            print(f"加载数据时发生错误: {e}")
            return None

    def prepare_features_target(self, data_dict):
        """准备特征和目标变量"""
        # 假设最后一列是目标变量
        datasets = {}

        for data_type in ['scaled', 'unscaled']:
            train_data = data_dict[data_type]['train']
            test_data = data_dict[data_type]['test']

            # 分离特征和目标变量
            X_train = train_data.iloc[:, :-1]
            y_train = train_data.iloc[:, -1]
            X_test = test_data.iloc[:, :-1]
            y_test = test_data.iloc[:, -1]

            datasets[data_type] = {
                'X_train': X_train, 'y_train': y_train,
                'X_test': X_test, 'y_test': y_test
            }

            print(f"\n{data_type} 数据信息:")
            print(f"特征数量: {X_train.shape[1]}")
            print(f"训练集样本数: {X_train.shape[0]}")
            print(f"测试集样本数: {X_test.shape[0]}")
            print(f"目标变量类别数: {y_train.nunique()}")
            print(f"目标变量分布:\n{y_train.value_counts()}")

        return datasets

    def train_models(self, datasets):
        """训练逻辑回归模型"""
        print("\n" + "=" * 50)
        print("开始训练模型...")
        print("=" * 50)

        for data_type in ['scaled', 'unscaled']:
            print(f"\n训练 {data_type} 数据模型...")

            X_train = datasets[data_type]['X_train']
            y_train = datasets[data_type]['y_train']

            # 创建并训练逻辑回归模型
            model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,  # 增加迭代次数确保收敛
                solver='lbfgs'  # 适用于大多数情况
            )

            model.fit(X_train, y_train)
            self.models[data_type] = model

            train_accuracy = model.score(X_train, y_train)
            print(f"{data_type} 模型训练完成!")
            print(f"训练集准确率: {train_accuracy:.4f}")

    def evaluate_models(self, datasets):
        """评估模型性能"""
        print("\n" + "=" * 50)
        print("模型评估结果")
        print("=" * 50)

        results = {}

        for data_type in ['scaled', 'unscaled']:
            print(f"\n{'=' * 30}")
            print(f"{data_type.upper()} 数据评估结果")
            print('=' * 30)

            model = self.models[data_type]
            X_test = datasets[data_type]['X_test']
            y_test = datasets[data_type]['y_test']

            # 预测
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)

            # 计算各项指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            # 存储结果
            results[data_type] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'true_labels': y_test
            }

            # 打印结果
            print(f"准确率 (Accuracy): {accuracy:.4f}")
            print(f"精确率 (Precision): {precision:.4f}")
            print(f"召回率 (Recall): {recall:.4f}")
            print(f"F1分数 (F1-Score): {f1:.4f}")

            # 详细分类报告
            print(f"\n详细分类报告:")
            print(classification_report(y_test, y_pred, zero_division=0))

        self.results = results
        return results

    def plot_comparison(self):
        """绘制两种数据集的性能比较图"""
        if not self.results:
            print("请先训练和评估模型")
            return

        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        scaled_scores = [self.results['scaled'][metric] for metric in metrics]
        unscaled_scores = [self.results['unscaled'][metric] for metric in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width / 2, scaled_scores, width, label='标准化数据', alpha=0.8)
        rects2 = ax.bar(x + width / 2, unscaled_scores, width, label='非标准化数据', alpha=0.8)

        ax.set_xlabel('评估指标')
        ax.set_ylabel('分数')
        ax.set_title('标准化 vs 非标准化数据逻辑回归性能比较')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 1)

        # 在柱子上添加数值标签
        for rects in [rects1, rects2]:
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.3f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    def plot_confusion_matrix(self):
        """绘制混淆矩阵"""
        if not self.results:
            print("请先训练和评估模型")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        for idx, data_type in enumerate(['scaled', 'unscaled']):
            y_true = self.results[data_type]['true_labels']
            y_pred = self.results[data_type]['predictions']

            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
            axes[idx].set_title(f'{data_type} 数据混淆矩阵')
            axes[idx].set_xlabel('预测标签')
            axes[idx].set_ylabel('真实标签')

        plt.tight_layout()
        plt.show()

    def get_feature_importance(self):
        """获取特征重要性（系数）"""
        if not self.models:
            print("请先训练模型")
            return

        print("\n" + "=" * 50)
        print("特征重要性分析")
        print("=" * 50)

        for data_type in ['scaled', 'unscaled']:
            model = self.models[data_type]

            # 获取特征名称（假设有列名）
            try:
                feature_names = model.feature_names_in_
            except:
                feature_names = [f'Feature_{i}' for i in range(len(model.coef_[0]))]

            # 创建特征重要性DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'coefficient': model.coef_[0],
                'abs_coefficient': np.abs(model.coef_[0])
            })

            # 按绝对值排序
            importance_df = importance_df.sort_values('abs_coefficient', ascending=False)

            print(f"\n{data_type} 数据特征重要性（前10个）:")
            print(importance_df.head(10))

            # 保存到文件
            importance_df.to_csv(f'feature_importance_{data_type}.csv', index=False)

    def save_results(self):
        """保存结果到文件"""
        if not self.results:
            print("没有结果可保存")
            return

        # 创建结果目录
        results_dir = 'results'
        os.makedirs(results_dir, exist_ok=True)

        # 保存评估结果
        results_summary = {}
        for data_type in self.results.keys():
            results_summary[data_type] = {
                k: v for k, v in self.results[data_type].items()
                if k not in ['predictions', 'probabilities', 'true_labels']
            }

        results_df = pd.DataFrame(results_summary).T
        results_df.to_csv(os.path.join(results_dir, 'model_performance.csv'))
        print(f"结果已保存到 {os.path.join(results_dir, 'model_performance.csv')}")

    def run_complete_analysis(self):
        """运行完整的分析流程"""
        # 1. 加载数据
        data_dict = self.load_data()
        if data_dict is None:
            return None

        # 2. 准备数据
        datasets = self.prepare_features_target(data_dict)

        # 3. 训练模型
        self.train_models(datasets)

        # 4. 评估模型
        results = self.evaluate_models(datasets)

        # 5. 可视化结果
        self.plot_comparison()
        self.plot_confusion_matrix()

        # 6. 特征重要性分析
        self.get_feature_importance()

        # 7. 保存结果
        self.save_results()

        return results


# 使用示例
if __name__ == "__main__":
    # 创建模型实例，指定数据文件夹
    lr_baseline = LogisticRegressionBaseline(data_folder='processed_data', random_state=42)

    # 运行完整分析
    final_results = lr_baseline.run_complete_analysis()

    if final_results is not None:
        print("\n" + "=" * 50)
        print("最终结果汇总")
        print("=" * 50)

        for data_type in ['scaled', 'unscaled']:
            print(f"\n{data_type.upper()} 数据最终测试结果:")
            for metric, value in final_results[data_type].items():
                if metric not in ['predictions', 'probabilities', 'true_labels']:
                    print(f"{metric}: {value:.4f}")