import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')
import os
import pickle
from datetime import datetime

print(f"LightGBM版本: {lgb.__version__}")
print("开始模型优化与预测...")

os.makedirs('reports/predictions', exist_ok=True)

print("加载特征数据...")
train = pd.read_csv('data/processed/train_features.csv')
test = pd.read_csv('data/processed/test_features.csv')

print(f"训练集: {train.shape}")
print(f"测试集: {test.shape}")

X = train.drop(['user_id', 'merchant_id', 'label'], axis=1, errors='ignore')
y = train['label']
X_test = test.drop(['user_id', 'merchant_id'], axis=1, errors='ignore')
X_test = X_test[X.columns]

print(f"训练特征: {X.shape}")
print(f"测试特征: {X_test.shape}")

print("\n进行5折交叉验证...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_predictions = np.zeros(len(X))
cv_scores = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
    print(f"训练第{fold}折...")
    
    X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
    y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.01,
        'num_leaves': 127,
        'max_depth': 10,
        'min_child_samples': 10,
        'subsample': 0.7,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.5,
        'reg_lambda': 0.5,
        'scale_pos_weight': 15.4,
        'min_child_weight': 1e-3,
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': -1,
    }
    
    lgb_version = lgb.__version__
    train_kwargs = {
        'params': params,
        'train_set': lgb.Dataset(X_train_fold, y_train_fold),
        'num_boost_round': 800,
    }
    
    if lgb_version >= '4.0.0':
        train_kwargs['callbacks'] = [lgb.log_evaluation(0)]
    else:
        train_kwargs['verbose'] = False
    
    model_fold = lgb.train(**train_kwargs)
    
    val_pred = model_fold.predict(X_val_fold)
    cv_predictions[val_idx] = val_pred
    
    fold_auc = roc_auc_score(y_val_fold, val_pred)
    cv_scores.append(fold_auc)
    print(f"第{fold}折 AUC: {fold_auc:.5f}")

cv_mean = np.mean(cv_scores)
cv_std = np.std(cv_scores)
print(f"\n交叉验证结果: {cv_mean:.5f} (±{cv_std:.5f})")

print("\n训练最终优化模型...")
final_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.02,
    'num_leaves': 63,
    'max_depth': 8,
    'min_child_samples': 15,
    'subsample': 0.75,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.3,
    'reg_lambda': 0.3,
    'scale_pos_weight': 15.4,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': -1,
}

print("使用早停法确定最佳迭代次数...")
X_train_final, X_val_final, y_train_final, y_val_final = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

lgb_train_final = lgb.Dataset(X_train_final, y_train_final)
lgb_val_final = lgb.Dataset(X_val_final, y_val_final, reference=lgb_train_final)

train_kwargs = {
    'params': final_params,
    'train_set': lgb_train_final,
    'num_boost_round': 1000,
    'valid_sets': [lgb_train_final, lgb_val_final],
    'valid_names': ['train', 'val'],
    'callbacks': [lgb.early_stopping(50)],
}

if lgb_version >= '4.0.0':
    train_kwargs['callbacks'].append(lgb.log_evaluation(0))
else:
    train_kwargs['verbose'] = False

final_model = lgb.train(**train_kwargs)
best_iteration = final_model.best_iteration
print(f"最佳迭代次数: {best_iteration}")

print("在整个训练集上重新训练...")
train_kwargs_full = {
    'params': final_params,
    'train_set': lgb.Dataset(X, y),
    'num_boost_round': best_iteration,
}

if lgb_version < '4.0.0':
    train_kwargs_full['verbose'] = False
else:
    train_kwargs_full['callbacks'] = [lgb.log_evaluation(0)]

final_model_full = lgb.train(**train_kwargs_full)

print("\n保存优化后的模型...")
model_path = 'models/lgbm_optimized_v2.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(final_model_full, f)
print(f"模型保存到: {model_path}")

print("\n对测试集进行预测...")
test_predictions = final_model_full.predict(X_test)

print("\n创建优化后的提交文件...")
submission_optimized = pd.DataFrame({
    'user_id': test['user_id'],
    'merchant_id': test['merchant_id'],
    'prob': test_predictions
})

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
submission_path = f'data/submissions/submission_optimized_{timestamp}.csv'
submission_optimized.to_csv(submission_path, index=False)
print(f"提交文件保存到: {submission_path}")

print("\n预测结果详细分析")
print(f"最小值: {test_predictions.min():.4f}")
print(f"最大值: {test_predictions.max():.4f}")
print(f"平均值: {test_predictions.mean():.4f}")
print(f"中位数: {np.median(test_predictions):.4f}")

bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
hist, bin_edges = np.histogram(test_predictions, bins=bins)

print("\n概率分布:")
for i in range(len(bins)-1):
    count = hist[i]
    percentage = (count / len(test_predictions)) * 100
    print(f"{bins[i]:.1f}-{bins[i+1]:.1f}: {count:7,d} ({percentage:5.1f}%)")

report_content = f"""
天池复购预测 - 模型优化报告
生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*50}

1. 优化前成绩:
   - 天池平台分数: 0.6138
   - 本地验证AUC: 0.60795

2. 交叉验证结果:
   - 平均AUC: {cv_mean:.5f}
   - 标准差: {cv_std:.5f}

3. 文件输出:
   - 优化模型: models/lgbm_optimized_v2.pkl
   - 提交文件: {submission_path}

4. 环境信息:
   - LightGBM版本: {lgb_version}
   - 训练数据: {X.shape}
   - 测试数据: {X_test.shape}
"""

print(report_content)

report_path = 'reports/predictions/optimization_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report_content)
print(f"优化报告已保存: {report_path}")

print("\n提交文件检查")
try:
    submission_check = pd.read_csv(submission_path)
    print(f"文件读取成功: {submission_check.shape}")
    print(f"列名: {submission_check.columns.tolist()}")
    print(f"概率范围: {submission_check['prob'].min():.4f} - {submission_check['prob'].max():.4f}")
    
    nan_count = submission_check['prob'].isna().sum()
    inf_count = np.isinf(submission_check['prob']).sum()
    print(f"缺失值: {nan_count}, 无穷值: {inf_count}")
    
    if nan_count == 0 and inf_count == 0:
        print("提交文件格式正确，可以上传到天池平台！")
    else:
        print("提交文件存在异常值，请检查！")
        
except Exception as e:
    print(f"文件检查失败: {e}")