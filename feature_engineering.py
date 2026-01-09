# feature_engineering.py - 特征工程
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import pickle
import os

print("🚀 开始特征工程...")
print("=" * 60)

# 创建processed文件夹
os.makedirs('data/processed', exist_ok=True)

# 1. 加载数据
print("📥 加载数据...")
train = pd.read_csv('data/raw/train_format1.csv')
test = pd.read_csv('data/raw/test_format1.csv')
user_info = pd.read_csv('data/raw/user_info_format1.csv')

print(f"  训练集: {train.shape}")
print(f"  测试集: {test.shape}")
print(f"  用户信息: {user_info.shape}")

# 2. 处理用户信息
print("\n👤 处理用户信息特征...")
# 处理缺失值
user_info['age_range'] = user_info['age_range'].fillna(0)
user_info['gender'] = user_info['gender'].fillna(0)

# 转换为整数类型
user_info['age_range'] = user_info['age_range'].astype(int)
user_info['gender'] = user_info['gender'].astype(int)

# 创建年龄分段特征
def age_group(age):
    if age == 0:
        return 'unknown'
    elif age <= 2:
        return 'young'
    elif age <= 4:
        return 'middle'
    else:
        return 'old'

user_info['age_group'] = user_info['age_range'].apply(age_group)

# 3. 基础特征：用户-商家对
print("\n🎯 创建基础特征...")
# 合并训练和测试集以便统一处理
train['is_train'] = 1
test['is_train'] = 0
all_data = pd.concat([train.drop('label', axis=1), test], ignore_index=True)

# 用户访问商家数量
user_merchant_count = all_data.groupby('user_id')['merchant_id'].nunique().reset_index()
user_merchant_count.columns = ['user_id', 'user_merchant_count']

# 商家被多少用户访问
merchant_user_count = all_data.groupby('merchant_id')['user_id'].nunique().reset_index()
merchant_user_count.columns = ['merchant_id', 'merchant_user_count']

# 4. 加载用户日志（分块处理，避免内存不足）
print("\n📊 处理用户日志特征（这可能需要几分钟）...")
def extract_enhanced_features(user_log_chunk):
    """提取增强特征"""
    
    # 时间特征
    user_log_chunk['time_stamp'] = pd.to_datetime(user_log_chunk['time_stamp'], unit='s')
    user_log_chunk['month'] = user_log_chunk['time_stamp'].dt.month
    user_log_chunk['day'] = user_log_chunk['time_stamp'].dt.day
    user_log_chunk['hour'] = user_log_chunk['time_stamp'].dt.hour
    
    # 用户活跃度特征
    user_log_chunk['action_type'] = user_log_chunk['action_type'].astype(str)
    
    return user_log_chunk

def create_advanced_features(all_data, user_log):
    """创建高级特征"""
    
    # 1. 时间窗口统计
    last_30_days = user_log[user_log['time_stamp'] > (user_log['time_stamp'].max() - pd.Timedelta(days=30))]
    
    # 2. 购买间隔特征
    user_purchase_times = user_log[user_log['action_type'] == '2'].groupby('user_id')['time_stamp']
    purchase_intervals = user_purchase_times.apply(lambda x: x.sort_values().diff().mean().total_seconds() if len(x) > 1 else 0)
    
    # 3. 行为序列特征
    user_log['action_sequence'] = user_log.groupby('user_id')['action_type'].transform(lambda x: ','.join(x.astype(str)))
    
    # 4. 商家热度特征
    merchant_hotness = user_log.groupby('seller_id').agg({
        'user_id': 'nunique',
        'item_id': 'nunique',
        'action_type': lambda x: (x == '2').sum()  # 购买次数
    })
    
    return all_data
# 先定义特征提取函数
def extract_user_features(user_log_chunk):
    """从用户日志中提取特征"""
    
    # 用户行为统计
    user_action_stats = user_log_chunk.groupby('user_id')['action_type'].agg([
        ('user_total_actions', 'count'),
        ('user_click_count', lambda x: (x == 0).sum()),
        ('user_cart_count', lambda x: (x == 1).sum()),
        ('user_purchase_count', lambda x: (x == 2).sum()),
        ('user_favorite_count', lambda x: (x == 3).sum()),
        ('user_unique_items', lambda x: user_log_chunk.loc[x.index, 'item_id'].nunique()),
        ('user_unique_cats', lambda x: user_log_chunk.loc[x.index, 'cat_id'].nunique()),
        ('user_unique_sellers', lambda x: user_log_chunk.loc[x.index, 'seller_id'].nunique()),
        ('user_unique_brands', lambda x: user_log_chunk.loc[x.index, 'brand_id'].nunique()),
    ]).reset_index()
    
    # 计算比例
    user_action_stats['user_click_ratio'] = user_action_stats['user_click_count'] / user_action_stats['user_total_actions']
    user_action_stats['user_purchase_ratio'] = user_action_stats['user_purchase_count'] / user_action_stats['user_total_actions']
    user_action_stats['user_favorite_ratio'] = user_action_stats['user_favorite_count'] / user_action_stats['user_total_actions']
    
    return user_action_stats

def extract_user_merchant_features(user_log_chunk):
    """提取用户-商家级别的特征"""
    
    # 用户对每个商家的行为
    user_merchant_stats = user_log_chunk.groupby(['user_id', 'seller_id'])['action_type'].agg([
        ('um_total_actions', 'count'),
        ('um_click_count', lambda x: (x == 0).sum()),
        ('um_cart_count', lambda x: (x == 1).sum()),
        ('um_purchase_count', lambda x: (x == 2).sum()),
        ('um_favorite_count', lambda x: (x == 3).sum()),
    ]).reset_index()
    
    # 计算比例
    user_merchant_stats['um_click_ratio'] = user_merchant_stats['um_click_count'] / user_merchant_stats['um_total_actions']
    user_merchant_stats['um_purchase_ratio'] = user_merchant_stats['um_purchase_count'] / user_merchant_stats['um_total_actions']
    
    return user_merchant_stats

# 分块处理用户日志
chunk_size = 500000  # 每次处理50万行
user_features_list = []
user_merchant_features_list = []

# 使用迭代器分块读取
for i, chunk in enumerate(tqdm(pd.read_csv('data/raw/user_log_format1.csv', 
                                          chunksize=chunk_size, 
                                          iterator=True),
                              desc="处理用户日志")):
    
    # 处理缺失值
    chunk['brand_id'] = chunk['brand_id'].fillna(-1)
    
    # 提取特征
    user_features = extract_user_features(chunk)
    user_merchant_features = extract_user_merchant_features(chunk)
    
    user_features_list.append(user_features)
    user_merchant_features_list.append(user_merchant_features)
    

# 合并所有块的特征
print("合并特征...")
user_features_all = pd.concat(user_features_list, ignore_index=True)
user_merchant_features_all = pd.concat(user_merchant_features_list, ignore_index=True)

# 聚合用户特征（同一个用户在不同块中）
user_features_final = user_features_all.groupby('user_id').mean().reset_index()

# 聚合用户-商家特征
user_merchant_features_final = user_merchant_features_all.groupby(['user_id', 'seller_id']).mean().reset_index()

# 重命名seller_id为merchant_id以匹配训练集
user_merchant_features_final = user_merchant_features_final.rename(columns={'seller_id': 'merchant_id'})

print(f"  用户特征: {user_features_final.shape}")
print(f"  用户-商家特征: {user_merchant_features_final.shape}")

# 5. 合并所有特征
print("\n🔗 合并所有特征...")

# 合并用户特征
all_data = all_data.merge(user_features_final, on='user_id', how='left')
all_data = all_data.merge(user_merchant_features_final, on=['user_id', 'merchant_id'], how='left')

# 合并用户信息
all_data = all_data.merge(user_info[['user_id', 'age_range', 'gender', 'age_group']], on='user_id', how='left')

# 合并商家统计特征
all_data = all_data.merge(merchant_user_count, on='merchant_id', how='left')
all_data = all_data.merge(user_merchant_count, on='user_id', how='left')

# 6. 填充缺失值
print("\n🔄 处理缺失值...")
# 数值特征用0填充
numeric_cols = all_data.select_dtypes(include=[np.number]).columns
all_data[numeric_cols] = all_data[numeric_cols].fillna(0)

# 类别特征用'unknown'填充
if 'age_group' in all_data.columns:
    all_data['age_group'] = all_data['age_group'].fillna('unknown')

# 7. 编码类别特征
print("🔢 编码类别特征...")
# 对age_group进行one-hot编码
if 'age_group' in all_data.columns:
    age_dummies = pd.get_dummies(all_data['age_group'], prefix='age')
    all_data = pd.concat([all_data, age_dummies], axis=1)
    all_data = all_data.drop('age_group', axis=1)

# 对gender进行编码（已经是数值型）

# 8. 分离训练集和测试集
print("\n📊 分离训练集和测试集...")
train_features = all_data[all_data['is_train'] == 1].copy()
test_features = all_data[all_data['is_train'] == 0].copy()

# 添加标签
train_features['label'] = train['label'].values

# 删除辅助列
train_features = train_features.drop('is_train', axis=1)
test_features = test_features.drop('is_train', axis=1)

print(f"  训练特征: {train_features.shape}")
print(f"  测试特征: {test_features.shape}")

# 9. 保存特征
print("\n💾 保存特征文件...")
train_features.to_csv('data/processed/train_features.csv', index=False)
test_features.to_csv('data/processed/test_features.csv', index=False)

print("✅ 特征工程完成！")
print(f"  训练特征保存到: data/processed/train_features.csv")
print(f"  测试特征保存到: data/processed/test_features.csv")

# 显示特征信息
print("\n📋 特征列表:")
for i, col in enumerate(train_features.columns, 1):
    if col != 'label':
        print(f"{i:3}. {col}")

print("\n🎯 下一步：运行模型训练")
print("运行: python model_training.py")