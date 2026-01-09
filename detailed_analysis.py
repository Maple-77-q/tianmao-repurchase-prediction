# detailed_analysis.py - 详细数据分析
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("📈 开始详细数据分析...")
print("=" * 60)

# 1. 加载所有数据
data_dir = Path("data/raw")

# 加载训练数据
train = pd.read_csv(data_dir / "train_format1.csv")
print(f"✅ 训练集: {train.shape[0]:,} 行, {train.shape[1]} 列")

# 加载用户日志（先加载前100万行测试）
try:
    user_log = pd.read_csv(data_dir / "user_log_format1.csv", nrows=1000000)
    print(f"✅ 用户日志（前100万行）: {user_log.shape[0]:,} 行, {user_log.shape[1]} 列")
except:
    print("⚠️  用户日志文件较大，可能需要时间加载")

# 加载测试集
test = pd.read_csv(data_dir / "test_format1.csv")
print(f"✅ 测试集: {test.shape[0]:,} 行, {test.shape[1]} 列")

# 加载用户信息
user_info = pd.read_csv(data_dir / "user_info_format1.csv")
print(f"✅ 用户信息: {user_info.shape[0]:,} 行, {user_info.shape[1]} 列")

print("\n" + "=" * 60)

# 2. 详细分析训练集
print("\n🎯 训练集详细分析:")
print("-" * 40)

# 目标变量分布
label_counts = train['label'].value_counts()
label_percent = train['label'].value_counts(normalize=True) * 100

print(f"目标变量分布:")
print(f"  未复购用户 (label=0): {label_counts[0]:,} ({label_percent[0]:.2f}%)")
print(f"  复购用户 (label=1): {label_counts[1]:,} ({label_percent[1]:.2f}%)")
print(f"  复购比例: 1:{label_counts[0]/label_counts[1]:.1f}")

# 唯一用户和商家数量
unique_users = train['user_id'].nunique()
unique_merchants = train['merchant_id'].nunique()
print(f"\n唯一用户数: {unique_users:,}")
print(f"唯一商家数: {unique_merchants:,}")

# 平均每个用户的商家数
avg_merchants_per_user = train.groupby('user_id')['merchant_id'].nunique().mean()
print(f"平均每个用户访问的商家数: {avg_merchants_per_user:.2f}")

print("\n" + "=" * 60)

# 3. 可视化目标变量分布
print("\n📊 可视化分析...")

plt.figure(figsize=(12, 5))

# 子图1：柱状图
plt.subplot(1, 2, 1)
bars = plt.bar(['未复购 (0)', '复购 (1)'], [label_counts[0], label_counts[1]], 
               color=['#ff6b6b', '#4ecdc4'], alpha=0.8)
plt.title('目标变量分布', fontsize=14, fontweight='bold')
plt.ylabel('用户数量', fontsize=12)

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1000,
             f'{int(height):,}', ha='center', va='bottom', fontsize=11)

# 子图2：饼图
plt.subplot(1, 2, 2)
plt.pie([label_counts[0], label_counts[1]], 
        labels=['未复购', '复购'],
        autopct='%1.1f%%',
        colors=['#ff6b6b', '#4ecdc4'],
        startangle=90,
        textprops={'fontsize': 12})
plt.title('目标变量比例', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('target_distribution.png', dpi=150, bbox_inches='tight')
print("✅ 图表已保存: target_distribution.png")
plt.show()

print("\n" + "=" * 60)

# 4. 用户日志分析
print("\n📝 用户日志数据分析:")
print("-" * 40)

print(f"用户日志列名: {', '.join(user_log.columns.tolist())}")
print(f"\n用户日志前3行:")
print(user_log.head(3).to_string())

# 检查行为类型
if 'action_type' in user_log.columns:
    print(f"\n👥 用户行为类型统计:")
    action_counts = user_log['action_type'].value_counts().sort_index()
    
    # 行为类型含义（根据比赛文档）
    action_names = {
        0: '点击',
        1: '加购',
        2: '购买', 
        3: '收藏'
    }
    
    total_actions = len(user_log)
    for action_code, count in action_counts.items():
        action_name = action_names.get(action_code, f'未知({action_code})')
        percentage = (count / total_actions) * 100
        print(f"  {action_code}: {action_name:6} - {count:,}次 ({percentage:.1f}%)")

print("\n" + "=" * 60)

# 5. 用户信息分析
print("\n👤 用户信息数据分析:")
print("-" * 40)

print(f"用户信息列名: {', '.join(user_info.columns.tolist())}")
print(f"\n用户信息前3行:")
print(user_info.head(3).to_string())

# 检查年龄和性别分布
if 'age_range' in user_info.columns:
    print(f"\n📊 年龄分布:")
    age_counts = user_info['age_range'].value_counts().sort_index()
    for age, count in age_counts.items():
        percentage = (count / len(user_info)) * 100
        print(f"  年龄范围 {age}: {count:,}人 ({percentage:.1f}%)")

if 'gender' in user_info.columns:
    print(f"\n👫 性别分布:")
    gender_counts = user_info['gender'].value_counts()
    gender_map = {0: '未知', 1: '男', 2: '女'}
    for gender_code, count in gender_counts.items():
        gender_name = gender_map.get(gender_code, f'未知({gender_code})')
        percentage = (count / len(user_info)) * 100
        print(f"  {gender_name}: {count:,}人 ({percentage:.1f}%)")

print("\n" + "=" * 60)

# 6. 生成数据分析报告
print("\n📋 数据分析报告:")
print("-" * 40)

report = f"""
天池复购预测 - 数据分析报告
{'=' * 40}

1. 数据概况:
   - 训练集: {train.shape[0]:,} 行, {train.shape[1]} 列
   - 测试集: {test.shape[0]:,} 行, {test.shape[1]} 列
   - 用户日志: 约数百万行（需完整加载）
   - 用户信息: {user_info.shape[0]:,} 行, {user_info.shape[1]} 列

2. 目标变量分布:
   - 复购用户 (label=1): {label_counts[1]:,} ({label_percent[1]:.2f}%)
   - 未复购用户 (label=0): {label_counts[0]:,} ({label_percent[0]:.2f}%)
   - 类别不平衡比例: 1:{label_counts[0]/label_counts[1]:.1f}

3. 用户与商家:
   - 唯一用户数: {unique_users:,}
   - 唯一商家数: {unique_merchants:,}
   - 平均每个用户访问商家数: {avg_merchants_per_user:.2f}

4. 下一步工作:
   - 特征工程: 从用户日志提取行为特征
   - 处理类别不平衡问题
   - 训练LightGBM模型
   - 使用交叉验证评估

5. 预计特征方向:
   - 用户行为统计（点击、购买次数等）
   - 时间特征（活跃天数、最近行为等）
   - 商家特征（热门度、复购率等）
   - 用户画像特征（年龄、性别等）
"""

print(report)

# 保存报告
with open('data_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("✅ 详细报告已保存: data_analysis_report.txt")
print("\n🎉 数据分析完成！下一步：特征工程")