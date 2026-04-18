"""
游戏新用户数据分析系统
功能：模拟手游新用户数据，分析留存率、付费率、ARPU/ARPPU等指标
作者：AI Assistant
日期：2026-04-18
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 常量配置 ====================
TOTAL_USERS = 50000  # 总用户数
DATE_START = datetime(2026, 2, 1)  # 数据起始日期
DATE_END = datetime(2026, 3, 31)   # 数据结束日期（近2个月）

# 付费点类型及价格配置
PAYMENT_POINTS = {
    '月卡': {'price': 30, 'weight': 0.35},
    '礼包': {'price': 68, 'weight': 0.25},
    '道具': {'price': 12, 'weight': 0.25},
    '皮肤': {'price': 128, 'weight': 0.15}
}

# 留存率基准（用于模拟真实数据）
RETENTION_RATES = {
    1: 0.45,   # 次日留存
    7: 0.25,   # 7日留存
    30: 0.12   # 30日留存
}

# ==================== 1. 数据生成模块 ====================

def generate_user_data(n_users=TOTAL_USERS, start_date=DATE_START, end_date=DATE_END):
    """
    生成模拟用户数据
    
    参数:
        n_users: 用户数量
        start_date: 起始日期
        end_date: 结束日期
    
    返回:
        DataFrame: 包含用户ID、注册日期、最后登录日期、付费日期、付费金额、付费点、首次登录时长
    """
    print("=" * 60)
    print("正在生成用户数据...")
    print("=" * 60)
    
    data = []
    date_range = (end_date - start_date).days
    
    for i in range(n_users):
        # 用户ID
        user_id = f"USER_{i+1:06d}"
        
        # 注册日期（均匀分布在2个月内）
        register_days_offset = random.randint(0, date_range)
        register_date = start_date + timedelta(days=register_days_offset)
        
        # 模拟留存行为
        last_login_date = register_date
        
        # 计算注册后剩余可用天数
        remaining_days = date_range - register_days_offset
        
        # 根据留存概率决定最后登录日期
        if random.random() < RETENTION_RATES[30] and remaining_days >= 30:
            # 30日留存用户
            max_days = min(60, remaining_days)
            last_login_date = register_date + timedelta(days=random.randint(30, max_days))
        elif random.random() < RETENTION_RATES[7] / (1 - RETENTION_RATES[30]) and remaining_days >= 7:
            # 7日留存用户
            max_days = min(29, remaining_days)
            last_login_date = register_date + timedelta(days=random.randint(7, max_days))
        elif random.random() < RETENTION_RATES[1] / (1 - RETENTION_RATES[30] - RETENTION_RATES[7]) and remaining_days >= 1:
            # 次日留存用户
            max_days = min(6, remaining_days)
            last_login_date = register_date + timedelta(days=random.randint(1, max_days))
        else:
            # 流失用户（当天或次日流失）
            last_login_date = register_date + timedelta(days=random.randint(0, 1))
        
        # 确保最后登录日期不超过数据截止日期
        last_login_date = min(last_login_date, end_date)
        
        # 付费行为模拟（付费率约8-12%）
        is_payer = random.random() < 0.10
        pay_date = None
        pay_amount = 0
        pay_point = None
        
        if is_payer and last_login_date > register_date:
            # 付费日期在注册后、最后登录前
            days_to_pay = random.randint(1, (last_login_date - register_date).days)
            pay_date = register_date + timedelta(days=days_to_pay)
            
            # 选择付费点
            points = list(PAYMENT_POINTS.keys())
            weights = [PAYMENT_POINTS[p]['weight'] for p in points]
            pay_point = random.choices(points, weights=weights)[0]
            
            # 付费金额（基础价格 ± 20% 浮动）
            base_price = PAYMENT_POINTS[pay_point]['price']
            pay_amount = round(base_price * random.uniform(0.8, 1.2), 2)
        
        # 首次登录时长（分钟）- 留存用户通常时长更长
        days_active = (last_login_date - register_date).days
        if days_active >= 30:
            first_session_minutes = random.randint(30, 120)
        elif days_active >= 7:
            first_session_minutes = random.randint(15, 60)
        elif days_active >= 1:
            first_session_minutes = random.randint(5, 30)
        else:
            first_session_minutes = random.randint(1, 10)
        
        data.append({
            '用户ID': user_id,
            '注册日期': register_date,
            '最后登录日期': last_login_date,
            '付费日期': pay_date,
            '付费金额': pay_amount,
            '付费点': pay_point,
            '首次登录时长': first_session_minutes
        })
    
    df = pd.DataFrame(data)
    print(f"✓ 成功生成 {len(df)} 条用户数据")
    return df


# ==================== 2. 数据清洗模块 ====================

def clean_data(df):
    """
    清洗数据，处理缺失值、异常值和重复记录
    
    参数:
        df: 原始DataFrame
    
    返回:
        DataFrame: 清洗后的数据
    """
    print("\n" + "=" * 60)
    print("开始数据清洗...")
    print("=" * 60)
    
    original_count = len(df)
    print(f"原始数据量: {original_count}")
    
    # 2.1 处理重复记录
    duplicates = df.duplicated(subset=['用户ID']).sum()
    df = df.drop_duplicates(subset=['用户ID'], keep='first')
    print(f"✓ 删除重复记录: {duplicates} 条")
    
    # 2.2 处理缺失值
    # 付费相关字段允许缺失（未付费用户）
    # 检查关键字段缺失
    critical_missing = df[['用户ID', '注册日期', '最后登录日期']].isnull().sum().sum()
    df = df.dropna(subset=['用户ID', '注册日期', '最后登录日期'])
    print(f"✓ 删除关键字段缺失记录: {critical_missing} 条")
    
    # 2.3 处理异常值
    # 异常1: 付费金额 < 0
    negative_pay = (df['付费金额'] < 0).sum()
    df.loc[df['付费金额'] < 0, '付费金额'] = 0
    df.loc[df['付费金额'] < 0, '付费日期'] = None
    df.loc[df['付费金额'] < 0, '付费点'] = None
    print(f"✓ 修正负付费金额: {negative_pay} 条")
    
    # 异常2: 最后登录日期早于注册日期
    invalid_dates = (df['最后登录日期'] < df['注册日期']).sum()
    df.loc[df['最后登录日期'] < df['注册日期'], '最后登录日期'] = df.loc[df['最后登录日期'] < df['注册日期'], '注册日期']
    print(f"✓ 修正无效登录日期: {invalid_dates} 条")
    
    # 异常3: 付费日期早于注册日期或晚于最后登录日期
    invalid_pay_dates = df[
        (df['付费日期'].notna()) & 
        ((df['付费日期'] < df['注册日期']) | (df['付费日期'] > df['最后登录日期']))
    ].shape[0]
    mask = (df['付费日期'].notna()) & ((df['付费日期'] < df['注册日期']) | (df['付费日期'] > df['最后登录日期']))
    df.loc[mask, '付费日期'] = None
    df.loc[mask, '付费金额'] = 0
    df.loc[mask, '付费点'] = None
    print(f"✓ 修正无效付费日期: {invalid_pay_dates} 条")
    
    # 异常4: 首次登录时长为负或过大
    invalid_session = (df['首次登录时长'] < 0).sum()
    df.loc[df['首次登录时长'] < 0, '首次登录时长'] = 0
    print(f"✓ 修正负登录时长: {invalid_session} 条")
    
    # 异常5: 付费金额>0但付费点为空，或付费点不为空但金额<=0
    inconsistent_pay = df[
        ((df['付费金额'] > 0) & (df['付费点'].isna())) | 
        ((df['付费点'].notna()) & (df['付费金额'] <= 0))
    ].shape[0]
    df.loc[df['付费金额'] <= 0, '付费点'] = None
    df.loc[df['付费金额'] <= 0, '付费日期'] = None
    print(f"✓ 修正付费信息不一致: {inconsistent_pay} 条")
    
    cleaned_count = len(df)
    print(f"\n清洗后数据量: {cleaned_count}")
    print(f"删除/修正记录数: {original_count - cleaned_count}")
    
    return df


# ==================== 3. 统计分析模块 ====================

def calculate_retention(df):
    """
    计算次日/7日/30日留存率
    
    参数:
        df: 清洗后的DataFrame
    
    返回:
        DataFrame: 各注册周的留存率数据
    """
    print("\n" + "=" * 60)
    print("计算留存率...")
    print("=" * 60)
    
    # 添加注册周字段
    df['注册周'] = df['注册日期'].apply(lambda x: x.strftime('%Y-W%W'))
    
    # 计算每个用户的活跃天数
    df['活跃天数'] = (df['最后登录日期'] - df['注册日期']).dt.days
    
    # 判断留存
    df['次日留存'] = df['活跃天数'] >= 1
    df['7日留存'] = df['活跃天数'] >= 7
    df['30日留存'] = df['活跃天数'] >= 30
    
    # 按注册周分组统计
    retention_stats = df.groupby('注册周').agg({
        '用户ID': 'count',
        '次日留存': 'sum',
        '7日留存': 'sum',
        '30日留存': 'sum'
    }).reset_index()
    
    retention_stats.columns = ['注册周', '新增用户', '次日留存用户', '7日留存用户', '30日留存用户']
    
    # 计算留存率
    retention_stats['次日留存率'] = (retention_stats['次日留存用户'] / retention_stats['新增用户'] * 100).round(2)
    retention_stats['7日留存率'] = (retention_stats['7日留存用户'] / retention_stats['新增用户'] * 100).round(2)
    retention_stats['30日留存率'] = (retention_stats['30日留存用户'] / retention_stats['新增用户'] * 100).round(2)
    
    # 取近8周数据
    retention_stats = retention_stats.tail(8).reset_index(drop=True)
    
    print("✓ 留存率计算完成")
    print(retention_stats[['注册周', '新增用户', '次日留存率', '7日留存率', '30日留存率']])
    
    return retention_stats


def calculate_payment_metrics(df):
    """
    计算付费相关指标：付费率、ARPU、ARPPU
    
    参数:
        df: 清洗后的DataFrame
    
    返回:
        DataFrame: 各注册周的付费指标
    """
    print("\n" + "=" * 60)
    print("计算付费指标...")
    print("=" * 60)
    
    # 标记付费用户
    df['是否付费'] = df['付费金额'] > 0
    
    # 按注册周分组统计
    payment_stats = df.groupby('注册周').agg({
        '用户ID': 'count',
        '是否付费': 'sum',
        '付费金额': 'sum'
    }).reset_index()
    
    payment_stats.columns = ['注册周', '总用户数', '付费用户数', '总付费金额']
    
    # 计算指标
    payment_stats['付费率'] = (payment_stats['付费用户数'] / payment_stats['总用户数'] * 100).round(2)
    payment_stats['ARPU'] = (payment_stats['总付费金额'] / payment_stats['总用户数']).round(2)
    payment_stats['ARPPU'] = (payment_stats['总付费金额'] / payment_stats['付费用户数'].replace(0, np.nan)).round(2)
    payment_stats['ARPPU'] = payment_stats['ARPPU'].fillna(0)
    
    # 取近8周数据
    payment_stats = payment_stats.tail(8).reset_index(drop=True)
    
    print("✓ 付费指标计算完成")
    print(payment_stats[['注册周', '付费率', 'ARPU', 'ARPPU']])
    
    return payment_stats


def analyze_payment_points(df):
    """
    分析付费点数据
    
    参数:
        df: 清洗后的DataFrame
    
    返回:
        DataFrame: 各付费点的销售数据
    """
    print("\n" + "=" * 60)
    print("分析付费点数据...")
    print("=" * 60)
    
    # 过滤付费用户
    pay_df = df[df['付费金额'] > 0].copy()
    
    # 按付费点分组统计
    point_stats = pay_df.groupby('付费点').agg({
        '用户ID': 'count',
        '付费金额': 'sum'
    }).reset_index()
    
    point_stats.columns = ['付费点', '付费次数', '销售额']
    
    # 计算销售额占比
    total_revenue = point_stats['销售额'].sum()
    point_stats['销售额占比'] = (point_stats['销售额'] / total_revenue * 100).round(2)
    
    # 按销售额排序
    point_stats = point_stats.sort_values('销售额', ascending=False).reset_index(drop=True)
    
    print("✓ 付费点分析完成")
    print(point_stats)
    
    return point_stats


def analyze_session_duration(df):
    """
    分析留存用户与流失用户的首次登录时长对比
    
    参数:
        df: 清洗后的DataFrame
    
    返回:
        dict: 留存与流失用户的时长统计
    """
    print("\n" + "=" * 60)
    print("分析首次登录时长...")
    print("=" * 60)
    
    # 定义留存用户（7日及以上）
    retained_users = df[df['活跃天数'] >= 7]['首次登录时长']
    churned_users = df[df['活跃天数'] < 7]['首次登录时长']
    
    result = {
        '留存用户': {
            '用户数': len(retained_users),
            '平均时长': retained_users.mean().round(2),
            '中位数': retained_users.median().round(2),
            '最大时长': retained_users.max()
        },
        '流失用户': {
            '用户数': len(churned_users),
            '平均时长': churned_users.mean().round(2),
            '中位数': churned_users.median().round(2),
            '最大时长': churned_users.max()
        }
    }
    
    print("✓ 首次登录时长分析完成")
    print(f"留存用户平均首次登录时长: {result['留存用户']['平均时长']} 分钟")
    print(f"流失用户平均首次登录时长: {result['流失用户']['平均时长']} 分钟")
    
    return result


# ==================== 4. 可视化模块 ====================

def plot_retention_trend(retention_df, save_path='retention_trend.png'):
    """
    绘制留存率趋势折线图
    
    参数:
        retention_df: 留存率数据
        save_path: 保存路径
    """
    print("\n" + "=" * 60)
    print("绘制留存率趋势图...")
    print("=" * 60)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(retention_df))
    weeks = retention_df['注册周'].tolist()
    
    # 绘制三条线
    ax.plot(x, retention_df['次日留存率'], marker='o', linewidth=2, 
            markersize=8, label='次日留存率', color='#2E86AB')
    ax.plot(x, retention_df['7日留存率'], marker='s', linewidth=2, 
            markersize=8, label='7日留存率', color='#A23B72')
    ax.plot(x, retention_df['30日留存率'], marker='^', linewidth=2, 
            markersize=8, label='30日留存率', color='#F18F01')
    
    # 添加数值标签
    for i, (d1, d7, d30) in enumerate(zip(retention_df['次日留存率'], 
                                           retention_df['7日留存率'], 
                                           retention_df['30日留存率'])):
        ax.annotate(f'{d1}%', (i, d1), textcoords="offset points", 
                   xytext=(0, 10), ha='center', fontsize=9)
        ax.annotate(f'{d7}%', (i, d7), textcoords="offset points", 
                   xytext=(0, 10), ha='center', fontsize=9)
        ax.annotate(f'{d30}%', (i, d30), textcoords="offset points", 
                   xytext=(0, 10), ha='center', fontsize=9)
    
    ax.set_xlabel('注册周', fontsize=12)
    ax.set_ylabel('留存率 (%)', fontsize=12)
    ax.set_title('近8周留存率趋势', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(weeks, rotation=45)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 留存率趋势图已保存: {save_path}")
    plt.close()


def plot_payment_comparison(payment_df, save_path='payment_comparison.png'):
    """
    绘制付费率与ARPPU对比分组柱状图
    
    参数:
        payment_df: 付费指标数据
        save_path: 保存路径
    """
    print("\n" + "=" * 60)
    print("绘制付费指标对比图...")
    print("=" * 60)
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(payment_df))
    width = 0.35
    weeks = payment_df['注册周'].tolist()
    
    # 付费率柱状图（左Y轴）
    bars1 = ax1.bar(x - width/2, payment_df['付费率'], width, 
                    label='付费率 (%)', color='#4CAF50', alpha=0.8)
    ax1.set_xlabel('注册周', fontsize=12)
    ax1.set_ylabel('付费率 (%)', fontsize=12, color='#4CAF50')
    ax1.tick_params(axis='y', labelcolor='#4CAF50')
    ax1.set_ylim(0, max(payment_df['付费率']) * 1.5)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, color='#4CAF50')
    
    # ARPPU柱状图（右Y轴）
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, payment_df['ARPPU'], width, 
                    label='ARPPU (元)', color='#FF9800', alpha=0.8)
    ax2.set_ylabel('ARPPU (元)', fontsize=12, color='#FF9800')
    ax2.tick_params(axis='y', labelcolor='#FF9800')
    ax2.set_ylim(0, max(payment_df['ARPPU']) * 1.5)
    
    # 添加数值标签
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, color='#FF9800')
    
    ax1.set_title('近8周付费率 × ARPPU 对比', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(weeks, rotation=45)
    
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 付费指标对比图已保存: {save_path}")
    plt.close()


def plot_payment_points_pie(point_df, save_path='payment_points_pie.png'):
    """
    绘制付费点销售额占比饼图
    
    参数:
        point_df: 付费点数据
        save_path: 保存路径
    """
    print("\n" + "=" * 60)
    print("绘制付费点占比饼图...")
    print("=" * 60)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 颜色配置
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # 绘制饼图
    wedges, texts, autotexts = ax.pie(
        point_df['销售额占比'],
        labels=point_df['付费点'],
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        explode=[0.02] * len(point_df),
        shadow=True
    )
    
    # 设置字体大小
    for text in texts:
        text.set_fontsize(12)
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    ax.set_title('付费点销售额占比', fontsize=14, fontweight='bold')
    
    # 添加图例
    legend_labels = [f"{row['付费点']}: ¥{row['销售额']:.0f}" 
                     for _, row in point_df.iterrows()]
    ax.legend(wedges, legend_labels, title="销售额", loc="center left", 
              bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 付费点占比饼图已保存: {save_path}")
    plt.close()


def plot_funnel(df, save_path='funnel_chart.png'):
    """
    绘制新用户转化漏斗图（使用barh实现）
    
    参数:
        df: 用户数据
        save_path: 保存路径
    """
    print("\n" + "=" * 60)
    print("绘制转化漏斗图...")
    print("=" * 60)
    
    # 计算各阶段用户数
    total_users = len(df)
    day1_retained = df[df['活跃天数'] >= 1].shape[0]
    day7_retained = df[df['活跃天数'] >= 7].shape[0]
    day30_retained = df[df['活跃天数'] >= 30].shape[0]
    first_payers = df[df['付费金额'] > 0].shape[0]
    
    # 漏斗数据
    stages = ['新用户注册', '次日留存', '7日留存', '30日留存', '首次付费']
    values = [total_users, day1_retained, day7_retained, day30_retained, first_payers]
    
    # 计算转化率
    conversion_rates = [100] + [round(v / values[i] * 100, 1) 
                                 for i, v in enumerate(values[1:])]
    
    # 颜色渐变
    colors = ['#3498db', '#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 计算条形宽度（漏斗效果）
    max_val = max(values)
    widths = [v / max_val * 0.8 for v in values]
    
    # 绘制水平条形图（漏斗）
    y_pos = np.arange(len(stages))
    
    for i, (stage, value, width, color, rate) in enumerate(zip(stages, values, widths, colors, conversion_rates)):
        # 计算居中位置
        left = (1 - width) / 2
        
        # 绘制条形
        bar = ax.barh(i, width, left=left, height=0.6, 
                      color=color, alpha=0.8, edgecolor='white', linewidth=2)
        
        # 添加数值标签（条形内部）
        ax.text(0.5, i, f'{value:,}', ha='center', va='center', 
                fontsize=14, fontweight='bold', color='white')
        
        # 添加阶段标签（左侧）
        ax.text(-0.05, i, stage, ha='right', va='center', 
                fontsize=12, fontweight='bold')
        
        # 添加转化率标签（右侧）
        if i > 0:
            ax.text(1.05, i, f'转化率: {rate}%', ha='left', va='center', 
                    fontsize=10, color='#666')
    
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylim(-0.5, len(stages) - 0.5)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    ax.set_title('新用户转化漏斗', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 转化漏斗图已保存: {save_path}")
    plt.close()


# ==================== 主程序 ====================

def main():
    """
    主程序入口
    """
    print("\n" + "=" * 60)
    print("游戏新用户数据分析系统")
    print("=" * 60)
    
    # 设置随机种子以保证结果可复现
    random.seed(42)
    np.random.seed(42)
    
    # 1. 生成数据
    raw_data = generate_user_data()
    
    # 2. 清洗数据
    clean_df = clean_data(raw_data)
    
    # 3. 统计分析
    retention_stats = calculate_retention(clean_df)
    payment_stats = calculate_payment_metrics(clean_df)
    point_stats = analyze_payment_points(clean_df)
    session_analysis = analyze_session_duration(clean_df)
    
    # 4. 可视化
    plot_retention_trend(retention_stats)
    plot_payment_comparison(payment_stats)
    plot_payment_points_pie(point_stats)
    plot_funnel(clean_df)
    
    # 5. 输出汇总报告
    print("\n" + "=" * 60)
    print("数据分析报告汇总")
    print("=" * 60)
    
    print("\n【留存率分析】")
    avg_d1 = retention_stats['次日留存率'].mean()
    avg_d7 = retention_stats['7日留存率'].mean()
    avg_d30 = retention_stats['30日留存率'].mean()
    print(f"  平均次日留存率: {avg_d1:.2f}%")
    print(f"  平均7日留存率: {avg_d7:.2f}%")
    print(f"  平均30日留存率: {avg_d30:.2f}%")
    
    print("\n【付费指标分析】")
    avg_pay_rate = payment_stats['付费率'].mean()
    avg_arpu = payment_stats['ARPU'].mean()
    avg_arppu = payment_stats['ARPPU'].mean()
    total_revenue = payment_stats['总付费金额'].sum()
    print(f"  平均付费率: {avg_pay_rate:.2f}%")
    print(f"  平均ARPU: ¥{avg_arpu:.2f}")
    print(f"  平均ARPPU: ¥{avg_arppu:.2f}")
    print(f"  总营收: ¥{total_revenue:,.2f}")
    
    print("\n【付费点分析】")
    for _, row in point_stats.iterrows():
        print(f"  {row['付费点']}: 销售额 ¥{row['销售额']:,.2f} ({row['销售额占比']}%)")
    
    print("\n【首次登录时长分析】")
    print(f"  留存用户平均时长: {session_analysis['留存用户']['平均时长']:.2f} 分钟")
    print(f"  流失用户平均时长: {session_analysis['流失用户']['平均时长']:.2f} 分钟")
    
    print("\n" + "=" * 60)
    print("分析完成！所有图表已保存为PNG格式（300dpi）")
    print("=" * 60)
    
    return clean_df, retention_stats, payment_stats, point_stats


if __name__ == "__main__":
    main()
