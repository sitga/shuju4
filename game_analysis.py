# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_user_data(n_users=50000):
    np.random.seed(42)
    random.seed(42)
    
    end_date = datetime(2026, 4, 1)
    start_date = end_date - timedelta(days=60)
    
    user_ids = [f'USER_{i:06d}' for i in range(1, n_users + 1)]
    
    date_range = (end_date - start_date).days
    register_days = np.random.randint(0, date_range, n_users)
    register_dates = [start_date + timedelta(days=int(d)) for d in register_days]
    
    retention_probs = np.random.beta(2, 5, n_users)
    max_days_since_register = [(end_date - rd).days for rd in register_dates]
    last_login_offsets = [min(int(p * md), md) for p, md in zip(retention_probs, max_days_since_register)]
    last_login_dates = [rd + timedelta(days=offset) for rd, offset in zip(register_dates, last_login_offsets)]
    
    payment_probs = np.random.beta(0.8, 8, n_users)
    has_paid = np.random.random(n_users) < payment_probs
    
    payment_dates = []
    payment_amounts = []
    payment_points = []
    payment_points_list = ['月卡', '礼包', '道具', '皮肤']
    payment_weights = [0.35, 0.30, 0.25, 0.10]
    amount_ranges = {'月卡': (25, 30), '礼包': (50, 200), '道具': (5, 50), '皮肤': (88, 168)}
    
    for i in range(n_users):
        if has_paid[i]:
            days_since_register = max(1, max_days_since_register[i] // 2)
            pay_offset = np.random.randint(0, days_since_register)
            pay_date = register_dates[i] + timedelta(days=pay_offset)
            payment_dates.append(pay_date)
            
            point = random.choices(payment_points_list, weights=payment_weights)[0]
            payment_points.append(point)
            
            min_amt, max_amt = amount_ranges[point]
            payment_amounts.append(round(np.random.uniform(min_amt, max_amt), 2))
        else:
            payment_dates.append(None)
            payment_amounts.append(None)
            payment_points.append(None)
    
    first_login_minutes = np.random.exponential(25, n_users)
    first_login_minutes = np.clip(first_login_minutes, 1, 180)
    
    df = pd.DataFrame({
        '用户ID': user_ids,
        '注册日期': register_dates,
        '最后登录日期': last_login_dates,
        '付费日期': payment_dates,
        '付费金额': payment_amounts,
        '付费点': payment_points,
        '首次登录时长(分钟)': first_login_minutes.round(1)
    })
    
    df.loc[np.random.choice(n_users, 500), '付费金额'] = np.nan
    df.loc[np.random.choice(n_users, 100), '付费金额'] = -np.random.random(100) * 50
    df.loc[np.random.choice(n_users, 100), '最后登录日期'] = [register_dates[i] - timedelta(days=5) for i in np.random.choice(n_users, 100)]
    df = pd.concat([df, df.sample(200)], ignore_index=True)
    
    return df

def clean_data(df):
    print("=" * 50)
    print("数据清洗前统计:")
    print(f"总记录数: {len(df)}")
    print(f"缺失值:\n{df.isnull().sum()}")
    
    df_clean = df.drop_duplicates(subset=['用户ID'], keep='first')
    print(f"\n删除重复记录: {len(df) - len(df_clean)} 条")
    
    df_clean = df_clean[df_clean['最后登录日期'] >= df_clean['注册日期']]
    print(f"删除登录日期异常记录: {len(df) - len(df_clean) - (len(df) - len(df_clean))} 条")
    
    df_clean.loc[(df_clean['付费金额'] < 0) & df_clean['付费金额'].notna(), '付费金额'] = np.nan
    print(f"处理付费金额异常记录")
    
    print(f"\n数据清洗后记录数: {len(df_clean)}")
    print("=" * 50)
    
    return df_clean

def calculate_retention(df):
    df['注册周'] = df['注册日期'].dt.to_period('W')
    df['次日留存'] = (df['最后登录日期'] >= df['注册日期'] + timedelta(days=1)).astype(int)
    df['7日留存'] = (df['最后登录日期'] >= df['注册日期'] + timedelta(days=7)).astype(int)
    df['30日留存'] = (df['最后登录日期'] >= df['注册日期'] + timedelta(days=30)).astype(int)
    
    retention_by_week = df.groupby('注册周').agg({
        '用户ID': 'count',
        '次日留存': 'mean',
        '7日留存': 'mean',
        '30日留存': 'mean'
    }).rename(columns={'用户ID': '注册人数'})
    
    retention_by_week[['次日留存', '7日留存', '30日留存']] = retention_by_week[['次日留存', '7日留存', '30日留存']].round(4) * 100
    
    return retention_by_week.tail(8)

def calculate_payment_metrics(df):
    df['注册周'] = df['注册日期'].dt.to_period('W')
    paid_users = df[df['付费金额'].notna() & (df['付费金额'] > 0)]
    
    payment_by_week = df.groupby('注册周').agg({
        '用户ID': 'count',
        '付费金额': 'sum'
    }).rename(columns={'用户ID': '注册人数', '付费金额': '总收入'})
    
    paid_count_by_week = paid_users.groupby('注册周')['用户ID'].count()
    payment_by_week['付费人数'] = paid_count_by_week
    payment_by_week['付费率'] = (payment_by_week['付费人数'] / payment_by_week['注册人数'] * 100).round(2)
    payment_by_week['ARPU'] = (payment_by_week['总收入'] / payment_by_week['注册人数']).round(2)
    payment_by_week['ARPPU'] = (payment_by_week['总收入'] / payment_by_week['付费人数']).round(2)
    
    return payment_by_week.tail(8), paid_users

def analyze_payment_points(paid_users):
    point_stats = paid_users.groupby('付费点').agg({
        '用户ID': 'count',
        '付费金额': 'sum'
    }).rename(columns={'用户ID': '销量', '付费金额': '销售额'})
    
    point_stats = point_stats.sort_values('销售额', ascending=False)
    point_stats['销售额占比'] = (point_stats['销售额'] / point_stats['销售额'].sum() * 100).round(2)
    
    return point_stats

def analyze_login_duration(df):
    df['用户类型'] = np.where(df['7日留存'] == 1, '留存用户', '流失用户')
    duration_stats = df.groupby('用户类型')['首次登录时长(分钟)'].agg(['mean', 'median', 'count']).round(2)
    return duration_stats

def plot_retention_trend(retention_data):
    plt.figure(figsize=(12, 6), dpi=300)
    x = range(len(retention_data))
    week_labels = [str(w)[-6:].replace('/', '.') for w in retention_data.index.astype(str)]
    
    plt.plot(x, retention_data['次日留存'], marker='o', linewidth=2, label='次日留存', color='#FF6B6B')
    plt.plot(x, retention_data['7日留存'], marker='s', linewidth=2, label='7日留存', color='#4ECDC4')
    plt.plot(x, retention_data['30日留存'], marker='^', linewidth=2, label='30日留存', color='#45B7D1')
    
    plt.xlabel('注册周')
    plt.ylabel('留存率 (%)')
    plt.title('近8周用户留存率趋势')
    plt.xticks(x, week_labels, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('retention_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成: retention_trend.png")

def plot_payment_metrics(payment_data):
    fig, ax1 = plt.subplots(figsize=(12, 6), dpi=300)
    x = np.arange(len(payment_data))
    width = 0.35
    week_labels = [str(w)[-6:].replace('/', '.') for w in payment_data.index.astype(str)]
    
    bars1 = ax1.bar(x - width/2, payment_data['付费率'], width, label='付费率(%)', color='#FF9F43', alpha=0.8)
    ax1.set_xlabel('注册周')
    ax1.set_ylabel('付费率 (%)', color='#FF9F43')
    ax1.tick_params(axis='y', labelcolor='#FF9F43')
    
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, payment_data['ARPPU'], width, label='ARPPU(元)', color='#5F27CD', alpha=0.8)
    ax2.set_ylabel('ARPPU (元)', color='#5F27CD')
    ax2.tick_params(axis='y', labelcolor='#5F27CD')
    
    plt.xticks(x, week_labels, rotation=45)
    plt.title('近8周付费率与ARPPU对比')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig('payment_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成: payment_metrics.png")

def plot_payment_points(point_stats):
    plt.figure(figsize=(10, 8), dpi=300)
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    wedges, texts, autotexts = plt.pie(
        point_stats['销售额占比'],
        labels=point_stats.index,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90
    )
    
    plt.title('各付费点销售额占比')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('payment_points.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成: payment_points.png")

def plot_funnel(df):
    total_users = len(df)
    day1_retention = df['次日留存'].sum()
    day7_retention = df['7日留存'].sum()
    day30_retention = df['30日留存'].sum()
    first_paid = df[df['付费金额'].notna() & (df['付费金额'] > 0)]['用户ID'].nunique()
    
    stages = ['新用户注册', '次日留存', '7日留存', '30日留存', '首次付费']
    values = [total_users, day1_retention, day7_retention, day30_retention, first_paid]
    colors = ['#54A0FF', '#5F27CD', '#FF6B6B', '#FF9F43', '#10AC84']
    
    y_pos = np.arange(len(stages))
    
    plt.figure(figsize=(12, 8), dpi=300)
    bars = plt.barh(y_pos, values, color=colors, alpha=0.7)
    
    for i, (bar, value) in enumerate(zip(bars, values)):
        width = bar.get_width()
        rate = value / total_users * 100
        plt.text(width + total_users * 0.01, bar.get_y() + bar.get_height()/2,
                 f'{value:,} ({rate:.1f}%)',
                 va='center', fontsize=10)
    
    plt.yticks(y_pos, stages)
    plt.xlabel('用户数')
    plt.title('用户转化漏斗')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('conversion_funnel.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成: conversion_funnel.png")

def main():
    print("=" * 50)
    print("手游用户数据分析系统")
    print("=" * 50)
    
    print("\n1. 正在生成用户数据...")
    df_raw = generate_user_data(50000)
    print(f"生成原始数据: {len(df_raw)} 条记录")
    
    print("\n2. 正在进行数据清洗...")
    df_clean = clean_data(df_raw)
    
    print("\n3. 正在计算留存指标...")
    retention_data = calculate_retention(df_clean)
    print("\n近8周留存数据:")
    print(retention_data[['次日留存', '7日留存', '30日留存']])
    
    print("\n4. 正在计算付费指标...")
    payment_data, paid_users = calculate_payment_metrics(df_clean)
    print("\n近8周付费数据:")
    print(payment_data[['付费率', 'ARPU', 'ARPPU']])
    
    print("\n5. 付费点分析:")
    point_stats = analyze_payment_points(paid_users)
    print(point_stats)
    
    print("\n6. 首次登录时长分析(留存用户vs流失用户):")
    duration_stats = analyze_login_duration(df_clean)
    print(duration_stats)
    
    print("\n7. 正在生成可视化图表...")
    plot_retention_trend(retention_data)
    plot_payment_metrics(payment_data)
    plot_payment_points(point_stats)
    plot_funnel(df_clean)
    
    print("\n" + "=" * 50)
    print("分析完成! 已生成4张PNG图表文件")
    print("=" * 50)

if __name__ == "__main__":
    main()
