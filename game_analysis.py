# -*- coding: utf-8 -*-
"""
休闲手游数据分析系统
功能：模拟新用户数据、数据清洗、统计分析、可视化展示
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from datetime import datetime, timedelta

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
random.seed(42)

def generate_user_data(num_users=50000):
    """
    生成模拟用户数据
    参数：
        num_users: 用户数量，默认5万
    返回：
        DataFrame: 用户数据表
    """
    end_date = datetime(2024, 2, 29)
    start_date = datetime(2024, 1, 1)
    date_range = (end_date - start_date).days
    
    user_ids = [f'U{str(i).zfill(6)}' for i in range(1, num_users + 1)]
    
    register_dates = [start_date + timedelta(days=np.random.randint(0, date_range + 1)) 
                      for _ in range(num_users)]
    
    retention_probs = np.random.random(num_users)
    day1_retention_mask = retention_probs > 0.35
    day7_retention_mask = retention_probs > 0.55
    day30_retention_mask = retention_probs > 0.75
    
    last_login_dates = []
    for i, reg_date in enumerate(register_dates):
        max_days = (end_date - reg_date).days
        if max_days <= 0:
            last_login_dates.append(reg_date)
        elif day30_retention_mask[i] and max_days >= 30:
            last_login_dates.append(reg_date + timedelta(days=np.random.randint(20, min(max_days + 1, 35))))
        elif day7_retention_mask[i] and max_days >= 7:
            last_login_dates.append(reg_date + timedelta(days=np.random.randint(5, min(max_days + 1, 15))))
        elif day1_retention_mask[i] and max_days >= 1:
            last_login_dates.append(reg_date + timedelta(days=np.random.randint(1, min(max_days + 1, 5))))
        else:
            last_login_dates.append(reg_date)
    
    payment_points = ['月卡', '礼包', '道具', '皮肤']
    payment_weights = [0.25, 0.35, 0.25, 0.15]
    
    pay_probs = np.random.random(num_users)
    pay_mask = pay_probs > 0.70
    
    pay_dates = []
    pay_amounts = []
    pay_points = []
    
    amount_ranges = {
        '月卡': (25, 35),
        '礼包': (50, 200),
        '道具': (5, 50),
        '皮肤': (30, 100)
    }
    
    for i in range(num_users):
        if pay_mask[i]:
            max_pay_days = (last_login_dates[i] - register_dates[i]).days
            if max_pay_days > 0:
                pay_day = np.random.randint(0, max_pay_days + 1)
                pay_dates.append(register_dates[i] + timedelta(days=pay_day))
                
                point = np.random.choice(payment_points, p=payment_weights)
                pay_points.append(point)
                
                min_amt, max_amt = amount_ranges[point]
                pay_amounts.append(round(np.random.uniform(min_amt, max_amt), 2))
            else:
                pay_dates.append(None)
                pay_amounts.append(None)
                pay_points.append(None)
        else:
            pay_dates.append(None)
            pay_amounts.append(None)
            pay_points.append(None)
    
    df = pd.DataFrame({
        '用户ID': user_ids,
        '注册日期': register_dates,
        '最后登录日期': last_login_dates,
        '付费日期': pay_dates,
        '付费金额': pay_amounts,
        '付费点': pay_points
    })
    
    df['首次登录时长'] = (df['最后登录日期'] - df['注册日期']).dt.days
    
    num_duplicates = int(num_users * 0.001)
    duplicates = df.sample(n=num_duplicates, replace=True)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    num_negative = int(num_users * 0.0005)
    negative_idx = np.random.choice(len(df), num_negative, replace=False)
    df.loc[negative_idx, '付费金额'] = -abs(df.loc[negative_idx, '付费金额'].fillna(10))
    
    num_invalid_dates = int(num_users * 0.0003)
    invalid_idx = np.random.choice(len(df), num_invalid_dates, replace=False)
    df.loc[invalid_idx, '最后登录日期'] = df.loc[invalid_idx, '注册日期'] - timedelta(days=5)
    
    print(f"原始数据生成完成，共 {len(df)} 条记录")
    return df

def clean_data(df):
    """
    数据清洗
    参数：
        df: 原始数据DataFrame
    返回：
        DataFrame: 清洗后的数据
    """
    original_count = len(df)
    print(f"\n=== 数据清洗开始 ===")
    print(f"原始记录数: {original_count}")
    
    duplicates = df.duplicated(subset=['用户ID'], keep='first')
    duplicate_count = duplicates.sum()
    df = df[~duplicates].copy()
    print(f"删除重复记录: {duplicate_count} 条")
    
    invalid_dates = df['最后登录日期'] < df['注册日期']
    invalid_count = invalid_dates.sum()
    df = df[~invalid_dates].copy()
    print(f"删除最后登录日期早于注册日期的记录: {invalid_count} 条")
    
    negative_amount = df['付费金额'] < 0
    negative_count = negative_amount.sum()
    df.loc[negative_amount, '付费金额'] = None
    df.loc[negative_amount, '付费日期'] = None
    df.loc[negative_amount, '付费点'] = None
    print(f"修正负数付费金额: {negative_count} 条（设为空值）")
    
    df['首次登录时长'] = (df['最后登录日期'] - df['注册日期']).dt.days
    
    print(f"清洗后记录数: {len(df)} 条")
    print(f"共删除/修正: {original_count - len(df)} 条记录")
    print(f"=== 数据清洗完成 ===\n")
    
    return df

def calculate_retention_rate(df):
    """
    计算留存率
    参数：
        df: 清洗后的数据
    返回：
        DataFrame: 按注册周分组的留存率
    """
    df['注册周'] = df['注册日期'].dt.isocalendar().week
    df['注册年份'] = df['注册日期'].dt.isocalendar().year
    df['注册周标签'] = df['注册年份'].astype(str) + '-W' + df['注册周'].astype(str).str.zfill(2)
    
    end_date = datetime(2024, 2, 29)
    
    def check_retention(row, days):
        reg_date = row['注册日期']
        target_date = reg_date + timedelta(days=days)
        if target_date > end_date:
            return None
        return row['最后登录日期'] >= target_date
    
    df['次日留存'] = df.apply(lambda x: check_retention(x, 1), axis=1)
    df['7日留存'] = df.apply(lambda x: check_retention(x, 7), axis=1)
    df['30日留存'] = df.apply(lambda x: check_retention(x, 30), axis=1)
    
    retention_by_week = df.groupby('注册周标签').agg({
        '次日留存': lambda x: x.sum() / x.notna().sum() if x.notna().sum() > 0 else 0,
        '7日留存': lambda x: x.sum() / x.notna().sum() if x.notna().sum() > 0 else 0,
        '30日留存': lambda x: x.sum() / x.notna().sum() if x.notna().sum() > 0 else 0,
        '用户ID': 'count'
    }).rename(columns={'用户ID': '注册用户数'})
    
    retention_by_week = retention_by_week.sort_index()
    retention_by_week.columns = ['次日留存率', '7日留存率', '30日留存率', '注册用户数']
    
    return retention_by_week, df

def calculate_payment_metrics(df):
    """
    计算付费相关指标
    参数：
        df: 清洗后的数据
    返回：
        dict: 付费指标字典
    """
    total_users = len(df)
    paying_users = df['付费金额'].notna().sum()
    total_revenue = df['付费金额'].sum()
    
    payment_rate = paying_users / total_users
    arpu = total_revenue / total_users
    arppu = total_revenue / paying_users if paying_users > 0 else 0
    
    df['注册周'] = df['注册日期'].dt.isocalendar().week
    df['注册年份'] = df['注册日期'].dt.isocalendar().year
    df['注册周标签'] = df['注册年份'].astype(str) + '-W' + df['注册周'].astype(str).str.zfill(2)
    
    payment_by_week = df.groupby('注册周标签').agg({
        '用户ID': 'count',
        '付费金额': ['count', 'sum']
    })
    payment_by_week.columns = ['注册用户数', '付费用户数', '总收入']
    payment_by_week['付费率'] = payment_by_week['付费用户数'] / payment_by_week['注册用户数']
    payment_by_week['ARPPU'] = payment_by_week['总收入'] / payment_by_week['付费用户数']
    payment_by_week = payment_by_week.sort_index()
    
    payment_point_stats = df[df['付费金额'].notna()].groupby('付费点').agg({
        '付费金额': ['sum', 'count']
    })
    payment_point_stats.columns = ['销售额', '销量']
    payment_point_stats['销售额占比'] = payment_point_stats['销售额'] / payment_point_stats['销售额'].sum()
    payment_point_stats = payment_point_stats.sort_values('销售额', ascending=False)
    
    return {
        'total_users': total_users,
        'paying_users': paying_users,
        'total_revenue': total_revenue,
        'payment_rate': payment_rate,
        'arpu': arpu,
        'arppu': arppu,
        'payment_by_week': payment_by_week,
        'payment_point_stats': payment_point_stats
    }

def analyze_first_login_duration(df):
    """
    分析留存用户与流失用户的首次登录时长对比
    参数：
        df: 清洗后的数据
    返回：
        dict: 时长分析结果
    """
    end_date = datetime(2024, 2, 29)
    
    df['是否留存'] = df['最后登录日期'] >= (end_date - timedelta(days=7))
    
    retained = df[df['是否留存'] == True]['首次登录时长']
    churned = df[df['是否留存'] == False]['首次登录时长']
    
    return {
        'retained_avg': retained.mean(),
        'retained_median': retained.median(),
        'churned_avg': churned.mean(),
        'churned_median': churned.median()
    }

def plot_retention_trend(retention_by_week):
    """
    绘制留存率趋势折线图
    参数：
        retention_by_week: 按周分组的留存率数据
    """
    plt.figure(figsize=(12, 6))
    
    weeks = retention_by_week.index.tolist()
    x = range(len(weeks))
    
    plt.plot(x, retention_by_week['次日留存率'].values, 'o-', label='次日留存率', linewidth=2, markersize=6)
    plt.plot(x, retention_by_week['7日留存率'].values, 's-', label='7日留存率', linewidth=2, markersize=6)
    
    plt.xlabel('注册周', fontsize=12)
    plt.ylabel('留存率', fontsize=12)
    plt.title('近8周留存率趋势', fontsize=14, fontweight='bold')
    plt.xticks(x, weeks, rotation=45, ha='right')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('retention_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("留存率趋势图已保存: retention_trend.png")

def plot_payment_comparison(payment_by_week):
    """
    绘制付费率与ARPPU对比柱状图
    参数：
        payment_by_week: 按周分组的付费数据
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    weeks = payment_by_week.index.tolist()
    x = np.arange(len(weeks))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, payment_by_week['付费率'].values, width, label='付费率', color='steelblue', alpha=0.8)
    ax1.set_xlabel('注册周', fontsize=12)
    ax1.set_ylabel('付费率', fontsize=12, color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(weeks, rotation=45, ha='right')
    
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, payment_by_week['ARPPU'].values, width, label='ARPPU', color='coral', alpha=0.8)
    ax2.set_ylabel('ARPPU (元)', fontsize=12, color='coral')
    ax2.tick_params(axis='y', labelcolor='coral')
    
    plt.title('近8周付费率与ARPPU对比', fontsize=14, fontweight='bold')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('payment_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("付费率与ARPPU对比图已保存: payment_comparison.png")

def plot_payment_point_pie(payment_point_stats):
    """
    绘制付费点销售额占比饼图
    参数：
        payment_point_stats: 付费点统计数据
    """
    plt.figure(figsize=(10, 8))
    
    labels = payment_point_stats.index.tolist()
    sizes = payment_point_stats['销售额占比'].values
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    explode = (0.05, 0, 0, 0)
    
    wedges, texts, autotexts = plt.pie(sizes, explode=explode, labels=labels, colors=colors,
                                        autopct='%1.1f%%', shadow=True, startangle=90,
                                        textprops={'fontsize': 12})
    
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    
    plt.title('付费点销售额占比', fontsize=14, fontweight='bold')
    plt.axis('equal')
    
    legend_labels = [f'{label}: {payment_point_stats.loc[label, "销售额"]:.0f}元' 
                     for label in labels]
    plt.legend(wedges, legend_labels, title="销售额", loc="center left", 
               bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
    
    plt.tight_layout()
    plt.savefig('payment_point_pie.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("付费点销售额占比饼图已保存: payment_point_pie.png")

def plot_conversion_funnel(df):
    """
    绘制用户转化漏斗图
    参数：
        df: 清洗后的数据
    """
    end_date = datetime(2024, 2, 29)
    
    total_users = len(df)
    
    def check_retention(row, days):
        reg_date = row['注册日期']
        target_date = reg_date + timedelta(days=days)
        if target_date > end_date:
            return None
        return row['最后登录日期'] >= target_date
    
    day1_retained = df.apply(lambda x: check_retention(x, 1), axis=1)
    day7_retained = df.apply(lambda x: check_retention(x, 7), axis=1)
    day30_retained = df.apply(lambda x: check_retention(x, 30), axis=1)
    
    day1_count = day1_retained.sum()
    day7_count = day7_retained.sum()
    day30_count = day30_retained.sum()
    first_pay_count = df['付费金额'].notna().sum()
    
    stages = ['新用户注册', '次日留存', '7日留存', '30日留存', '首次付费']
    values = [total_users, day1_count, day7_count, day30_count, first_pay_count]
    rates = [100] + [values[i]/values[0]*100 for i in range(1, len(values))]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']
    
    max_val = max(values)
    for i, (stage, val, rate, color) in enumerate(zip(stages, values, rates, colors)):
        width = val / max_val * 0.8
        left = (1 - width) / 2
        ax.barh(i, width, left=left, height=0.6, color=color, alpha=0.8, edgecolor='white', linewidth=2)
        ax.text(0.5, i, f'{stage}\n{val:,}人 ({rate:.1f}%)', ha='center', va='center', 
                fontsize=11, fontweight='bold', color='white')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(stages) - 0.5)
    ax.invert_yaxis()
    ax.axis('off')
    
    plt.title('用户转化漏斗图', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('conversion_funnel.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("用户转化漏斗图已保存: conversion_funnel.png")

def print_statistics(retention_by_week, payment_metrics, duration_stats):
    """
    打印统计分析结果
    """
    print("\n" + "="*60)
    print("                    统计分析结果汇总")
    print("="*60)
    
    print("\n【留存率分析】")
    print("-"*40)
    print(retention_by_week.round(4).to_string())
    
    print("\n【付费指标总览】")
    print("-"*40)
    print(f"总用户数: {payment_metrics['total_users']:,}")
    print(f"付费用户数: {payment_metrics['paying_users']:,}")
    print(f"总收入: ¥{payment_metrics['total_revenue']:,.2f}")
    print(f"付费率: {payment_metrics['payment_rate']*100:.2f}%")
    print(f"ARPU: ¥{payment_metrics['arpu']:.2f}")
    print(f"ARPPU: ¥{payment_metrics['arppu']:.2f}")
    
    print("\n【付费点分析】")
    print("-"*40)
    print(payment_metrics['payment_point_stats'].round(2).to_string())
    
    print("\n【首次登录时长对比】")
    print("-"*40)
    print(f"留存用户平均首次登录时长: {duration_stats['retained_avg']:.2f}天")
    print(f"留存用户首次登录时长中位数: {duration_stats['retained_median']:.0f}天")
    print(f"流失用户平均首次登录时长: {duration_stats['churned_avg']:.2f}天")
    print(f"流失用户首次登录时长中位数: {duration_stats['churned_median']:.0f}天")
    
    print("\n" + "="*60)

def main():
    """
    主函数
    """
    print("="*60)
    print("            休闲手游数据分析系统")
    print("="*60)
    
    print("\n[1/6] 生成模拟数据...")
    df_raw = generate_user_data(50000)
    
    print("\n[2/6] 数据清洗...")
    df_clean = clean_data(df_raw)
    
    print("[3/6] 计算留存率...")
    retention_by_week, df_with_retention = calculate_retention_rate(df_clean)
    
    print("[4/6] 计算付费指标...")
    payment_metrics = calculate_payment_metrics(df_clean)
    
    print("[5/6] 分析首次登录时长...")
    duration_stats = analyze_first_login_duration(df_clean)
    
    print_statistics(retention_by_week, payment_metrics, duration_stats)
    
    print("\n[6/6] 生成可视化图表...")
    plot_retention_trend(retention_by_week)
    plot_payment_comparison(payment_metrics['payment_by_week'])
    plot_payment_point_pie(payment_metrics['payment_point_stats'])
    plot_conversion_funnel(df_clean)
    
    print("\n" + "="*60)
    print("              分析完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  - retention_trend.png      (留存率趋势图)")
    print("  - payment_comparison.png   (付费率与ARPPU对比图)")
    print("  - payment_point_pie.png    (付费点销售额占比饼图)")
    print("  - conversion_funnel.png    (用户转化漏斗图)")
    print("="*60)

if __name__ == "__main__":
    main()
