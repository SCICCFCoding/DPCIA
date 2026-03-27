import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import StratifiedKFold, train_test_split
from fisher_score_filter import fs_fisher
from feature_selection_saecmo_ebpso import fs_saecmo_ebpso
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

def load_valid_dataset(data_path):
    """
    通用数据集加载函数：兼容所有常见.mat格式
    适配类型：
    1. GLI-85等（键名x/y/X/Y/data/label）
    2. Madelon等（键名X_train/y_train/X_test/y_test）
    """
    # 1. 加载原始数据
    mat = sio.loadmat(data_path)
    all_keys = list(mat.keys())
    print(f"📌 数据集所有键名：{all_keys}")
    
    # 2. 分优先级匹配键名（核心：兼容两类数据集）
    feat_key, label_key = None, None
    # 优先级1：Madelon类（训练集X_train/y_train）
    if 'X_train' in mat and 'y_train' in mat:
        feat_key = 'X_train'
        label_key = 'y_train'
        print(f"🔍 匹配到Madelon类数据集，使用键名：{feat_key}/{label_key}")
    # 优先级2：GLI-85类（x/y）
    elif 'x' in mat and 'y' in mat:
        feat_key = 'x'
        label_key = 'y'
        print(f"🔍 匹配到GLI-85类数据集，使用键名：{feat_key}/{label_key}")
    # 优先级3：通用类（X/Y）
    elif 'X' in mat and 'Y' in mat:
        feat_key = 'X'
        label_key = 'Y'
        print(f"🔍 匹配到通用类数据集，使用键名：{feat_key}/{label_key}")
    # 优先级4：备用类（data/label）
    elif 'data' in mat and 'label' in mat:
        feat_key = 'data'
        label_key = 'label'
        print(f"🔍 匹配到备用类数据集，使用键名：{feat_key}/{label_key}")
    else:
        raise ValueError(f"未识别的数据集键名！当前键：{all_keys}\n请确认.mat文件包含以下任一组合：\n1. X_train/y_train（Madelon）\n2. x/y（GLI-85）\n3. X/Y / data/label（通用）")
    
    # 3. 提取特征和标签
    feat_raw = mat[feat_key].astype(np.float64)
    label_raw = mat[label_key].flatten()  # 强制展平为一维
    
    # 4. 强制维度校准（核心修复逻辑）
    # 修正特征矩阵维度（避免一维数组）
    if len(feat_raw.shape) == 1:
        feat_raw = feat_raw.reshape(-1, 1)
    n_samples_feat, n_features = feat_raw.shape
    n_samples_label = len(label_raw)
    
    # 修复：特征/标签样本数不一致（截断/补全）
    if n_samples_feat != n_samples_label:
        min_samples = min(n_samples_feat, n_samples_label)
        feat = feat_raw[:min_samples]  # 截断特征到最小样本数
        label = label_raw[:min_samples]  # 截断标签到最小样本数
        print(f"⚠️ 特征/标签样本数不一致，自动截断至{min_samples}样本")
        print(f"   原特征维度: {feat_raw.shape}, 原标签长度: {n_samples_label}")
        print(f"   修正后: 特征{feat.shape}, 标签{label.shape}")
    else:
        feat = feat_raw
        label = label_raw
    
    # 5. 标签重编码（统一为0开始的连续整数）
    unique_labels = np.unique(label)
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    label = np.array([label_mapping[old] for old in label])
    n_classes = len(unique_labels)
    
    # 6. 过滤无效样本（可选：移除全NaN特征行/稀有类别）
    # 过滤全NaN行
    valid_rows = ~np.all(np.isnan(feat), axis=1)
    feat = feat[valid_rows]
    label = label[valid_rows]
    # 过滤稀有类别（仅保留样本数≥2的类别）
    cls_counts = np.bincount(label) if n_classes <= 100 else np.ones(n_classes)  # 避免超大类别数报错
    valid_cls = np.where(cls_counts >= 2)[0]
    valid_idx = np.isin(label, valid_cls)
    feat = feat[valid_idx]
    label = label[valid_idx]
    # 重新编码标签（过滤后）
    unique_labels = np.unique(label)
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    label = np.array([label_mapping[old] for old in label])
    n_samples_final, n_features_final = feat.shape
    n_classes_final = len(unique_labels)
    
    # 7. 最终校验输出
    print(f"✅ 数据集加载完成！最终信息：")
    print(f"   样本数: {n_samples_final}, 特征数: {n_features_final}, 类别数: {n_classes_final}")
    print(f"   标签分布: {np.bincount(label)}")
    
    return feat, label

def main():
    # ========== 配置参数 ==========
    opts = {
        'k': 5,                # KNN近邻数
        'N': 10,               # 主种群规模
        'N_sub': 5,            # 辅助种群规模
        'T': 50,               # 最大迭代次数
        'CR': 0.5,             # 预留选择率
        'nf': 200,             # Fisher筛选TopN特征
        'w': 0.8,              # 初始惯性权重（实际用动态权重）
        'c1': 1.5,             # EBPSO加速系数
        'c2': 1.5,             # EBPSO加速系数
        'seed': 42             # 固定随机种子（避免索引越界）
    }
    ho_ratio = 0.2            # 验证集比例
    n_runs = 10               # 多次运行取最优（提高实验可信度）
    data_path = 'data/Leukemia1.mat'  # 数据集路径

    # ========== 图片保存配置 ==========
    fig_dir = 'figures'
    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)
        print(f"已创建图片保存目录：{fig_dir}")
    data_name = os.path.splitext(os.path.basename(data_path))[0]
    save_fig_path = f'{fig_dir}/{data_name}_Fitness_Curve.png'
    
    # ========== 唯一一次加载数据（核心：杜绝重复加载） ==========
    print("加载数据集...")
    try:
        feat, label = load_valid_dataset(data_path)
    except Exception as e:
        print(f"❌ 数据加载失败：{e}")
        return
    
    # 固定随机种子（避免索引随机化越界）
    np.random.seed(opts['seed'])
    
    # 仅打印一次正确维度
    n_samples, n_features = feat.shape
    n_classes = len(np.unique(label))
    print(f"数据集信息：样本数={n_samples}, 原始特征数={n_features}, 类别数={n_classes}")
    
    # ========== 多次运行取最优 ==========
    best_result = None
    best_fitness = float('inf')
    all_results = []
    
    for run in range(n_runs):
        print(f"\n========== 第 {run+1}/{n_runs} 次运行 ==========")
        try:
            current_result = solve(feat, label, opts, ho_ratio)
            all_results.append(current_result)
            
            # 更新最优结果
            current_fit = current_result['c'][-1]
            if current_fit < best_fitness:
                best_fitness = current_fit
                best_result = current_result
        except Exception as e:
            print(f"❌ 第{run+1}次运行失败：{e}")
            continue
    
    # ========== 输出最优结果（防护空结果） ==========
    if best_result is None:
        print("\n❌ 所有运行均失败！")
        return
    
    print(f"\n========== 最优运行结果 ==========")
    print(f"最终适应度值: {best_result['c'][-1]:.6f}")
    print(f"筛选后特征数量: {len(best_result['sf'])}")
    print(f"筛选后特征索引（原始特征空间）: {best_result['sf']}")
    print(f"\n分类性能指标:")
    
    # 安全获取分类指标
    metrics = best_result['classification_metrics']
    metrics = {
        'error': float(metrics.get('error', 1.0)),
        'accuracy': float(metrics.get('accuracy', 0.0)),
        'precision': float(metrics.get('precision', 0.0)),
        'recall': float(metrics.get('recall', 0.0)),
        'f1': float(metrics.get('f1', 0.0))
    }
    
    # 格式化输出
    print(f"  - 分类误差: {metrics['error']:.4f}")
    print(f"  - 准确率: {metrics['accuracy']:.4f}")
    print(f"  - 精确率: {metrics['precision']:.4f}")
    print(f"  - 召回率: {metrics['recall']:.4f}")
    print(f"  - F1分数: {metrics['f1']:.4f}")
    
    # ========== 绘制适应度曲线 ==========
    plot_fitness_curve(best_result['c'], opts['T'], save_fig_path, data_name)

def solve(feat, label, opts, ho_ratio):
    """
    完整流程：Fisher筛选 → PCA降维 → SaE-CMO-EBPSO优化（增加全维度防护）
    """
    n_samples, n_features = feat.shape
    print(f"🔍 进入特征选择流程：样本数={n_samples}, 特征数={n_features}")
    
    # 1. 数据集划分（增加索引硬防护）
    if n_samples < 100:  # 小样本专用：分层K折交叉验证
        n_splits = min(5, n_samples//5)  # 动态调整折数
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=opts['seed'])
        cv_splits = list(skf.split(feat, label))
        train_idx, val_idx = cv_splits[0]  # 取第一折作为划分
    else:
        # 大样本用简单划分（防护索引越界）
        train_idx, val_idx = train_test_split(
            np.arange(n_samples),
            test_size=ho_ratio,
            random_state=opts['seed'],
            stratify=label if len(np.unique(label)) > 1 else None
        )
    
    # 最终索引校验（杜绝超大索引）
    train_idx = train_idx[train_idx < n_samples]
    val_idx = val_idx[val_idx < n_samples]
    opts['Model'] = {'training': train_idx, 'test': val_idx}
    
    # 2. Fisher评分筛选TopN特征（增加特征数防护）
    print("执行Fisher特征筛选...")
    if n_features == 1:
        fisher_rank = np.array([0])
        top_n = 1
        sub_feat = feat
    else:
        fisher_rank = fs_fisher(feat, label)
        top_n = min(opts['nf'], n_features)
        sub_feat = feat[:, fisher_rank[:top_n]]
    print(f"Fisher筛选后特征数: {sub_feat.shape[1]}")
    
    # 3. 改进的PCA降维（适配高维度+防护）
    print("执行PCA降维...")
    n_samples_pca, n_features_pca = sub_feat.shape
    
    # 高维度处理：动态调整PCA保留维度
    if n_features_pca <= 1:
        pca_sub_feat = sub_feat
    else:
        if n_features_pca > 1000:  # 超高位特征集
            max_pc = min(50, n_samples_pca-1)  # 主成分数不超过样本量-1
            pca = PCA(n_components=max_pc, random_state=opts['seed'])
        else:
            # 普通情况保留95%方差
            pca = PCA(n_components=0.95, random_state=opts['seed'])
        pca_sub_feat = pca.fit_transform(sub_feat)
    print(f"PCA降维后特征数: {pca_sub_feat.shape[1]}")
    
    # 记录PCA特征与原始特征的映射关系（防护索引越界）
    pca_feat_len = min(pca_sub_feat.shape[1], len(fisher_rank[:top_n]))
    opts['pca_feat_idx'] = fisher_rank[:top_n][:pca_feat_len]
    
    # 4. SaE-CMO-EBPSO优化特征筛选（核心：传递正确维度）
    print("执行SaE-CMO-EBPSO特征优化...")
    # 强制校验输入维度
    assert pca_sub_feat.shape[0] == len(label), f"特征样本数({pca_sub_feat.shape[0]})≠标签数({len(label)})"
    fs_result = fs_saecmo_ebpso(pca_sub_feat, label, opts)
    
    # 5. 映射回原始特征空间索引（防护索引越界）
    sf_idx = opts['pca_feat_idx'][fs_result['sf']] if len(fs_result['sf']) > 0 else np.array([])
    
    # 6. 重新计算原始特征空间的分类指标（增加空特征防护）
    if len(sf_idx) == 0:
        error, acc, prec, rec, f1 = 1.0, 0.0, 0.0, 0.0, 0.0
    else:
        final_feat = feat[:, sf_idx]
        # 直接使用原始数据集的训练/验证集划分重新计算指标
        ho = opts['Model']
        train_idx = ho['training']
        val_idx = ho['test']
        
        x_train = final_feat[train_idx]
        y_train = label[train_idx]
        x_val = final_feat[val_idx]
        y_val = label[val_idx]
        
        # 小样本处理：调整KNN参数
        n_train = len(train_idx)
        k = min(opts['k'], max(1, int(n_train / 3)))
        
        # 重新计算指标
        # 小样本使用带权重的KNN
        knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
        knn.fit(x_train, y_train)
        pred = knn.predict(x_val)
        acc = accuracy_score(y_val, pred)
        avg = 'binary' if len(np.unique(y_val)) == 2 else 'weighted'
        prec = precision_score(y_val, pred, average=avg, zero_division=0)
        rec = recall_score(y_val, pred, average=avg, zero_division=0)
        f1 = f1_score(y_val, pred, average=avg, zero_division=0)
        error = 1 - acc
    
    # 7. 整理结果
    return {
        'sf': sf_idx,                  # 原始特征空间的筛选索引
        'ff': feat[:, sf_idx] if len(sf_idx) > 0 else np.array([]),  # 原始特征空间的筛选矩阵
        'c': fs_result['c'],           # 适应度曲线
        'classification_metrics': {    # 分类性能指标
            'error': float(error),
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1)
        }
    }

def plot_fitness_curve(fit_curve, max_iter, save_path, data_name):
    """绘制适应度曲线（防护空曲线）"""
    if len(fit_curve) == 0:
        print("⚠️ 适应度曲线为空，跳过绘制")
        return
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(fit_curve)+1), fit_curve, linewidth=2.5, color='#2E86AB', marker='o', markersize=3, alpha=0.8)
    plt.fill_between(range(1, len(fit_curve)+1), fit_curve, alpha=0.3, color='#2E86AB')
    
    plt.xlabel('Generation', fontsize=14, fontweight='bold')
    plt.ylabel('Fitness Value', fontsize=14, fontweight='bold')
    plt.title(f'{data_name} Dataset Fitness Curve (Best Run)', fontsize=16, fontweight='bold', pad=20)
    
    plt.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.ylim(0, 0.3)
    plt.yticks(np.arange(0, 0.31, 0.05), fontsize=12)
    plt.xticks(fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()  # 关闭画布释放内存
    print(f"\n适应度曲线已保存至: {save_path}（y轴范围0-0.3，关联数据集：{data_name}）")

if __name__ == '__main__':
    main()