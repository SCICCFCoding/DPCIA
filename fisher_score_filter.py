import numpy as np

def fs_fisher(feat, label):
    """
    Fisher评分特征筛选：计算每个特征的Fisher判别比，返回降序排序的特征索引
    参数：
        feat: 特征矩阵 (n_samples, n_features)
        label: 样本标签 (n_samples,)（已重编码为0-N连续整数）
    返回：
        rank: 特征索引（按Fisher评分降序排列）
    """
    # 1. 基础参数校验
    n_samples, num_f = feat.shape
    if n_samples == 0 or num_f == 0:
        print("警告：空特征矩阵，返回默认索引")
        return np.arange(num_f)
    
    # 2. 提取有效类别（已重编码，无超大值）
    unique_labels = np.unique(label)
    num_c = len(unique_labels)
    if num_c < 2:
        print("警告：有效类别数<2，返回默认索引")
        return np.arange(num_f)
    
    fisher_scores = np.zeros(num_f)
    
    # 3. 计算每个类别的样本索引（防护空索引）
    c_idx = []
    n_i = np.zeros(num_c)
    for j in range(num_c):
        current_label = unique_labels[j]
        idx = np.where(label == current_label)[0]
        # 核心防护：索引为空则跳过
        if len(idx) == 0:
            c_idx.append([])
            n_i[j] = 0
            continue
        # 防护索引越界（理论上不会触发，双重保障）
        idx = idx[idx < n_samples]
        c_idx.append(idx)
        n_i[j] = len(idx)
    
    # 4. 计算Fisher评分
    for i in range(num_f):
        f_i = feat[:, i]
        u_i = np.mean(f_i)
        between_class = 0.0
        within_class = 0.0
        
        for j in range(num_c):
            if n_i[j] < 1:
                continue
            # 再次校验索引有效性
            cls_idx = c_idx[j]
            if len(cls_idx) < 1:
                continue
            
            u_cj = np.mean(f_i[cls_idx])
            var_cj = np.var(f_i[cls_idx], ddof=1) if n_i[j] > 1 else 0
            between_class += n_i[j] * (u_cj - u_i) **2
            within_class += n_i[j] * var_cj
        
        # 避免除零
        if between_class == 0:
            fisher_scores[i] = 0.0
        else:
            fisher_scores[i] = between_class / (within_class + 1e-8) if within_class != 0 else 100.0
    
    # 5. 排序返回
    rank = np.argsort(fisher_scores)[::-1]
    return rank