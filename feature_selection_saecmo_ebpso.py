import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ========== 动态惯性权重（线性递减） ==========
def dynamic_inertia_weight(t, max_iter, w_init=0.9, w_min=0.4):
    """前期探索，后期收敛"""
    return w_init - (w_init - w_min) * (t / max_iter)

# ========== 种群初始化 ==========
def initialize_ebpso(pop_size, dim):
    """EBPSO主种群初始化（概率化）"""
    # 高维度时降低初始选择概率，避免选择过多特征
    init_prob = 0.3 if dim > 500 else 0.5
    pos = np.random.rand(pop_size, dim) * (0.5 - init_prob) + init_prob
    prob = 1 / (1 + np.exp(-pos))
    return (np.random.rand(pop_size, dim) < prob).astype(int)

def initialize_sub_population(pop_size, dim):
    """辅助种群初始化（高多样性）"""
    # 高维度时调整初始范围
    init_low = 0.2 if dim > 500 else 0.3
    init_high = 0.7 if dim > 500 else 0.8
    pos = np.random.rand(pop_size, dim) * (init_high - init_low) + init_low
    prob = 1 / (1 + np.exp(-pos))
    return (np.random.rand(pop_size, dim) < prob).astype(int)

# ========== 种群进化 ==========
def evolve_main_population(pop, pbest, gbest, t, max_iter, c1, c2, feat, label, opts):
    """主种群进化（收敛导向+增强突变）"""
    pop_size, dim = pop.shape
    w = dynamic_inertia_weight(t, max_iter)  # 动态惯性权重
    
    for i in range(pop_size):
        # EBPSO位置更新
        v = (w * np.random.randn(dim) +
             c1 * np.random.rand(dim) * (pbest[i] - pop[i]) +
             c2 * np.random.rand(dim) * (gbest - pop[i]))
        pos = pop[i] + v
        pos = np.clip(pos, 0, 1.2)  # 扩大边界，增加探索性
        prob = 1 / (1 + np.exp(-pos))
        new_particle = (np.random.rand(dim) < prob).astype(int)
        
        # 增强致死突变（打破局部最优）
        feat_importance = calc_feat_importance(new_particle, feat, label, opts)
        mutate_prob = 0.15 + 0.4 * (1 - feat_importance)
        selected_idx = np.where(new_particle == 1)[0]
        
        # 对选中的特征强制突变1个（确保突变后还有特征）
        if len(selected_idx) > 1:
            mutate_idx = selected_idx[np.random.choice(len(selected_idx), 1)]
            new_particle[mutate_idx] = 1 - new_particle[mutate_idx]
        
        # 对未选中的特征随机突变
        for j in range(dim):
            if j not in selected_idx and np.random.rand() < mutate_prob[j]:
                new_particle[j] = 1 - new_particle[j]
        
        # 高维度专用：特征选择稀疏性惩罚
        if dim > 500:
            sparse_penalty = 0.02 * (np.sum(new_particle) / dim)
            new_fit = fitness_function(feat, label, new_particle.reshape(1, -1), opts)[0] + sparse_penalty
        else:
            new_fit = fitness_function(feat, label, new_particle.reshape(1, -1), opts)[0]
        
        # 更新个体最优和种群位置
        pbest_fit = fitness_function(feat, label, pbest[i].reshape(1, -1), opts)[0]
        if new_fit < pbest_fit:
            pbest[i] = new_particle
            pop[i] = new_particle  # 加速进化
    
    return pop, pbest

def evolve_sub_population(pop, pbest, gbest, t, max_iter, c1, c2, feat, label, opts):
    """辅助种群进化（多样性导向+随机扰动）"""
    pop_size, dim = pop.shape
    w = dynamic_inertia_weight(t, max_iter)  # 动态惯性权重
    
    for i in range(pop_size):
        # EBPSO位置更新（无硬边界）
        v = (w * np.random.randn(dim) +
             c1 * np.random.rand(dim) * (pbest[i] - pop[i]) +
             c2 * np.random.rand(dim) * (gbest - pop[i]))
        pos = pop[i] + v
        prob = 1 / (1 + np.exp(-pos))
        new_particle = (np.random.rand(dim) < prob).astype(int)
        
        # 随机扰动（保持多样性）
        perturb_prob = 0.2  # 20%概率扰动
        for j in range(dim):
            if np.random.rand() < perturb_prob:
                new_particle[j] = 1 - new_particle[j]
        
        # 更新个体最优和种群位置
        new_fit = fitness_function(feat, label, new_particle.reshape(1, -1), opts)[0]
        pbest_fit = fitness_function(feat, label, pbest[i].reshape(1, -1), opts)[0]
        if new_fit < pbest_fit:
            pbest[i] = new_particle
            pop[i] = new_particle
    
    return pop, pbest

# ========== 精英交换 ==========
def exchange_elites(pop_main, pop_sub, feat, label, opts):
    """双种群交换精英解（促进信息共享）"""
    pop_main_size = pop_main.shape[0]
    pop_sub_size = pop_sub.shape[0]
    
    # 筛选主种群Top3精英
    fit_main = fitness_function(feat, label, pop_main, opts)
    idx_main = np.argsort(fit_main)
    elite_num_main = min(3, len(idx_main))
    elites_main = pop_main[idx_main[:elite_num_main]]
    
    # 筛选辅助种群Top3精英
    fit_sub = fitness_function(feat, label, pop_sub, opts)
    idx_sub = np.argsort(fit_sub)
    elite_num_sub = min(3, len(idx_sub))
    elites_sub = pop_sub[idx_sub[:elite_num_sub]]
    
    # 合并精英并去重
    combined = np.unique(np.vstack([elites_main, elites_sub]), axis=0)
    combined_len = combined.shape[0]
    
    # 填充主种群（保持原规模）
    if combined_len < pop_main_size:
        fill_num = pop_main_size - combined_len
        fill_particles = combined[np.random.choice(combined_len, fill_num, replace=True)]
        pop_main = np.vstack([combined, fill_particles])
    else:
        pop_main = combined[:pop_main_size]
    
    # 填充辅助种群（保持原规模）
    if combined_len < pop_sub_size:
        fill_num = pop_sub_size - combined_len
        fill_particles = combined[np.random.choice(combined_len, fill_num, replace=True)]
        pop_sub = np.vstack([combined, fill_particles])
    else:
        pop_sub = combined[:pop_sub_size]
    
    return pop_main, pop_sub

# ========== 特征贡献度计算 ==========
def calc_feat_importance(particle, feat, label, opts):
    """计算特征贡献度（用于致死突变）"""
    selected_idx = np.where(particle == 1)[0]
    dim = len(particle)
    if len(selected_idx) <= 1:
        return np.ones(dim) * 0.5
    
    importance = np.zeros(dim)
    for j in selected_idx:
        temp_particle = particle.copy()
        temp_particle[j] = 0
        if np.sum(temp_particle) == 0:
            importance[j] = 0
        else:
            # 计算移除该特征后的误差
            temp_feat = feat[:, np.where(temp_particle == 1)[0]]
            err_without = subset_eva_knn(temp_feat, label, opts)[0]
            # 计算原始特征子集的误差
            origin_feat = feat[:, selected_idx]
            err_with = subset_eva_knn(origin_feat, label, opts)[0]
            # 贡献度计算（避免除零）
            importance[j] = max(0, (err_without - err_with) / (err_without + 1e-8))
    
    return importance

# ========== 适应度函数 ==========
def fitness_function(feat, label, solution, opts):
    n_samples = solution.shape[0]
    fit = np.zeros(n_samples)
    alpha = 0.95  # 分类误差权重（优先保证精度）
    beta = 0.05   # 特征精简率权重
    gamma = 0.1   # 类别平衡权重（解决少数类识别差）
    
    for i in range(n_samples):
        x = solution[i]
        n_selected = np.sum(x == 1)
        n_total = len(x)
        
        if n_selected == 0:
            fit[i] = 1.0
        else:
            s_feat = feat[:, np.where(x == 1)[0]]
            error, acc, prec, rec, f1 = subset_eva_knn(s_feat, label, opts)
            
            # 类别平衡惩罚：F1分数过低则增加适应度（降低该子集优先级）
            balance_penalty = 0.0
            if f1 < 0.5:  # F1低于0.5说明类别不平衡严重
                balance_penalty = 0.3 * (0.5 - f1)  # 加大惩罚力度
            
            fit[i] = alpha * error + beta * (n_selected / n_total) + gamma * balance_penalty
    return fit

# ========== KNN分类评估 ==========
def subset_eva_knn(s_feat, label, opts):
    """KNN分类器评估：返回误差、准确率、精确率、召回率、F1"""
    k = opts.get('k', 5)
    ho = opts['Model']
    train_idx = ho['training']
    val_idx = ho['test']
    
    x_train = s_feat[train_idx]
    y_train = label[train_idx]
    x_val = s_feat[val_idx]
    y_val = label[val_idx]
    
    # 小样本处理：自动调整k值（不超过样本量的1/3）
    n_train = len(train_idx)
    k = min(k, max(1, int(n_train / 3)))  # 确保k不超过训练样本量的1/3
    
    # 数据有效性检查
    if x_train.shape[1] == 0 or len(np.unique(y_train)) < 2:
        return 1.0, 0.0, 0.0, 0.0, 0.0  # 无特征或单类别时返回最差指标
    
    try:
        # 小样本专用：带权重的KNN（降低噪声影响）
        knn = KNeighborsClassifier(
            n_neighbors=k,
            weights='distance',  # 距离加权，降低异常值影响
            p=2  # 欧氏距离更适合小样本
        )
        knn.fit(x_train, y_train)
        pred = knn.predict(x_val)
        
        # 计算分类指标（兼容二分类/多分类）
        acc = accuracy_score(y_val, pred)
        avg = 'binary' if len(np.unique(y_val)) == 2 else 'weighted'
        prec = precision_score(y_val, pred, average=avg, zero_division=0)
        rec = recall_score(y_val, pred, average=avg, zero_division=0)
        f1 = f1_score(y_val, pred, average=avg, zero_division=0)
        
        # 确保所有指标都是数值类型
        error = float(1 - acc)
        acc = float(acc)
        prec = float(prec)
        rec = float(rec)
        f1 = float(f1)
        
        return error, acc, prec, rec, f1
    
    except Exception as e:
        # 异常时返回默认值
        print(f"KNN评估出错: {str(e)}")
        return 1.0, 0.0, 0.0, 0.0, 0.0

# ========== 主函数 ==========
def fs_saecmo_ebpso(feat, label, opts):
    """
    SaE-CMO双种群协同 + EBPSO优化的特征筛选主函数
    参数：
        feat: 输入特征矩阵 (n_samples, n_features)
        label: 样本标签 (n_samples,)
        opts: 参数字典
    返回：
        result: 筛选结果（特征索引、特征矩阵、适应度曲线、分类指标）
    """
    # 提取参数
    N_main = opts['N']
    N_sub = opts['N_sub']
    max_iter = opts['T']
    c1 = opts['c1']
    c2 = opts['c2']
    dim = feat.shape[1]
    
    # 初始化种群
    pop_main = initialize_ebpso(N_main, dim)
    pop_sub = initialize_sub_population(N_sub, dim)
    
    # 初始化最优解
    pbest_main = pop_main.copy()
    pbest_sub = pop_sub.copy()
    fit_main = fitness_function(feat, label, pop_main, opts)
    fit_sub = fitness_function(feat, label, pop_sub, opts)
    
    combined_pop = np.vstack([pop_main, pop_sub])
    combined_fit = np.hstack([fit_main, fit_sub])
    gbest_idx = np.argmin(combined_fit)
    gbest = combined_pop[gbest_idx].copy()
    fit_curve = np.zeros(max_iter)
    
    # 进化循环
    for t in range(max_iter):
        # 种群进化
        pop_main, pbest_main = evolve_main_population(
            pop_main, pbest_main, gbest, t, max_iter, c1, c2, feat, label, opts
        )
        pop_sub, pbest_sub = evolve_sub_population(
            pop_sub, pbest_sub, gbest, t, max_iter, c1, c2, feat, label, opts
        )
        
        # 每3代交换精英
        if (t + 1) % 3 == 0:
            pop_main, pop_sub = exchange_elites(pop_main, pop_sub, feat, label, opts)
        
        # 重新计算适应度
        fit_main = fitness_function(feat, label, pop_main, opts)
        fit_sub = fitness_function(feat, label, pop_sub, opts)
        current_best_fit = min(np.min(fit_main), np.min(fit_sub))
        fit_curve[t] = current_best_fit
        
        # 更新全局最优（10%概率随机选择，避免局部最优）
        if np.random.rand() < 0.1:
            random_idx = np.random.choice(len(combined_fit))
            gbest = combined_pop[random_idx].copy()
        else:
            if np.min(fit_main) == current_best_fit:
                gbest = pop_main[np.argmin(fit_main)].copy()
            else:
                gbest = pop_sub[np.argmin(fit_sub)].copy()
        
        # 打印迭代信息
        print(f'Generation {t+1:2d} | Best Fitness= {fit_curve[t]:.6f} | w= {dynamic_inertia_weight(t, max_iter):.3f}')
    
    # 计算最终分类指标
    sf = np.where(gbest == 1)[0]
    sl_feat = feat[:, sf]
    error, acc, prec, rec, f1 = subset_eva_knn(sl_feat, label, opts)
    
    # 整理结果
    return {
        'sf': sf,                  # 筛选后的特征索引（PCA空间）
        'ff': sl_feat,             # 筛选后的特征矩阵
        'c': fit_curve,            # 适应度曲线
        'classification_metrics': {
            'error': error,        # 分类误差
            'accuracy': acc,       # 准确率
            'precision': prec,     # 精确率
            'recall': rec,         # 召回率
            'f1': f1               # F1分数
        }
    }