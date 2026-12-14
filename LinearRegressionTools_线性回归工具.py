import numpy as np
import matplotlib.pyplot as plt

#数据归一化处理
def scaler(train,test):
    min=train.min(axis=0)
    max=train.max(axis=0)
    gap=max-min
    train=train-min
    train=train/gap
    test=test-min
    test=test/gap
    return train,test

#定义损失函数
def loss_function(X,y,weight,bias):
    y_hat=np.dot(X,weight)+bias #多元时weight为(k,1)向量，一元时为(1,1)，两者结果一致
    loss=y_hat-y
    cost=np.sum(loss**2)/(2*len(X))
    return cost
 
def plot_loss_contour(X, y, w_range=(-2, 6), b_range=(-5, 7), 
                      resolution=100, levels=30, cmap='viridis',
                      true_w=None, true_b=None, save_path=None):
    """
    绘制线性回归损失函数 J(w, b) 的轮廓图。
    
    参数:
        X, y: 训练数据
        w_range, b_range: w 和 b 的探索范围 (元组)
        resolution: 网格的精细度 (网格点数)
        levels: 等高线的层数
        cmap: 颜色映射方案
        true_w, true_b: (可选) 真实的最优参数，用于在图上标记红星
    """
    # 1. 生成网格
    w_vals = np.linspace(w_range[0], w_range[1], resolution)
    b_vals = np.linspace(b_range[0], b_range[1], resolution)
    W_grid, B_grid = np.meshgrid(w_vals, b_vals)
    
    # 2. 计算损失矩阵 (这里假设你已经定义了 compute_loss 函数)
    # 注意：为了代码独立，这里直接写 MSE 公式
    Loss_grid = np.zeros_like(W_grid)
    m = len(y)
    for i in range(resolution):
        for j in range(resolution):
            w = W_grid[i, j]
            b = B_grid[i, j]
            y_pred = w * X + b
            Loss_grid[i, j] = np.mean((y_pred - y) ** 2) / 2  # 除以2是为了方便求导，不影响形状

    # 3. 开始绘图
    plt.figure(figsize=(10, 6))
    contour = plt.contourf(W_grid, B_grid, Loss_grid, levels=levels, cmap=cmap, alpha=0.9)
    line_contour = plt.contour(W_grid, B_grid, Loss_grid, levels=levels//2, colors='black', linewidths=0.5)
    
    # 4. 标记真实最优解
    if true_w is not None and true_b is not None:
        plt.plot(true_w, true_b, 'r*', markersize=15, label=f'True optimal (w={true_w}, b={true_b})')
        plt.legend()
        
    # 5. 修饰
    plt.colorbar(contour, label='Loss (MSE)')
    plt.clabel(line_contour, inline=True, fontsize=8)
    plt.xlabel('Weight (w)')
    plt.ylabel('Bias (b)')
    plt.title('Loss Function Contour Plot')
    plt.grid(True, linestyle='--', alpha=0.3)
    if save_path:
        plt.savefig(save_path,dpi=150,bbox_inches='tight')
    plt.show()


 # 导入3D绘图工具

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_loss_surface_3d(X, y, w_range=(-2, 6), b_range=(-5, 7),
                         resolution=50, cmap='viridis',
                         true_w=None, true_b=None, save_path=None):
    """
    绘制线性回归损失函数 J(w, b) 的三维曲面图（碗状图）。
    """
    # ========== 1. 生成网格 ==========
    w_vals = np.linspace(w_range[0], w_range[1], resolution)
    b_vals = np.linspace(b_range[0], b_range[1], resolution)
    W_grid, B_grid = np.meshgrid(w_vals, b_vals)

    # ========== 2. 计算损失矩阵 ==========
    Loss_grid = np.zeros_like(W_grid)
    m = len(y)
    for i in range(resolution):
        for j in range(resolution):
            w = W_grid[i, j]
            b = B_grid[i, j]
            y_pred = w * X + b
            Loss_grid[i, j] = np.mean((y_pred - y) ** 2) / 2

    # ========== 3. 用正规方程求真正的最优解 (w*, b*) ==========
    # 线性回归解析解: w = Cov(X,y)/Var(X), b = mean(y) - w*mean(X)
    X_mean = np.mean(X)
    y_mean = np.mean(y)
    w_opt = np.sum((X - X_mean) * (y - y_mean)) / np.sum((X - X_mean) ** 2)
    b_opt = y_mean - w_opt * X_mean
    # 计算该最优解对应的损失（真正的最低点）
    y_pred_opt = w_opt * X + b_opt
    loss_opt = np.mean((y_pred_opt - y) ** 2) / 2
    print(f"真正的最优解: w* = {w_opt:.4f}, b* = {b_opt:.4f}, loss = {loss_opt:.4f}")

    # ========== 4. 创建 3D 画布 ==========
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # ========== 5. 绘制 3D 曲面 ==========
    surf = ax.plot_surface(W_grid, B_grid, Loss_grid,
                           cmap=cmap,
                           edgecolor='none',
                           alpha=0.9,
                           antialiased=True)

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Loss (MSE)')

    # ========== 6. 标记真正的最优解（碗底，红星）==========
    ax.scatter(w_opt, b_opt, loss_opt,
               color='red', marker='*', s=300,
               label=f'Optimal (w={w_opt:.2f}, b={b_opt:.2f})',
               zorder=10)

    # ========== 7. 可选：标记生成数据的真实参数（绿三角）==========
    if true_w is not None and true_b is not None:
        y_pred_true = true_w * X + true_b
        loss_true = np.mean((y_pred_true - y) ** 2) / 2
        ax.scatter(true_w, true_b, loss_true,
                   color='lime', marker='^', s=150,
                   label=f'True params (w={true_w}, b={true_b})',
                   zorder=10)

    # ========== 8. 修饰 ==========
    ax.set_xlabel('Weight (w)', fontsize=12)
    ax.set_ylabel('Bias (b)', fontsize=12)
    ax.set_zlabel('Loss (MSE)', fontsize=12)
    ax.set_title('3D Loss Surface (Bowl Shape)', fontsize=14)
    ax.view_init(elev=30, azim=45)
    ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path,dpi=150,bbox_inches='tight')
    plt.show()

#多元梯度下降训练线性回归：X为(n,k)，w为(k,1)，b为标量，返回逐轮的损失与参数历史
def gradient_descent_linear(X,y,w,b,lr,iter):
    l_history=np.zeros(iter)
    w_history=np.zeros((iter,w.shape[0],w.shape[1]))
    b_history=np.zeros(iter)
    for i in range(iter):
        y_hat=np.dot(X,w)+b
        der_w=np.dot(X.T,(y_hat-y))/X.shape[0]
        der_b=np.sum(y_hat-y)/X.shape[0]
        w=w-lr*der_w
        b=b-lr*der_b
        l_history[i]=loss_function(X,y,w,b)
        w_history[i]=w
        b_history[i]=b
    return l_history,w_history,b_history



