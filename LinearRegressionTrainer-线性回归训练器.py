import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from LinearRegressionTools_线性回归工具 import scaler, loss_function, plot_loss_contour, plot_loss_surface_3d, gradient_descent_linear

print("通用多元线性回归训练+测试")

#循环读取文件名：依次在 当前目录、脚本所在目录、data 子目录 中查找（VS Code默认从工作区根目录运行）
while True:
    date=input("请输入文件名：（建议第一行为名称，方便选择训练的数据列）")
    base=os.path.dirname(os.path.abspath(__file__))
    found=None
    for cand in (date, os.path.join(base,date), os.path.join(base,"data",date)):
        if os.path.isfile(cand):
            found=cand
            break
    if found:
        date=found
        break
    print("文件不存在，请重新输入。")
df=pd.read_csv(date)
print("输入数据的表头:", df.columns.tolist())

#选择标签列：必须存在且为数值列
Y_name=input("输入标签列名称（参考表头）（要预测的列）：")
while True:
    if Y_name not in df.columns:
        Y_name=input("表头中没有该列，请重新输入标签列名：")
    elif not pd.api.types.is_numeric_dtype(df[Y_name]):
        Y_name=input("该列不是数值列，请重新输入标签列名：")
    else:
        break

#选择特征列：逗号分隔多列，直接回车=自动选用其余所有数值列
while True:
    cols_in=input("输入特征列名（多个用逗号分隔，参考表头；直接回车=自动选用其余所有数值列）：")
    if cols_in.strip()=="":
        X_cols=[c for c in df.columns if c!=Y_name and pd.api.types.is_numeric_dtype(df[c])]
        removed=[c for c in df.columns if c!=Y_name and not pd.api.types.is_numeric_dtype(df[c])]
        if removed:
            print("已自动剔除非数值列：",removed)
        if len(X_cols)==0:
            print("没有可用的数值特征列，请手动输入。")
            continue
        break
    cols=[c.strip() for c in cols_in.split(",") if c.strip()!=""]
    missing=[c for c in cols if c not in df.columns]
    if missing:
        print("以下列不在表头中：",missing)
        continue
    if Y_name in cols:
        print("特征列不能包含标签列！")
        continue
    nonnum=[c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if nonnum:
        print("以下列不是数值列：",nonnum)
        continue
    X_cols=cols
    break
print("使用的特征列：",X_cols)

#图片保存目录：plots/训练时间戳
plot_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)),"plots",datetime.now().strftime("%Y%m%d-%H%M%S"))
os.makedirs(plot_dir,exist_ok=True)
def show_and_save(name):
    plt.savefig(os.path.join(plot_dir,name),dpi=150,bbox_inches="tight")
    plt.show()
    plt.close()

#循环读取一个数字：回车用默认值，非法或超范围的输入重新提示
def input_number(prompt,default,minv=None,maxv=None):
    while True:
        s=input(prompt)
        if s=="":
            return default
        try:
            v=float(s)
        except ValueError:
            print("请输入数字。")
            continue
        if (minv is not None and v<=minv) or (maxv is not None and v>=maxv):
            print("取值超出范围，请重新输入。")
            continue
        return v

#图1：各特征与标签的散点子图
n=len(X_cols); ncol=3; nrow=int(np.ceil(n/ncol))
plt.figure(figsize=(5*ncol,3.5*nrow))
for i,c in enumerate(X_cols):
    plt.subplot(nrow,ncol,i+1)
    plt.scatter(df[c],df[Y_name],s=8,alpha=0.5,c="red")
    plt.xlabel(c); plt.ylabel(Y_name)
plt.tight_layout()
show_and_save("01_特征与标签散点.png")

#构建特征集和标签集
X=df[X_cols].values
y=df[Y_name].values.reshape(-1,1)

#将数据集按比例分割为训练集和测试集
size=input_number("训练集与测试集比例：(默认0.2)",0.2,0,1)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=size,random_state=0)

#数据归一化处理（先记录min/max，测试模型时用于归一化和反归一化）
x_min=X_train.min(axis=0)
x_max=X_train.max(axis=0)
y_min=y_train.min(axis=0)
y_max=y_train.max(axis=0)
y_train_raw,y_test_raw=y_train.copy(),y_test.copy() #保留原始尺度，画图用
X_train,X_test=scaler(X_train,X_test)
y_train,y_test=scaler(y_train,y_test)

#手写多元梯度下降训练
alpha=input_number("梯度下降学习率：（默认0.1）",0.1,0)
iter=int(input_number("梯度下降训练轮次：（默认500）",500,0))
dimension=X_train.shape[1]
w0=np.full((dimension,1),0.1)
b0=0
l_hist,w_hist,b_hist=gradient_descent_linear(X_train,y_train,w0,b0,alpha,iter)
w_gd=w_hist[-1]
b_gd=b_hist[-1]
print("手写梯度下降最终损失：",l_hist[-1])
print("weight:",w_gd.ravel())
print("bias:",b_gd)

#图2：损失曲线
index=np.arange(0,iter,1)
plt.figure(figsize=(7,4.5))
plt.plot(index,l_hist,c="blue")
plt.xlabel("Number of Iteration"); plt.ylabel("MSE Cost")
show_and_save("02_损失曲线.png")

#sklearn对照验证
model=LinearRegression(fit_intercept=True)
model.fit(X_train,y_train)
print("sklearn weight:",model.coef_.ravel())
print("sklearn bias:",model.intercept_)
print("梯度下降 训练集均方误差：",loss_function(X_train,y_train,w_gd,b_gd))
print("梯度下降 测试集均方误差：",loss_function(X_test,y_test,w_gd,b_gd))
print("sklearn 训练集均方误差：",loss_function(X_train,y_train,model.coef_.T,model.intercept_))
print("sklearn 测试集均方误差：",loss_function(X_test,y_test,model.coef_.T,model.intercept_))

#反归一化回原尺度的预测值
def to_original(pred_norm):
    return pred_norm*(y_max-y_min)+y_min

pred_train_gd=to_original(np.dot(X_train,w_gd)+b_gd)
pred_test_gd=to_original(np.dot(X_test,w_gd)+b_gd)
pred_test_sk=to_original(np.dot(X_test,model.coef_.T)+model.intercept_)

#图3：预测值与真实值对比（手写GD与sklearn对照，虚线为完美预测线）
plt.figure(figsize=(6,5.5))
plt.scatter(y_test_raw,pred_test_gd,s=15,alpha=0.5,c="red",label="GD model")
plt.scatter(y_test_raw,pred_test_sk,s=15,alpha=0.5,c="limegreen",label="sklearn model")
lo=min(y_test_raw.min(),pred_test_gd.min(),pred_test_sk.min())
hi=max(y_test_raw.max(),pred_test_gd.max(),pred_test_sk.max())
plt.plot([lo,hi],[lo,hi],"k--",label="Perfect prediction")
plt.xlabel("True "+Y_name); plt.ylabel("Predicted "+Y_name); plt.legend()
show_and_save("03_预测与真实对比.png")

#图4：残差图（残差=预测-真实，看误差结构）
resid=pred_test_gd-y_test_raw
plt.figure(figsize=(7,4.5))
plt.scatter(pred_test_gd,resid,s=15,alpha=0.5,c="purple")
plt.axhline(0,color="black",linestyle="--")
plt.xlabel("Predicted "+Y_name); plt.ylabel("Residual")
show_and_save("04_残差图.png")

#图5：残差直方图（看误差是否近似正态）
plt.figure(figsize=(7,4.5))
plt.hist(resid,bins=30,color="purple",alpha=0.75)
plt.xlabel("Residual"); plt.ylabel("count")
show_and_save("05_残差直方图.png")

#图6：特征权重柱状图（归一化后权重可直接比较大小）
plt.figure(figsize=(max(6,len(X_cols)*0.9),4.5))
plt.bar(X_cols,w_gd.ravel(),color="steelblue")
plt.xticks(rotation=45,ha="right"); plt.ylabel("weight (normalized)")
plt.title("Feature Weights (GD)")
plt.tight_layout()
show_and_save("06_特征权重.png")

#一元时：损失等高线与3D曲面（调用工具库绘制，红星为梯度下降找到的最优解）
if dimension==1:
    plot_loss_contour(X_train,y_train,true_w=float(w_gd[0,0]),true_b=float(b_gd),save_path=os.path.join(plot_dir,"07_损失等高线.png"))
    plot_loss_surface_3d(X_train,y_train,true_w=float(w_gd[0,0]),true_b=float(b_gd),save_path=os.path.join(plot_dir,"08_损失曲面3D.png"))
else:
    print("特征有{}个，损失等高线/3D曲面只支持一元展示，已跳过。".format(dimension))

#测试模型：输入一组特征值实时预测（反归一化回原尺度）
print("测试模型：（输入直接回车结束）")
print("特征顺序：",X_cols)
while True:
    if dimension==1:
        x_in=input("请输入{}的值：".format(X_cols[0]))
    else:
        x_in=input("请输入特征值（逗号分隔，共{}个，顺序同上）：".format(dimension))
    if x_in=="":
        break
    try:
        x_new=np.array([float(v) for v in x_in.split(",")]).reshape(1,-1)
    except ValueError:
        print("输入格式有误，请用逗号分隔的数字。")
        continue
    if x_new.shape[1]!=dimension:
        print("特征个数不匹配，应为{}个。".format(dimension))
        continue
    x_norm=(x_new-x_min)/(x_max-x_min) #与训练时相同的归一化
    y_norm=np.dot(x_norm,w_gd)+b_gd
    y_new=y_norm*(y_max-y_min)+y_min #反归一化回原尺度
    print("预测{}：{:.4f}".format(Y_name,y_new[0,0]))
