import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from LogisticRegressionTools_逻辑回归工具 import logistic_regression, predict,loss_function,sigmoid

print("通用多元逻辑回归训练+测试")

#循环读取文件名：依次在 当前目录、脚本所在目录、data 子目录 中查找（VS Code默认从工作区根目录运行）
while True:
    date = input("请输入文件名：（建议第一行为名称，方便选择训练的数据列）")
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

#选择标签列：必须存在且取值只有0/1
Y = input("输入标签列名称（参考表头）（标签值：0，1）：")
while True:
    if Y not in df.columns:
        Y = input("表头中没有该列，请重新输入标签列名：")
    elif not df[Y].isin([0,1]).all(): #逻辑回归的标签必须0/1
        print("该列取值不是0/1，无法作为逻辑回归标签：")
        print(df[Y].value_counts())
        Y = input("请重新输入标签列名：")
    else:
        break
print("0与1的分布情况：")
print(df[Y].value_counts())

#选择特征列：逗号分隔多列，直接回车=自动选用其余所有数值列
while True:
    cols_in = input("输入特征列名（多个用逗号分隔，参考表头；直接回车=自动选用其余所有数值列）：")
    if cols_in.strip()=="":
        X_cols=[c for c in df.columns if c!=Y and pd.api.types.is_numeric_dtype(df[c])]
        removed=[c for c in df.columns if c!=Y and not pd.api.types.is_numeric_dtype(df[c])]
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
    if Y in cols:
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

#图1：标签分布柱状图
counts=df[Y].value_counts().sort_index()
plt.figure(figsize=(6,4))
plt.bar(counts.index.astype(str),counts.values,color="indianred")
plt.xlabel(Y); plt.ylabel("count"); plt.title("Label Distribution")
show_and_save("01_标签分布.png")

#图2：各特征与标签的散点子图
n=len(X_cols); ncol=3; nrow=int(np.ceil(n/ncol))
plt.figure(figsize=(5*ncol,3.5*nrow))
for i,c in enumerate(X_cols):
    plt.subplot(nrow,ncol,i+1)
    plt.scatter(df[c],df[Y],s=8,alpha=0.5,c="red")
    plt.xlabel(c); plt.ylabel(Y)
plt.tight_layout()
show_and_save("02_特征与标签散点.png")

#图3：各特征与标签的相关系数条形图
corr=df[X_cols+[Y]].corr()[Y].drop(Y)
plt.figure(figsize=(max(6,len(X_cols)*0.9),4))
plt.bar(corr.index,corr.values,color="steelblue")
plt.xticks(rotation=45,ha="right"); plt.ylabel("correlation"); plt.title("Feature-Label Correlation")
plt.tight_layout()
show_and_save("03_特征相关系数.png")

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

#构建特征集和标签集
X=df[X_cols]
y=df[Y].values.reshape(-1,1)

#分割与归一化
size=input_number("训练集与测试集比例：(默认0.2)",0.2,0,1)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=size,random_state=0)
scaler=MinMaxScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

#初始化参数并训练
dimension=X.shape[-1]
weight=np.full((dimension,1),0.1)
bias=0
alpha = input_number("梯度下降学习率：（默认1）",1,0)
iter = int(input_number("梯度下降训练轮次：（默认500）",500,0))

loss_history,weight_history,bias_history=logistic_regression(X_train,y_train,weight,bias,alpha,iter)

#测试集表现
y_pred=predict(X_test,weight_history[-1],bias_history[-1])
testing_acc=100-np.mean(np.abs(y_pred-y_test))*100
print("逻辑回归测试集准确率:{:.2f}%".format(testing_acc))

#逐轮记录测试损失、训练/测试准确率
loss_history_test=np.zeros(iter)
train_acc_history=np.zeros(iter)
test_acc_history=np.zeros(iter)
for i in range(iter):
    loss_history_test[i]=loss_function(X_test,y_test,weight_history[i],bias_history[i])
    train_acc_history[i]=100-np.mean(np.abs(predict(X_train,weight_history[i],bias_history[i])-y_train))*100
    test_acc_history[i]=100-np.mean(np.abs(predict(X_test,weight_history[i],bias_history[i])-y_test))*100

#图4：损失曲线
index=np.arange(0,iter,1)
plt.figure(figsize=(7,4.5))
plt.plot(index,loss_history,c="blue",linestyle="solid")
plt.plot(index,loss_history_test,c="red",linestyle="dashed")
plt.legend(["Training Loss","Test Loss"])
plt.xlabel("Number of Iteration"); plt.ylabel("Cost")
show_and_save("04_损失曲线.png")

#图5：准确率曲线
plt.figure(figsize=(7,4.5))
plt.plot(index,train_acc_history,c="blue",linestyle="solid")
plt.plot(index,test_acc_history,c="red",linestyle="dashed")
plt.legend(["Training Acc","Test Acc"])
plt.xlabel("Number of Iteration"); plt.ylabel("Accuracy (%)")
show_and_save("05_准确率曲线.png")

#图6：决策边界（1个特征=sigmoid曲线；2个特征=平面边界；更多无法在平面展示则跳过）
if dimension==1:
    xs=np.linspace(X_train.min()-0.1,X_train.max()+0.1,200).reshape(-1,1)
    ps=sigmoid(np.dot(xs,weight_history[-1])+bias_history[-1])
    plt.figure(figsize=(7,4.5))
    plt.scatter(X_train,y_train,s=12,alpha=0.5,c="gray",label="Training data")
    plt.plot(xs,ps,c="blue",linewidth=2,label="Sigmoid decision curve")
    plt.xlabel(X_cols[0]+" (normalized)"); plt.ylabel(Y)
    plt.legend()
    show_and_save("06_sigmoid决策曲线.png")
elif dimension==2:
    x1min,x1max=X_train[:,0].min()-0.1,X_train[:,0].max()+0.1
    x2min,x2max=X_train[:,1].min()-0.1,X_train[:,1].max()+0.1
    xx,yy=np.meshgrid(np.linspace(x1min,x1max,200),np.linspace(x2min,x2max,200))
    grid=np.c_[xx.ravel(),yy.ravel()]
    pp=sigmoid(np.dot(grid,weight_history[-1])+bias_history[-1]).reshape(xx.shape)
    plt.figure(figsize=(7,5.5))
    plt.contourf(xx,yy,pp,levels=20,cmap="RdBu_r",alpha=0.6)
    plt.contour(xx,yy,pp,levels=[0.5],colors="black")
    plt.scatter(X_train[:,0],X_train[:,1],c=y_train.ravel(),cmap="RdBu_r",s=12,edgecolors="k",linewidths=0.3)
    plt.xlabel(X_cols[0]+" (normalized)"); plt.ylabel(X_cols[1]+" (normalized)")
    plt.title("Decision Boundary (p=0.5)")
    show_and_save("06_决策边界.png")
else:
    print("特征有{}个，决策边界无法在平面图上展示，已跳过。".format(dimension))

#图7：测试集混淆矩阵
cm=np.zeros((2,2))
for t,p in zip(y_test.ravel(),y_pred.ravel()):
    cm[int(t),int(p)]+=1
plt.figure(figsize=(5,4.2))
plt.imshow(cm,cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j,i,int(cm[i,j]),ha="center",va="center",fontsize=14)
plt.xticks([0,1],["Pred 0","Pred 1"]); plt.yticks([0,1],["True 0","True 1"])
plt.colorbar(label="count")
show_and_save("07_混淆矩阵.png")

#图8：测试集预测概率分布（按真实类别分色）
probs=sigmoid(np.dot(X_test,weight_history[-1])+bias_history[-1]).ravel()
plt.figure(figsize=(7,4.5))
plt.hist(probs[y_test.ravel()==0],bins=20,alpha=0.65,color="steelblue",label="True 0")
plt.hist(probs[y_test.ravel()==1],bins=20,alpha=0.65,color="indianred",label="True 1")
plt.xlabel("Predicted probability of 1"); plt.ylabel("count"); plt.legend()
show_and_save("08_预测概率分布.png")

#测试模型：输入一组特征值实时预测
print("测试模型：（输入直接回车结束）")
print("特征顺序：",X_cols)
while True:
    if dimension==1:
        sample=input("请输入{}的值：".format(X_cols[0]))
    else:
        sample=input("请输入特征值（逗号分隔，共{}个，顺序同上）：".format(dimension))
    if sample=="":
        break
    try:
        x_new=np.array([float(v) for v in sample.split(",")]).reshape(1,-1)
    except ValueError:
        print("输入格式有误，请用逗号分隔的数字。")
        continue
    if x_new.shape[1]!=dimension:
        print("特征个数不匹配，应为{}个。".format(dimension))
        continue
    x_new=pd.DataFrame(x_new,columns=X.columns) #保持与训练时相同的列名，归一化参数才能对上
    x_new=scaler.transform(x_new) #与训练时相同的归一化
    probability=sigmoid(np.dot(x_new,weight_history[-1])+bias_history[-1])
    result=predict(x_new,weight_history[-1],bias_history[-1])
    print("预测标签：{}（为1的概率：{:.2f}%）".format(int(result[0,0]),probability[0,0]*100))
