import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from LogisticRegressionTools_逻辑回归工具 import logistic_regression, predict,loss_function,sigmoid

print("通用一元逻辑回归训练+测试")
while True:
    date = input("请输入文件名：（建议第一行为名称，方便选择训练的两列数据）")
    if not os.path.exists(date): #当前目录找不到时，回退到脚本所在目录（VS Code默认从工作区根目录运行）
        date=os.path.join(os.path.dirname(os.path.abspath(__file__)),date)
    if os.path.exists(date):
        break
    print("文件不存在，请重新输入。")
df=pd.read_csv(date)
print("输入数据的表头:", df.columns.tolist())
X = input("输入需要训练的两列名称（参考表头）:（特征值）")
while X not in df.columns:
    X = input("表头中没有该列，请重新输入特征值列名：")
Y = input("输入需要训练的两列名称（参考表头）:（标签值：0，1）")
while True:
    if Y not in df.columns:
        Y = input("表头中没有该列，请重新输入标签值列名：")
    elif not df[Y].isin([0,1]).all(): #逻辑回归的标签必须0/1
        print("该列取值不是0/1，无法作为逻辑回归标签：")
        print(df[Y].value_counts())
        Y = input("请重新输入标签值列名：")
    else:
        break
print("0与1的分布情况：",df[Y].value_counts())
#散点图特征和标签之间的关系
plt.scatter(x=df[X],y=df[Y],c="red")
plt.legend(["‌Scatter plot‌"]) #显示图例
plt.xlabel(X) #x轴标签
plt.ylabel(Y) #y轴标签
plt.show()

#构建特征集和标签集
X=df[[X]] #构建特征集（一元：只保留所选的特征列）
y=df[Y].values #构建标签集
y=y.reshape(-1,1)

from sklearn.model_selection import train_test_split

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

size=input_number("训练集与测试集比例：(默认0.2)",0.2,0,1)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=size,random_state=0)

#数据的归一化处理
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

#初始化参数
dimension=X.shape[-1]
weight=np.full((dimension,1),0.1)
bias=0
alpha = input_number("梯度下降学习率：（默认1）",1,0)
iter = int(input_number("梯度下降训练轮次：（默认500）",500,0))

loss_history,weight_history,bias_history=logistic_regression(X_train,y_train,weight,bias,alpha,iter)
w_tr=weight_history[-1]
b_tr=bias_history[-1]
y_pred=predict(X_test,weight_history[-1],bias_history[-1])
testing_acc=100-np.mean(np.abs(y_pred-y_test))*100
print("逻辑回归测试集准确率:{:.2f}%".format(testing_acc))

#绘制损失曲线
loss_history_test= np.zeros(iter)
for i in range(iter):
    loss_history_test[i]=loss_function(X_test,y_test,weight_history[i],bias_history[i])
index=np.arange(0,iter,1)
plt.plot(index,loss_history,c='blue',linestyle='solid')
plt.plot(index,loss_history_test,c='red',linestyle='dashed')
plt.legend(["Training Loss","Test Loss"])
plt.xlabel("Number of Iteration")
plt.ylabel("Cost")
plt.show()

print("测试模型：（输入直接回车结束）")
print("特征顺序：",X.columns.tolist())
while True:
    sample=input("请输入{}的值：".format(X.columns[0]))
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

