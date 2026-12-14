import os
import numpy as np #导入Numpy库
import pandas as pd
import matplotlib.pyplot as plt #python的画图工具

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

print("通用一元线性回归训练+测试")
while True:
    date=input("请输入文件名：（建议第一行为名称，方便选择训练的两列数据）")
    if not os.path.exists(date): #当前目录找不到时，回退到脚本所在目录（VS Code默认从工作区根目录运行）
        date=os.path.join(os.path.dirname(os.path.abspath(__file__)),date)
    if os.path.exists(date):
        break
    print("文件不存在，请重新输入。")
df=pd.read_csv(date)
print("输入数据的表头:", df.columns.tolist())
X_name=input("输入需要训练的两列名称（参考表头）:（特征值）")
while X_name not in df.columns:
    X_name=input("表头中没有该列，请重新输入特征值列名：")
Y_name=input("输入需要训练的两列名称（参考表头）:（标签值）")
while Y_name not in df.columns:
    Y_name=input("表头中没有该列，请重新输入标签值列名：")

#构建特征集和标签集
X=np.array(df[X_name])
y=np.array(df[Y_name])
X=X.reshape(len(X),1) #把数据矩阵化
y=y.reshape(len(y),1)

#将数据集按比例分割为训练集和测试集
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

#数据归一化处理（先记录min/max，测试模型时用于归一化和反归一化）
x_min=X_train.min(axis=0)
x_max=X_train.max(axis=0)
y_min=y_train.min(axis=0)
y_max=y_train.max(axis=0)
X_train,X_test=scaler(X_train,X_test)
y_train,y_test=scaler(y_train,y_test)

#归一化后的散点图
plt.plot(X_train,y_train,'r.',label='Training data')
plt.xlabel(X_name) #x轴标签
plt.ylabel(Y_name) #y轴标签
plt.legend()#显示图例
plt.show()#显示绘图结果

#直接调用python中的线性回归函数
from sklearn.linear_model import LinearRegression
model=LinearRegression(fit_intercept=True)
model.fit(X_train,y_train)

w=model.coef_
b=model.intercept_

print("weight:",w)
print("bias:",b)

#采用均方误差来判断预测的效果
def loss_fun(X,y,weight,bias):
    y_hat=weight*X+bias
    loss=y_hat-y
    cost=np.sum(loss**2)/(2*len(X))
    return cost

def loss_function(X,y,weight,bias):
    y_hat=weight*X+bias #这是wx+b的结果    
    loss=y_hat-y
    cost=np.sum(loss**2)/(2*len(X))
    return cost

print("训练集均方误差：",loss_fun(X_train,y_train,w,b))
print("测试集均方误差：",loss_fun(X_test,y_test,w,b))

#用求出的weight和bias画拟合直线
y_pred=w*X_train+b
plt.plot(X_train,y_train,'r.',label='Training data')
plt.plot(X_train,y_pred,'b-',label='Fitting line')
plt.xlabel(X_name) #x轴标签
plt.ylabel(Y_name) #y轴标签
plt.legend()
plt.show()

#测试模型：输入特征值，预测对应的标签值（反归一化回原尺度）
print("测试模型：（输入直接回车结束）")
while True:
    x_in=input("请输入一个{}的值：".format(X_name))
    if x_in=="":
        break
    try:
        x_new=np.array([float(x_in)]).reshape(1,-1)
    except ValueError:
        print("输入格式有误，请输入数字。")
        continue
    x_norm=(x_new-x_min)/(x_max-x_min) #与训练时相同的归一化
    y_norm=w*x_norm+b
    y_new=y_norm*(y_max-y_min)+y_min #反归一化回原尺度
    print("预测{}：{:.4f}".format(Y_name,y_new[0,0]))