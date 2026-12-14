import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#建立逻辑回归模型
def sigmoid(z):
    y_hat = 1/(1+np.exp(-z))
    return y_hat

def loss_function(X,y,w,b):
    y_hat=sigmoid(np.dot(X,w)+b)
    loss=-((y*np.log(y_hat))+(1-y)*np.log(1-y_hat))
    cost=np.sum(loss)/X.shape[0]
    return cost

def gradient_descent(X,y,w,b,lr,iter):
    l_history=np.zeros(iter)
    w_history=np.zeros((iter,w.shape[0],w.shape[1]))
    b_history=np.zeros(iter)
    for i in range(iter):
        y_hat=sigmoid(np.dot(X,w)+b)
        der_w=np.dot(X.T,((y_hat-y)))/X.shape[0]
        der_b=np.sum(y_hat-y)/X.shape[0]
        w=w-lr*der_w
        b=b-lr*der_b
        l_history[i]=loss_function(X,y,w,b)
        w_history[i]=w
        b_history[i]=b
    return l_history,w_history,b_history

def predict(X,w,b):
    z=np.dot(X,w)+b
    y_hat=sigmoid(z)
    y_pred=np.zeros((y_hat.shape[0],1))
    for i in range(y_hat.shape[0]):
        if y_hat[i,0]<0.5:
            y_pred[i,0]=0
        else:
            y_pred[i,0]=1
    return y_pred

def logistic_regression(X,y,w,b,lr,iter):
    l_history,w_history,b_history=gradient_descent(X,y,w,b,lr,iter)
    print("训练集最终损失：",l_history[-1])
    y_pred=predict(X,w_history[-1],b_history[-1])
    training_acc=100-np.mean(np.abs(y_pred-y))*100
    print("逻辑回归训练准确率：{:.2f}".format(training_acc))
    return l_history,w_history,b_history