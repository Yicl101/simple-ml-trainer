import os
import io
import base64
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") #服务器后台画图，不弹窗
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from LogisticRegressionTools_逻辑回归工具 import predict, loss_function, sigmoid
from LinearRegressionTools_线性回归工具 import (scaler, loss_function as lin_loss,
    plot_loss_contour, plot_loss_surface_3d, gradient_descent_linear)

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=50*1024*1024

DATASETS={} #id -> {"name":...,"df":...}
STATE={}    #最近一次训练出的模型，供“测试模型”使用
IMAGES=[]   #最近一次训练的全部图表

def add_fig(name):
    buf=io.BytesIO()
    plt.savefig(buf,format="png",dpi=130,bbox_inches="tight")
    plt.close()
    IMAGES.append({"name":name,"b64":base64.b64encode(buf.getvalue()).decode()})

#----------------训练：逻辑回归（多元）----------------
def train_logistic(df,label,features,test_size,lr,iters):
    X=df[features]
    y=df[label].values.reshape(-1,1)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=0)
    scaler=MinMaxScaler()
    X_train=scaler.fit_transform(X_train)
    X_test=scaler.transform(X_test)

    dimension=X.shape[-1]
    weight=np.full((dimension,1),0.1)
    bias=0
    loss_history,weight_history,bias_history=gradient_descent_logistic(
        X_train,y_train,weight,bias,lr,iters)

    y_pred=predict(X_test,weight_history[-1],bias_history[-1])
    test_acc=100-np.mean(np.abs(y_pred-y_test))*100
    train_acc=100-np.mean(np.abs(predict(X_train,weight_history[-1],bias_history[-1])-y_train))*100

    #逐轮损失与准确率
    loss_test=np.zeros(iters); acc_tr=np.zeros(iters); acc_te=np.zeros(iters)
    for i in range(iters):
        loss_test[i]=loss_function(X_test,y_test,weight_history[i],bias_history[i])
        acc_tr[i]=100-np.mean(np.abs(predict(X_train,weight_history[i],bias_history[i])-y_train))*100
        acc_te[i]=100-np.mean(np.abs(predict(X_test,weight_history[i],bias_history[i])-y_test))*100

    #图1：标签分布
    counts=df[label].value_counts().sort_index()
    plt.figure(figsize=(6,4))
    plt.bar(counts.index.astype(str),counts.values,color="indianred")
    plt.xlabel(label); plt.ylabel("count"); plt.title("Label Distribution")
    add_fig("01 标签分布")

    #图2：特征与标签散点
    n=len(features); ncol=min(3,n); nrow=int(np.ceil(n/ncol))
    plt.figure(figsize=(5*ncol,3.5*nrow))
    for i,c in enumerate(features):
        plt.subplot(nrow,ncol,i+1)
        plt.scatter(df[c],df[label],s=8,alpha=0.5,c="red")
        plt.xlabel(c); plt.ylabel(label)
    plt.tight_layout()
    add_fig("02 特征与标签散点")

    #图3：相关系数
    corr=df[features+[label]].corr()[label].drop(label)
    plt.figure(figsize=(max(6,len(features)*0.9),4))
    plt.bar(corr.index,corr.values,color="steelblue")
    plt.xticks(rotation=45,ha="right"); plt.ylabel("correlation"); plt.title("Feature-Label Correlation")
    plt.tight_layout()
    add_fig("03 特征相关系数")

    #图4：损失曲线
    idx=np.arange(0,iters,1)
    plt.figure(figsize=(7,4.5))
    plt.plot(idx,loss_history,c="blue"); plt.plot(idx,loss_test,c="red",linestyle="dashed")
    plt.legend(["Training Loss","Test Loss"])
    plt.xlabel("Number of Iteration"); plt.ylabel("Cost")
    add_fig("04 损失曲线")

    #图5：准确率曲线
    plt.figure(figsize=(7,4.5))
    plt.plot(idx,acc_tr,c="blue"); plt.plot(idx,acc_te,c="red",linestyle="dashed")
    plt.legend(["Training Acc","Test Acc"])
    plt.xlabel("Number of Iteration"); plt.ylabel("Accuracy (%)")
    add_fig("05 准确率曲线")

    #图6：决策边界（1特征=sigmoid曲线，2特征=平面边界，更多跳过）
    notes=""
    if dimension==1:
        xs=np.linspace(X_train.min()-0.1,X_train.max()+0.1,200).reshape(-1,1)
        ps=sigmoid(np.dot(xs,weight_history[-1])+bias_history[-1])
        plt.figure(figsize=(7,4.5))
        plt.scatter(X_train,y_train,s=12,alpha=0.5,c="gray",label="Training data")
        plt.plot(xs,ps,c="blue",linewidth=2,label="Sigmoid decision curve")
        plt.xlabel(features[0]+" (normalized)"); plt.ylabel(label); plt.legend()
        add_fig("06 sigmoid决策曲线")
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
        plt.xlabel(features[0]+" (normalized)"); plt.ylabel(features[1]+" (normalized)")
        plt.title("Decision Boundary (p=0.5)")
        add_fig("06 决策边界")
    else:
        notes=f"共 {dimension} 个特征，决策边界无法在平面图展示，已跳过（其余图表不受影响）。"

    #图7：混淆矩阵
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
    add_fig("07 混淆矩阵")

    #图8：预测概率分布
    probs=sigmoid(np.dot(X_test,weight_history[-1])+bias_history[-1]).ravel()
    plt.figure(figsize=(7,4.5))
    plt.hist(probs[y_test.ravel()==0],bins=20,alpha=0.65,color="steelblue",label="True 0")
    plt.hist(probs[y_test.ravel()==1],bins=20,alpha=0.65,color="indianred",label="True 1")
    plt.xlabel("Predicted probability of 1"); plt.ylabel("count"); plt.legend()
    add_fig("08 预测概率分布")

    TN,FP,FN,TP=cm[0,0],cm[0,1],cm[1,0],cm[1,1]
    precision=TP/(TP+FP) if TP+FP>0 else float("nan")
    recall=TP/(TP+FN) if TP+FN>0 else float("nan")
    f1=2*precision*recall/(precision+recall) if precision+recall>0 else float("nan")

    STATE.clear()
    STATE.update(model="logistic",features=features,columns=list(X.columns),
                 scaler=scaler,w=weight_history[-1],b=bias_history[-1])

    metrics=[{"name":"训练集准确率","value":f"{train_acc:.2f}%"},
             {"name":"测试集准确率","value":f"{test_acc:.2f}%"},
             {"name":"最终训练损失","value":f"{loss_history[-1]:.4f}"},
             {"name":"精确率","value":f"{precision:.2f}"},
             {"name":"召回率","value":f"{recall:.2f}"},
             {"name":"F1 分数","value":f"{f1:.2f}"}]
    return metrics,notes

def gradient_descent_logistic(X,y,w,b,lr,iter):
    l_history=np.zeros(iter)
    w_history=np.zeros((iter,w.shape[0],w.shape[1]))
    b_history=np.zeros(iter)
    for i in range(iter):
        y_hat=sigmoid(np.dot(X,w)+b)
        der_w=np.dot(X.T,(y_hat-y))/X.shape[0]
        der_b=np.sum(y_hat-y)/X.shape[0]
        w=w-lr*der_w
        b=b-lr*der_b
        l_history[i]=loss_function(X,y,w,b)
        w_history[i]=w
        b_history[i]=b
    return l_history,w_history,b_history

#----------------训练：线性回归（多元）----------------
def train_linear(df,label,features,test_size,lr,iters):
    X=df[features].values
    y=df[label].values.reshape(-1,1)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=0)

    x_min=X_train.min(axis=0); x_max=X_train.max(axis=0)
    y_min=y_train.min(axis=0); y_max=y_train.max(axis=0)
    y_train_raw,y_test_raw=y_train.copy(),y_test.copy()
    X_train,X_test=scaler(X_train,X_test)
    y_train,y_test=scaler(y_train,y_test)

    dimension=X_train.shape[1]
    w0=np.full((dimension,1),0.1); b0=0
    l_hist,w_hist,b_hist=gradient_descent_linear(X_train,y_train,w0,b0,lr,iters)
    w_gd=w_hist[-1]; b_gd=b_hist[-1]

    model=LinearRegression(fit_intercept=True)
    model.fit(X_train,y_train)
    gd_test=lin_loss(X_test,y_test,w_gd,b_gd)
    sk_test=lin_loss(X_test,y_test,model.coef_.T,model.intercept_)
    r2=model.score(X_test,y_test)

    #图1：特征与标签散点
    n=len(features); ncol=min(3,n); nrow=int(np.ceil(n/ncol))
    plt.figure(figsize=(5*ncol,3.5*nrow))
    for i,c in enumerate(features):
        plt.subplot(nrow,ncol,i+1)
        plt.scatter(df[c],df[label],s=8,alpha=0.5,c="red")
        plt.xlabel(c); plt.ylabel(label)
    plt.tight_layout()
    add_fig("01 特征与标签散点")

    #图2：损失曲线
    idx=np.arange(0,iters,1)
    plt.figure(figsize=(7,4.5))
    plt.plot(idx,l_hist,c="blue")
    plt.xlabel("Number of Iteration"); plt.ylabel("MSE Cost")
    add_fig("02 损失曲线")

    #反归一化预测
    def to_original(p): return p*(y_max-y_min)+y_min
    pred_test_gd=to_original(np.dot(X_test,w_gd)+b_gd)
    pred_test_sk=to_original(np.dot(X_test,model.coef_.T)+model.intercept_)

    #图3：预测与真实对比
    plt.figure(figsize=(6,5.5))
    plt.scatter(y_test_raw,pred_test_gd,s=15,alpha=0.5,c="red",label="GD model")
    plt.scatter(y_test_raw,pred_test_sk,s=15,alpha=0.5,c="limegreen",label="sklearn model")
    lo=min(y_test_raw.min(),pred_test_gd.min(),pred_test_sk.min())
    hi=max(y_test_raw.max(),pred_test_gd.max(),pred_test_sk.max())
    plt.plot([lo,hi],[lo,hi],"k--",label="Perfect prediction")
    plt.xlabel("True "+label); plt.ylabel("Predicted "+label); plt.legend()
    add_fig("03 预测与真实对比")

    #图4：残差图
    resid=pred_test_gd-y_test_raw
    plt.figure(figsize=(7,4.5))
    plt.scatter(pred_test_gd,resid,s=15,alpha=0.5,c="purple")
    plt.axhline(0,color="black",linestyle="--")
    plt.xlabel("Predicted "+label); plt.ylabel("Residual")
    add_fig("04 残差图")

    #图5：残差直方图
    plt.figure(figsize=(7,4.5))
    plt.hist(resid,bins=30,color="purple",alpha=0.75)
    plt.xlabel("Residual"); plt.ylabel("count")
    add_fig("05 残差直方图")

    #图6：特征权重柱状图
    plt.figure(figsize=(max(6,len(features)*0.9),4.5))
    plt.bar(features,w_gd.ravel(),color="steelblue")
    plt.xticks(rotation=45,ha="right"); plt.ylabel("weight (normalized)")
    plt.title("Feature Weights (GD)")
    plt.tight_layout()
    add_fig("06 特征权重")

    #一元：损失等高线+3D曲面（save_path 传 BytesIO 直接存进内存）
    notes=""
    if dimension==1:
        buf=io.BytesIO()
        plot_loss_contour(X_train,y_train,true_w=float(w_gd[0,0]),true_b=float(b_gd),save_path=buf)
        IMAGES.append({"name":"07 损失等高线","b64":base64.b64encode(buf.getvalue()).decode()})
        plt.close("all")
        buf=io.BytesIO()
        plot_loss_surface_3d(X_train,y_train,true_w=float(w_gd[0,0]),true_b=float(b_gd),save_path=buf)
        IMAGES.append({"name":"08 损失曲面3D","b64":base64.b64encode(buf.getvalue()).decode()})
        plt.close("all")
    else:
        notes=f"共 {dimension} 个特征，损失等高线/3D曲面只支持一元展示，已跳过。"

    STATE.clear()
    STATE.update(model="linear",features=features,x_min=x_min,x_max=x_max,
                 y_min=y_min,y_max=y_max,w=w_gd,b=b_gd)

    metrics=[{"name":"GD 最终损失","value":f"{l_hist[-1]:.6f}"},
             {"name":"GD 测试集MSE","value":f"{gd_test:.6f}"},
             {"name":"sklearn 测试集MSE","value":f"{sk_test:.6f}"},
             {"name":"R²（测试集）","value":f"{r2:.4f}"}]
    return metrics,notes

#----------------路由----------------
PAGE="""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>傻瓜式通用模型训练器 2.1</title>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f5f6fa;color:#2f3640}
 .wrap{max-width:1100px;margin:0 auto;padding:16px}
 h1{font-size:22px}
 .step{background:#fff;border-radius:10px;padding:14px 16px;margin:12px 0;box-shadow:0 1px 4px rgba(0,0,0,.08)}
 .step h2{font-size:16px;margin:0 0 10px;color:#273c75}
 select,input[type=number],input[type=text]{padding:6px 8px;border:1px solid #dcdde1;border-radius:6px;margin:2px 4px 2px 0}
 button{background:#273c75;color:#fff;border:none;border-radius:6px;padding:8px 18px;cursor:pointer;font-size:14px}
 button:hover{background:#4062bb} button:disabled{background:#999;cursor:not-allowed}
 .chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
 .chips label{background:#f1f2f6;border:1px solid #dcdde1;border-radius:14px;padding:4px 10px;font-size:13px;cursor:pointer}
 table{border-collapse:collapse;font-size:12px;margin-top:8px} td,th{border:1px solid #dcdde1;padding:3px 8px}
 .cards{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:10px}
 .card{background:#e8f0fe;border-radius:8px;padding:10px 14px;min-width:130px}
 .card b{display:block;font-size:20px;color:#273c75}
 .imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:14px}
 .imgs figure{margin:0;background:#fff;padding:8px;border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
 .imgs img{width:100%} .imgs figcaption{text-align:center;font-size:13px;padding-top:4px}
 #msg{min-height:20px} .ok{color:#218c74} .err{color:#c23616}
 .pred input{width:110px}
 #result{font-size:20px;font-weight:bold;color:#273c75;margin-top:10px}
 .hide{display:none}
</style>
</head>
<body>
<div class="wrap">
<h1>🧠 傻瓜式通用模型训练器 2.1</h1>
<div id="msg"></div>

<div class="step"><h2>第 1 步：选择数据</h2>
  <select id="dsSel"><option value="">— 选择目录里的 CSV —</option></select>
  <button onclick="loadSelected()">载入</button>
  &nbsp;或上传：<input type="file" id="dsFile" accept=".csv">
  <button onclick="uploadFile()">载入上传的文件</button>
  <div id="preview"></div>
</div>

<div class="step"><h2>第 2 步：选模型与数据列</h2>
  模型：
  <label><input type="radio" name="model" value="linear" checked onchange="renderCols()">线性回归（预测数值）</label>
  <label><input type="radio" name="model" value="logistic" onchange="renderCols()">逻辑回归（预测 0/1）</label>
  <div style="margin-top:8px">标签列（要预测的列）：<select id="labelSel" onchange="renderCols()"></select></div>
  <div style="margin-top:8px">特征列：
    <button onclick="toggleAll(true)">全选</button> <button onclick="toggleAll(false)">全不选</button>
    <div class="chips" id="featBox"></div></div>
</div>

<div class="step"><h2>第 3 步：训练参数（不改直接下一步也行）</h2>
  测试集比例 <input type="number" id="testSize" value="0.2" step="0.05" min="0.05" max="0.9">
  学习率 <input type="number" id="lr" value="0.1" step="0.05">
  训练轮次 <input type="number" id="iters" value="500" step="100">
  <button id="trainBtn" onclick="train()">🚀 开始训练</button>
</div>

<div class="step hide" id="resultStep"><h2>训练结果</h2>
  <div class="cards" id="metricCards"></div>
  <div id="notes" style="font-size:13px;color:#718093"></div>
  <div class="imgs" id="gallery"></div>
</div>

<div class="step hide" id="predStep"><h2>第 4 步：测试模型（填一组特征值试试）</h2>
  <div class="pred" id="predInputs"></div>
  <button onclick="doPredict()">🔮 预测</button>
  <div id="result"></div>
</div>
</div>

<script>
let CUR=null;
const $=id=>document.getElementById(id);
function msg(t,ok){ $("msg").innerHTML=t?('<span class="'+(ok?'ok':'err')+'">'+t+'</span>'):''; }
window.onload=async function(){
  const r=await fetch('/datasets'); const list=await r.json();
  $('dsSel').innerHTML='<option value="">— 选择目录里的 CSV —</option>'+
    list.map(n=>'<option>'+n+'</option>').join('');
};
async function loadSelected(){ const n=$('dsSel').value; if(!n){msg('请先选择一个 CSV');return;} await load({name:n}); }
async function uploadFile(){ const f=$('dsFile').files[0]; if(!f){msg('请先选择要上传的文件');return;}
  const fd=new FormData(); fd.append('file',f); await load(null,fd); }
async function load(body,fd){
  msg('载入中...');
  const opt=fd?{method:'POST',body:fd}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
  const r=await fetch('/load',opt); const d=await r.json();
  if(d.error){msg('❌ '+d.error);return;}
  CUR=d; msg('✅ 已载入 '+d.name+'（'+d.rows+' 行）',true);
  let html='<table><tr>'+d.columns.map(c=>'<th>'+c.name+'</th>').join('')+'</tr>';
  d.preview.forEach(function(row){html+='<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>';});
  $('preview').innerHTML=html+'</table>';
  renderCols();
}
function model(){ return document.querySelector('input[name=model]:checked').value; }
function renderCols(){
  if(!CUR) return;
  const m=model();
  $('lr').value = (m=='linear') ? '0.1' : '1';
  const ok=CUR.columns.filter(function(c){ return m=='logistic'? c.is01 : c.numeric; });
  const ls=$('labelSel'); const old=ls.value;
  ls.innerHTML=ok.map(function(c){return '<option>'+c.name+'</option>';}).join('');
  for(const o of ls.options){ if(o.value==old){ls.value=old;break;} }
  $('featBox').innerHTML=CUR.columns.filter(function(c){return c.numeric&&c.name!==ls.value;})
    .map(function(c){return '<label><input type="checkbox" value="'+c.name+'" checked> '+c.name+'</label>';}).join('');
}
function toggleAll(v){ document.querySelectorAll('#featBox input').forEach(function(i){i.checked=v;}); }
function picked(){ return [...document.querySelectorAll('#featBox input:checked')].map(function(i){return i.value;}); }
async function train(){
  if(!CUR){msg('请先在第 1 步载入数据');return;}
  const label=$('labelSel').value; const features=picked();
  if(!label){msg('没有符合要求的标签列');return;}
  if(!features.length){msg('请至少勾选一个特征列');return;}
  const body={id:CUR.id,model:model(),label,label_picked:true,features,
    test_size:$('testSize').value,lr:$('lr').value,iters:$('iters').value};
  $('trainBtn').disabled=true; msg('⏳ 训练中，请稍候...');
  const r=await fetch('/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json(); $('trainBtn').disabled=false;
  if(d.error){msg('❌ '+d.error);return;}
  msg('✅ 训练完成',true);
  $('resultStep').classList.remove('hide');
  $('metricCards').innerHTML=d.metrics.map(function(x){return '<div class="card">'+x.name+'<b>'+x.value+'</b></div>';}).join('');
  $('notes').textContent=d.notes||'';
  $('gallery').innerHTML=d.images.map(function(im){
    return '<figure><img src="data:image/png;base64,'+im.b64+'"><figcaption>'+im.name+'</figcaption></figure>';}).join('');
  $('predStep').classList.remove('hide');
  $('predInputs').innerHTML=d.features.map(function(f){
    return f+' <input type="text" id="p_'+f+'" placeholder="数值">';}).join(' ');
  $('result').textContent='';
  $('resultStep').scrollIntoView({behavior:'smooth'});
}
async function doPredict(){
  const inputs=[...document.querySelectorAll('#predInputs input')];
  const values=inputs.map(function(i){return parseFloat(i.value);});
  if(values.some(function(v){return isNaN(v);})){ $('result').innerHTML='<span class="err">请把每个特征都填成数字</span>'; return; }
  const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values:values})});
  const d=await r.json();
  if(d.error){ $('result').innerHTML='<span class="err">'+d.error+'</span>'; return; }
  if(d.model=='logistic'){
    $('result').innerHTML='预测标签：<b style="color:'+(d.label==1?'#c23616':'#218c74')+'">'+d.label+
      '</b>（为 1 的概率 '+d.prob.toFixed(2)+'%）';
  }else{
    $('result').innerHTML='预测结果：<b>'+d.value.toFixed(4)+'</b>';
  }
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    return PAGE

@app.route("/datasets")
def datasets():
    files=set()
    for d0 in (BASE_DIR,os.path.join(BASE_DIR,"data")):
        if os.path.isdir(d0):
            files.update(f for f in os.listdir(d0) if f.lower().endswith(".csv"))
    return jsonify(sorted(files))

@app.route("/load",methods=["POST"])
def load():
    try:
        if "file" in request.files and request.files["file"].filename:
            f=request.files["file"]
            name=f.filename
            df=pd.read_csv(f)
        else:
            name=os.path.basename(request.json.get("name","")) #防止路径穿越
            path=os.path.join(BASE_DIR,name)
            if not os.path.isfile(path):
                path=os.path.join(BASE_DIR,"data",name)
            if not name.lower().endswith(".csv") or not os.path.isfile(path):
                return jsonify({"error":"文件不存在（只支持目录或 data 目录里的 .csv）"})
            df=pd.read_csv(path)
    except Exception as e:
        return jsonify({"error":f"读取 CSV 失败：{e}"})
    did=datetime.now().strftime("%H%M%S%f")
    DATASETS.clear()
    DATASETS[did]={"name":name,"df":df}
    columns=[{"name":c,
              "numeric":bool(pd.api.types.is_numeric_dtype(df[c])),
              "is01":bool(pd.api.types.is_numeric_dtype(df[c]) and df[c].isin([0,1]).all())}
             for c in df.columns]
    preview=df.head(5).fillna("").astype(str).values.tolist()
    return jsonify({"id":did,"name":name,"rows":len(df),"columns":columns,"preview":preview})

@app.route("/train",methods=["POST"])
def train():
    if not DATASETS:
        return jsonify({"error":"请先载入数据"})
    d=request.json
    df=DATASETS.get(d.get("id"),{}).get("df")
    if df is None:
        return jsonify({"error":"数据已过期，请重新载入"})
    label=d.get("label",""); features=d.get("features",[])
    model=d.get("model","linear")
    if label not in df.columns:
        return jsonify({"error":f"标签列 {label} 不在表头中"})
    if not features or any(c not in df.columns for c in features):
        return jsonify({"error":"特征列不存在或为空"})
    if label in features:
        return jsonify({"error":"特征列不能包含标签列"})
    bad=[c for c in features+[label] if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        return jsonify({"error":f"以下列不是数值列：{bad}"})
    if model=="logistic" and not df[label].isin([0,1]).all():
        return jsonify({"error":f"逻辑回归的标签列取值必须只有 0/1（{label} 不满足）"})
    try:
        test_size=float(d.get("test_size") or 0.2)
        default_lr=1 if model=="logistic" else 0.1
        lr=float(d.get("lr") or default_lr)
        iters=int(float(d.get("iters") or 500))
    except ValueError:
        return jsonify({"error":"参数必须是数字"})
    if not (0<test_size<1):
        return jsonify({"error":"测试集比例须在 0~1 之间"})
    if lr<=0 or iters<=0:
        return jsonify({"error":"学习率和轮次必须为正数"})
    IMAGES.clear()
    try:
        if model=="logistic":
            metrics,notes=train_logistic(df,label,features,test_size,lr,iters)
        else:
            metrics,notes=train_linear(df,label,features,test_size,lr,iters)
    except Exception as e:
        plt.close("all")
        return jsonify({"error":f"训练失败：{e}"})
    return jsonify({"metrics":metrics,"notes":notes,"images":IMAGES,"features":features})

@app.route("/predict",methods=["POST"])
def predict_route():
    if not STATE:
        return jsonify({"error":"请先完成一次训练"})
    try:
        values=[float(v) for v in request.json.get("values",[])]
    except (TypeError,ValueError):
        return jsonify({"error":"特征值必须是数字"})
    if len(values)!=len(STATE["features"]):
        return jsonify({"error":f"需要 {len(STATE['features'])} 个特征值"})
    if STATE["model"]=="logistic":
        x=pd.DataFrame(np.array(values).reshape(1,-1),columns=STATE["columns"])
        x=STATE["scaler"].transform(x) #与训练时相同的归一化
        prob=sigmoid(np.dot(x,STATE["w"])+STATE["b"])[0,0]
        result=predict(x,STATE["w"],STATE["b"])[0,0]
        return jsonify({"model":"logistic","label":int(result),"prob":float(prob)*100})
    x=np.array(values).reshape(1,-1)
    x_norm=(x-STATE["x_min"])/(STATE["x_max"]-STATE["x_min"]) #与训练时相同的归一化
    y_norm=np.dot(x_norm,STATE["w"])+STATE["b"]
    y= y_norm*(STATE["y_max"]-STATE["y_min"])+STATE["y_min"] #反归一化回原尺度
    return jsonify({"model":"linear","value":float(y[0,0])})

if __name__=="__main__":
    print("傻瓜式通用模型训练器 2.1 已启动：请在浏览器打开 http://127.0.0.1:5001")
    app.run(host="127.0.0.1",port=5001,debug=False)
