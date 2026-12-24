"""Generate reproducible charts with real measured data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
def make_plots(d,x,y,report,curves,out):
    plt.rcParams.update({"figure.dpi":145,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18})
    out=Path(out)
    fig,ax=plt.subplots(figsize=(7,3.8))
    ax.bar(["Normal","Failure"],[int((y==0).sum()),int(y.sum())],color=["#296d69","#d87f47"])
    ax.set_ylabel("Records");ax.set_title("AI4I class imbalance")
    for i,v in enumerate([(y==0).sum(),y.sum()]):ax.text(i,v+100,f"{v:,}",ha="center",weight="bold")
    fig.tight_layout();fig.savefig(out/"class_balance.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for r in report["models"]:
        c=curves[r["name"]]["pr"]
        label=f'{r["name"]} (AP {r["test"]["average_precision"]:.3f})'
        if r["name"]=="Dummy baseline":
            ax.axhline(report["splits"]["test"]["prevalence"],linestyle="--",color="#777",label=label)
        else:
            ax.step(c["recall"],c["precision"],where="post",label=label)
    ax.set(xlabel="Recall",ylabel="Precision",title="Held-out precision–recall curves",xlim=(0,1),ylim=(0,1.02));ax.legend(loc="best",fontsize=8)
    fig.tight_layout();fig.savefig(out/"precision_recall.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for r in report["models"]:
        c=curves[r["name"]]["roc"]; ax.plot(c["fpr"],c["tpr"],label=f'{r["name"]} (AUC {r["test"]["roc_auc"]:.3f})')
    ax.plot([0,1],[0,1],"--",color="gray",lw=1);ax.set(xlabel="False-positive rate",ylabel="True-positive rate",title="Held-out ROC curves",xlim=(0,1),ylim=(0,1.02));ax.legend(loc="lower right",fontsize=8)
    fig.tight_layout();fig.savefig(out/"roc.png");plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,6)); axes=axes.ravel()
    for ax,col in zip(axes,x.columns[1:]):
        ax.hist(x.loc[y==0,col],bins=25,density=True,alpha=.5,label="Normal",color="#296d69")
        ax.hist(x.loc[y==1,col],bins=25,density=True,alpha=.5,label="Failure",color="#d87f47")
        ax.set_title(col.replace("_"," "),fontsize=10)
    axes[-1].axis("off");axes[0].legend(fontsize=8);fig.suptitle("Sensor distributions by measured label (descriptive, full dataset)")
    fig.tight_layout();fig.savefig(out/"sensor_distributions.png");plt.close(fig)
    ss=report["global_shap"][:10][::-1];fig,ax=plt.subplots(figsize=(8,4.1))
    ax.barh([r["feature"] for r in ss],[r["mean_abs_shap"] for r in ss],color="#296d69")
    ax.set(xlabel="Mean absolute SHAP value",title="Selected model: sampled holdout explanations")
    fig.tight_layout();fig.savefig(out/"shap_importance.png");plt.close(fig)
