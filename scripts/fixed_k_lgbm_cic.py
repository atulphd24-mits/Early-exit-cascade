"""
Fixed-k LightGBM vs the cascade and the fixed-k random forest on CIC-IDS2017: paired block bootstrap (scripts/block_bootstrap.py units and draws).
Method: scripts/fixed_k_lgbm_common.py.

  python scripts/fixed_k_lgbm_cic.py   -> results/fixed_k_lgbm/cic_{boot,by_k,curve}.csv
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.fixed_k_lgbm_common import *  # noqa: E402,F401,F403
import scripts.block_bootstrap as bb
from src.eval.m5_eval import build_context,decide,lambdas
from src.eval.external_baselines import _decision_times,select_k
from src.models.stage1_lgbm import PrefixData
from src.eval.objectives import read_results
EXP='cic2017_dedup_notiming_k2'
per,cur,kk,cpu=[],[],[],[]
for s in SEEDS:
    cfg=bb._cfg(EXP,s); fc=cfg['flows']; g,i=fc['post_close_grace_s'],fc['idle_timeout_s']
    ctx=build_context(cfg,lambda *_:None); cal,test=ctx['cal'],ctx['test']; npk=ctx['split']['test']['n_pkts'].to_numpy()
    v=ctx['split']['val']; f=cfg['features']; pdv=PrefixData(v,20,f['use_dst_port'],f.get('drop',[]),f['set'])
    Sv=np.full((len(v),10),np.nan)
    for k in KS:
        X,idx=pdv.at(k); Sv[idx,k-1]=ctx['s1'].predict(k,X)
    nv=v['n_pkts'].to_numpy(); yv=v['y'].to_numpy(); y=test['y']; dec={}
    d={'n_pkts':npk,'first':test['first'],'last':test['last'],'end':test['end'],'t':test['t']}
    ext=read_results(f'results/{EXP}/seed{s}/external/external_baselines.csv'); ext=ext[ext.baseline=='guida_rf']; ch=select_k(ext[~ext.variant.astype(str).str.startswith(('k chosen','oracle'))])
    sel={}
    for a in cfg['m7']['alphas']:
        V={k:conformal_alert(fk(cal['S'],cal['n_reach'],k),cal['y'],fk(Sv,nv,k),a,s*1000+710+k)[yv==1].mean() for k in KS}
        al={k:conformal_alert(fk(cal['S'],cal['n_reach'],k),cal['y'],fk(test['S'],npk,k),a,s*1000+710+k) for k in KS}
        T={k:al[k][y==1].mean() for k in KS}; p=picks(V,T); sel[a]=p
        for k in KS: kk.append(dict(seed=s,alpha=a,k=k,val=V[k],test=T[k],far=al[k][y==0].mean()))
        if a in A:
            lam,_=lambdas(ctx,a); x,st,ek,t=decide(ctx,'crc',lam['crc']); dec[('cascade crc',a)]=(x,t,np.where(st==1,ek,npk))
            m=(st==2); cpu.append(dict(seed=s,alpha=a,exit_sum_mean=ek.mean(),stage2_share=m.mean(),pk_after20_escalated=(np.maximum(npk-20,0)*m).mean(),npk=npk.mean(),pk_all=np.where(st==1,ek,npk).mean(),pk_attack=np.where(st==1,ek,npk)[y==1].mean(),pk_alerted_attack=np.where(st==1,ek,npk)[(y==1)&x].mean(),**{f'ev{k}':((ek>=k)).mean() for k in range(1,21)}))
            for n,k in {**{f'LGBM k={q}':q for q in (2,3,5,10)},**p}.items():
                dec[(n,a)]=(al[k],_decision_times(d,k,20,g,i),np.minimum(k,npk)); print(s,a,n,k,round(T[k],4),flush=True)
            for n,k in {'RF k=3':3,'RF val max':int(ch[(ch.variant=='k chosen on validation: max detection')&np.isclose(ch.alpha,a)].chosen_k.iloc[0])}.items():
                z=np.load(f'results/{EXP}/seed{s}/external/guida_scores_k{k}.npz'); dec[(n,a)]=(conformal_alert(z['calib'],cal['y'],z['test'],a,s*1000+810+k),_decision_times(d,k,20,g,i),np.minimum(k,npk))
    per.append(dec)
    c=read_results(f'results/{EXP}/seed{s}/m5/far_curve.csv'); m7=np.array(cfg['m7']['alphas'],float)
    for _,r in c[c.method=='crc'].iterrows():
        near=float(m7[np.argmin(np.abs(np.log(m7/r.alpha)))]); q=dict(seed=s,alpha=r.alpha,far=r.far,cascade=r.detection)
        for n,k in {**{f'LGBM k={j}':j for j in KS},'LGBM val max':sel[near]['LGBM val max'],'LGBM val smallest':sel[near]['LGBM val smallest']}.items(): q[n]=detection_at_far(fk(test['S'],npk,k),y,r.far)
        cur.append(q)
pd.DataFrame(kk).to_csv(OUT+'/cic_by_k.csv',index=False); pd.DataFrame(cpu).to_csv(OUT+'/cic_counts.csv',index=False)
C=pd.DataFrame(cur); C.to_csv(OUT+'/cic_curve_seeds.csv',index=False); M=C.groupby('alpha').mean().drop(columns='seed'); M.to_csv(OUT+'/cic_curve.csv')
print({n:[f'{x:.2e}' for x in cross(M.far.to_numpy(),M.cascade.to_numpy(),M[n].to_numpy())] for n in M if n.startswith('LGBM')}); print(M.iloc[[0,2,5,8,10,12,15,20,30]].round(4).T.to_string())
stats=[bb.block_stats(test,x) for x in per]; att=stats[0][1]; ai,bi=np.flatnonzero(att),np.flatnonzero(~att); rng=np.random.default_rng(0)
W=np.zeros((2001,len(att))); W[0]=1
for b in range(1,2001):
    W[b,ai]=np.bincount(rng.integers(0,len(ai),len(ai)),minlength=len(ai)); W[b,bi]=np.bincount(rng.integers(0,len(bi),len(bi)),minlength=len(bi))
R={}
for key in per[0]:
    rr=[bb.metrics(x[0][key],W,key[1],att) for x in stats]; R[key]={k:np.nanmean(np.vstack([r[k] for r in rr]),0) for k in rr[0]}
rows=[]
def add(kind,a,ref,cmp,q,v): lo,hi=np.nanpercentile(v[1:],[2.5,97.5]); rows.append(dict(kind=kind,alpha=a,ref=ref,cmp=cmp,metric=q,value=v[0],lo=lo,hi=hi))
Q=['detection','far_over_alpha','precision','f1','mcc','false_alerts_per_day','episode_detection','episode_ttd_median_s','packets_mean']
for (n,a),r in R.items():
    for q in Q: add('value',a,n,'',q,r[q])
for a in A:
    for x,z in [('cascade crc',n) for n,b in R if b==a and n!='cascade crc']+[('LGBM k=3','RF k=3'),('LGBM val max','RF val max')]:
        for q in ('detection','episode_detection','episode_ttd_median_s'): add('diff',a,x,z,q,R[(x,a)][q]-R[(z,a)][q])
B=pd.DataFrame(rows); B.to_csv(OUT+'/cic_boot.csv',index=False); print(B[B.metric.isin(['detection','far_over_alpha','episode_detection','episode_ttd_median_s'])].round(4).to_string()); print('CIC DONE')
