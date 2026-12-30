"""
Fixed-k LightGBM vs the cascade and the fixed-k random forest on CIC-IoT-2023: bootstrap within captures (scripts/ciciot_report.py units and draws). Peak memory about 15 GB.
Method: scripts/fixed_k_lgbm_common.py.

  python scripts/fixed_k_lgbm_ciciot.py   -> results/fixed_k_lgbm/iot_{boot,by_k,curve}.csv
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.fixed_k_lgbm_common import *  # noqa: E402,F401,F403
import scripts.ciciot_report as R, pyarrow.parquet as pq, gc
from src.config import data_dir
from src.data.ambiguous import drop_ambiguous
from src.models.stage1_lgbm import PrefixData,Stage1
from src.eval.external_baselines import _decision_times
cfg=R.cfg_for(42); f=cfg['features']; path=os.path.join(data_dir(cfg),'flows_labelled.parquet'); names=pq.read_schema(path).names
pk=[f'{n}_{i}' for n in ('t','size','pay','dir','flags','hdr','win') for i in range(1,21)]
cols=['first_ts_us','last_ts_us','n_pkts','proto','src_ip','dst_ip','dst_port','y','family','split','end_reason']+pk+[c for c in ('ambiguous',) if c in names]
ms={s:Stage1.load(f'results/ciciot2023/seed{s}/stage1/models/per_k') for s in SEEDS}; D={}
for sp in ('val','calib','test'):
    df=pd.read_parquet(path,columns=cols,filters=[('split','==',sp)]); df=drop_ambiguous(df,cfg); df=df[df.split==sp].reset_index(drop=True); n=len(df)
    S={s:np.full((n,10),np.nan) for s in SEEDS}; t=np.empty((n,20))
    for a in range(0,n,200000):
        c=df.iloc[a:a+200000].reset_index(drop=True); p=PrefixData(c,20,f['use_dst_port'],f.get('drop',[]),f['set']); t[a:a+200000]=p.arrays['t']
        for k in KS:
            X,idx=p.at(k)
            if len(idx):
                for s in SEEDS: S[s][a+idx,k-1]=ms[s].predict(k,X,num_threads=10)
    D[sp]=dict(S=S,y=df.y.to_numpy(),n_pkts=df.n_pkts.to_numpy(),first=df.first_ts_us.to_numpy(np.int64),last=df.last_ts_us.to_numpy(np.int64),end=df.end_reason.to_numpy(),t=t); print(sp,n,flush=True); del df; gc.collect()
meta=R.test_meta(cfg); te,ca,va=D['test'],D['calib'],D['val']; y=te['y']; assert np.array_equal(meta.y.to_numpy(),y)
units=R.unit_table(meta); nu=len(units); dur=dict(dur_s=units.dur_s.to_numpy(),is_bf=(units.capture==R.BENIGN_FOLDER).to_numpy()); W=R.boot_weights(units,np.random.default_rng(20261128))
fc=cfg['flows']; kk=[];cur=[];st={}
for s in SEEDS:
    sel={}; z=np.load(f'results/ciciot2023/report/decisions/seed{s}.npz')
    for a in cfg['m7']['alphas']:
        al={k:conformal_alert(fk(ca['S'][s],ca['n_pkts'],k),ca['y'],fk(te['S'][s],te['n_pkts'],k),a,s*1000+710+k) for k in KS}
        V={k:conformal_alert(fk(ca['S'][s],ca['n_pkts'],k),ca['y'],fk(va['S'][s],va['n_pkts'],k),a,s*1000+710+k)[va['y']==1].mean() for k in KS}
        T={k:al[k][y==1].mean() for k in KS}; sel[a]=picks(V,T)
        for k in KS: kk.append(dict(seed=s,alpha=a,k=k,val=V[k],test=T[k],far=al[k][y==0].mean()))
        if a in A:
            for n,k in {**{f'LGBM k={q}':q for q in (1,2,3,5,10)},**sel[a]}.items():
                st.setdefault((n,a),[]).append(R.unit_stats(meta,al[k],np.minimum(k,te['n_pkts']),_decision_times(te,k,20,fc['post_close_grace_s'],fc['idle_timeout_s']),nu)); print(s,a,n,k,round(T[k],4),flush=True)
            for n in ('cascade, static pooled CRC','Guida k=3','Guida, k on validation (max detection)'): q=f'{n}|{a}|'; st.setdefault((n,a),[]).append(R.unit_stats(meta,z[q+'alert'],z[q+'pk'],z[q+'tdec'],nu))
    c=pd.read_csv(f'results/ciciot2023/report/decisions/seed{s}_curve.csv'); m7=np.array(cfg['m7']['alphas'],float)
    for _,r in c[c.cascade=='cascade, static pooled CRC'].iterrows():
        near=float(m7[np.argmin(np.abs(np.log(m7/r.alpha)))]); q=dict(seed=s,alpha=r.alpha,far=r.cascade_far,cascade=r.cascade_detection)
        for n,k in {**{f'LGBM k={j}':j for j in KS},'LGBM val max':sel[near]['LGBM val max'],'LGBM val smallest':sel[near]['LGBM val smallest']}.items(): q[n]=detection_at_far(fk(te['S'][s],te['n_pkts'],k),y,r.cascade_far)
        cur.append(q)
pd.DataFrame(kk).to_csv(OUT+'/iot_by_k.csv',index=False); C=pd.DataFrame(cur); C.to_csv(OUT+'/iot_curve_seeds.csv',index=False); M=C.groupby('alpha').mean().drop(columns='seed'); M.to_csv(OUT+'/iot_curve.csv')
print({n:[f'{x:.2e}' for x in cross(M.far.to_numpy(),M.cascade.to_numpy(),M[n].to_numpy())] for n in M if n.startswith('LGBM')}); print(M.iloc[[0,2,5,8,10,12,15,20,25,30]].round(4).T.to_string())
allm=np.ones(nu,bool); X={}; rows=[]
for (n,a),v in st.items():
    m=[R.metrics(W,q,allm,dur,a) for q in v]; X[(n,a)]={q:np.nanmean(np.vstack([r[q] for r in m]),0) for q in ('detection','far_over_alpha_benign_final','far_over_alpha_background','episode_detection','episode_ttd_median_s')}
def add(kind,a,ref,cmp,q,v): lo,hi=np.nanpercentile(v[1:],[2.5,97.5]); rows.append(dict(kind=kind,alpha=a,ref=ref,cmp=cmp,metric=q,value=v[0],lo=lo,hi=hi))
for (n,a),r in X.items():
    for q in r: add('value',a,n,'',q,r[q])
    if not n.startswith('cascade'): 
        for q in ('detection','episode_detection','episode_ttd_median_s'): add('diff',a,'cascade',n,q,X[('cascade, static pooled CRC',a)][q]-r[q])
B=pd.DataFrame(rows); B.to_csv(OUT+'/iot_boot.csv',index=False); print(B.round(4).to_string()); print('IOT DONE')
