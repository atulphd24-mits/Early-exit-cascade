"""One-thread CPU cost, same run and same per-packet code: cascade replay (alpha 0.1%) vs full-flow LightGBM and fixed-k LightGBM (k=3).
Full-flow: every packet of the flow updates the same running features (timed for packets 1..20 of every flow, mean cost of packets 11..20 used beyond 20),
then one feature read-out and one Stage 2 model call at flow end. Packet capture is excluded for all methods. Run on an idle
machine, pinned to one core:

  OMP_NUM_THREADS=1 taskset -c 4 python scripts/cpu_vs_full_flow.py   -> results/fixed_k_lgbm/cpu.csv
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.fixed_k_lgbm_common import *  # noqa: E402,F401,F403
from src.config import load_config
import src.cascade.replay as rp
from src.cascade.incremental import FlowFeatures
from src.eval.stage2_eval import load_all
from src.models.stage1_lgbm import PrefixData,Stage1
from src.models.stage2_hybrid import Stage2,stage2_features
EXP='cic2017_dedup_notiming_k2'; rows=[]; pc=time.perf_counter_ns
for s in SEEDS:
    cfg=load_config(f'configs/{EXP}.yaml'); cfg['seed'],cfg['name']=s,f'{EXP}/seed{s}'
    r=rp.run_replay(cfg,alpha=0.001,log=lambda *_:None,write=False)
    df=load_all(cfg)['test']; f=cfg['features']; res=f'results/{EXP}/seed{s}'
    s1=Stage1.load(res+'/stage1/models/per_k'); s2=Stage2.load(res+'/stage2/model',score='lgbm')
    arr=PrefixData(df,20,f['use_dst_port'],f.get('drop',[]),f['set']).arrays; cols={k:s1.booster(k).feature_name() for k in range(1,21)}
    proto=df.proto.to_numpy(); npk=df.n_pkts.to_numpy(); X2=stage2_features(df,f['set']).to_numpy(np.float32); n=len(df)
    F=[arr[q] for q in ('t','size','pay','dir','flags','hdr','win')]
    add=np.zeros(n); late=[]; vec=np.zeros(n); mod=np.zeros(n); k3=np.zeros(n)
    for i in range(n):
        m=min(npk[i],20); t0=pc(); st=FlowFeatures(cols,proto[i],20)
        for k in range(min(m,3)): st.add(*(a[i,k] for a in F))
        t1=pc()
        x=st.vector()[None,:]; s1.predict(min(m,3),x,num_threads=1); t2=pc(); k3[i]=t2-t0
        for k in range(3,min(m,10)): st.add(*(a[i,k] for a in F))
        t3=pc()
        for k in range(10,m): st.add(*(a[i,k] for a in F))
        t4=pc(); 
        if m==20: late.append((t4-t3)/10)
        add[i]=(t1-t0)+(t4-t2); t5=pc(); st.vector(); t6=pc(); s2.score(X2[i:i+1],num_threads=1); t7=pc(); vec[i]=t6-t5; mod[i]=t7-t6
    L=float(np.mean(late)); beyond=np.maximum(npk-20,0)*L
    rows.append(dict(seed=s,cascade_us=r['cpu_seconds']/n*1e6,casc_events=r['stage1_events']/n,casc_s2=r['stage2_events']/n,agree=r['agreement_with_vectorised'],det=r['detection'],stage1_event_us=r['stage1_event_mean_us'],
        ff_update_us=(add+beyond).mean()/1e3,ff_beyond20_us=beyond.mean()/1e3,ff_readout_us=vec.mean()/1e3,ff_model_us=mod.mean()/1e3,ff_total_us=(add+beyond+vec+mod).mean()/1e3,late_pkt_us=L/1e3,fixed3_us=k3.mean()/1e3,npk_mean=npk.mean(),npk_median=np.median(npk),load=os.getloadavg()[0]))
    print(rows[-1],flush=True); pd.DataFrame(rows).to_csv('results/fixed_k_lgbm/cpu.csv',index=False)
print('CPU DONE')
