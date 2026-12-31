from pathlib import Path
import json,numpy as np
from audit_data import arrays,doc,q
results={}
for part in ('train','val','test'):
    st=[];y=[]
    for i in doc[part]:
        a,s=arrays('test' if part=='test' else 'train',i)
        st.append(s[:,5:13])
        y.append(a[:,5:13])
    x=np.concatenate(st)
    a=np.concatenate(y)
    results[part]=dict(n=len(x),equal=int(np.all(a==x,axis=1).sum()),max_abs=float(abs(x-a).max()))
    if part=='test':np.savez(q/'state_pwm.npz',**{str(i):x for i,x in zip(doc[part],st)})
print(results)
(q/'timing_audit.json').write_text(json.dumps(results,indent=2))
