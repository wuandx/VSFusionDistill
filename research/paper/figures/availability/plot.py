from pathlib import Path
import csv,numpy as np,matplotlib.pyplot as plt
p=Path(__file__).parent
data=list(csv.DictReader(open(p/'scores.csv')))
names=['B0','C1-orig','C1-zs']
def v(k,t='AP50_pct'):
 return np.array([[float(r[t]) for r in data if r['arm']==n and r['condition']==k] for n in names])
b=v('base'); a=b[:,:3]; f=v('d0'); g=f-a
assert len(data)==123 and np.allclose(v('dinf'),a)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#899aa5','axes.titleweight':'bold','svg.fonttype':'none','pdf.fonttype':42})
pal=['#175379','#c15824','#008477']
def panels():
 fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
 for u in ax:
  u.set_axisbelow(True);u.grid(axis='y',color='#e0e7eb')
 return fig,ax
def save(fig,name):
 for ext in ['png','svg','pdf']:fig.savefig(p/(name+'.'+ext),dpi=320)
fig,(u,w)=panels()
for t,arr,title in [(u,[b[1]-b[0],b[2]-b[0],b[2]-b[1]],'(a) Training contrast  /  8 seeds'),(w,g,'(b) Clear vs. sonar only  /  3 seeds')]:
 t.axhline(0,color='#748897',lw=1)
 for j,d in enumerate(arr):
  x=j+np.linspace(-.14,.14,len(d))
  t.scatter(x,d,color=pal[j],s=30,edgecolor='white',lw=.6,zorder=3)
  t.hlines(d.mean(),j-.26,j+.26,color='#172d40',lw=2)
  t.text(j,max(d)+1.8,'%+.2f'%d.mean(),ha='center',weight='bold')
 t.set_title(title,loc='left');t.set_ylabel('AP50 difference (pp)');t.set_xlim(-.5,2.5);t.set_ylim(min(-2,np.min(arr)-2),np.max(arr)+6)
u.set_xticks(range(3),['orig - B0','zs - B0','zs - orig']);w.set_xticks(range(3),names)
save(fig,'paired')
fig,(u,w)=panels()
ks=['d0','d1','d2','d3','d4','dinf']
for i,n in enumerate(names):
 for t,ys in [(u,[(v(k)-a)[i].mean() for k in ks]),(w,[v(k,'gate_mean')[i].mean() for k in ks])]:
  t.plot(ks,ys,['o-','s--','^-.'][i],color=pal[i],label=n,lw=2,ms=6,markerfacecolor='white')
u.set_title('(a) Gain over the matched baseline',loc='left');w.set_title('(b) Optical gate',loc='left')
u.set_ylabel('AP50 difference (pp)');w.set_ylabel('Mean weight')
for t in [u,w]:t.legend(frameon=False);t.set_xlabel('Optical condition')
save(fig,'conditions')
for k in dict.fromkeys(r['condition'] for r in data):print(k,*(np.round(v(k,t).mean(1),3) for t in ['AP50_pct','mAP_pct','AP75_pct']))
print('base3',*[v('base',t)[:,:3].mean(1) for t in ['mAP_pct','AP75_pct']])
print('interaction',g[2]-g[0],b[2]-b[1])
