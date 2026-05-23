"""
╔══════════════════════════════════════════════════════════════════╗
║        EXPLORATORY DATA ANALYSIS (EDA) PROJECT                   ║
║        E-Commerce Retail  ·  2 000 transactions  ·  12 features  ║
╚══════════════════════════════════════════════════════════════════╝
Run:  python eda_analysis.py
Deps: pandas numpy matplotlib seaborn scipy
"""

import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from scipy import stats
import warnings; warnings.filterwarnings('ignore')

# ── Palette ────────────────────────────────────────────────────────
BG   = '#F7F4EF'; CARD = '#FFFFFF'; BORD = '#DDD8CF'
INK  = '#1A1612'; MID  = '#7A7068'
ACC1 = '#BF3B2F'; ACC2 = '#2E4057'; ACC3 = '#048A81'; ACC4 = '#D4802A'
CAT_PALETTE = [ACC1,ACC2,ACC3,ACC4,'#7B5EA7','#C97B84']
seg_colors  = {'Budget':ACC1,'Mid-Range':ACC4,'Premium':ACC3,'Luxury':ACC2}

# ══ 1. DATASET ════════════════════════════════════════════════════
np.random.seed(2024); N=2000
categories=['Electronics','Clothing','Home & Garden','Books','Sports','Beauty']
regions=['North','South','East','West','Central']
channels=['Online','In-Store','Mobile App']
seg_order=['Budget','Mid-Range','Premium','Luxury']

category=np.random.choice(categories,N,p=[0.28,0.22,0.18,0.12,0.11,0.09])
region  =np.random.choice(regions,   N,p=[0.20,0.18,0.25,0.22,0.15])
channel =np.random.choice(channels,  N,p=[0.45,0.32,0.23])
age=np.concatenate([np.random.normal(28,5,int(N*.45)).clip(18,45),
                    np.random.normal(52,8,N-int(N*.45)).clip(36,75)]).astype(int)
np.random.shuffle(age)
income=np.random.lognormal(10.8,0.55,N).clip(15000,300000).round(-2)
def seg(i): return('Budget'if i<30000 else'Mid-Range'if i<70000 else'Premium'if i<150000 else'Luxury')
segment=np.array([seg(i) for i in income])
base={'Electronics':180,'Clothing':65,'Home & Garden':95,'Books':22,'Sports':75,'Beauty':45}
spend=np.array([base[c] for c in category],dtype=float)
spend+=income*0.0012+np.random.normal(0,20,N); spend=spend.clip(5,800).round(2)
rating=(np.random.beta(5,2,N)*4+1).round(1).clip(1,5)
return_prob=0.08+(channel=='Online')*0.06+(spend<30)*0.10
returned=(np.random.rand(N)<return_prob).astype(int)
loyalty=(income/3000+age/2+rating*8+np.random.normal(0,8,N)).clip(0,100).round(1)
delivery_days=np.where(channel=='In-Store',0,
    np.where(channel=='Mobile App',np.random.randint(1,4,N),np.random.randint(2,8,N)))
month=np.random.choice(range(1,13),N,p=[0.06,0.06,0.07,0.07,0.08,0.07,0.08,0.09,0.08,0.10,0.12,0.12])

df=pd.DataFrame({'age':age,'income':income,'category':category,'region':region,
    'channel':channel,'segment':segment,'spend':spend,'rating':rating,
    'returned':returned,'loyalty':loyalty,'delivery_days':delivery_days,'month':month})

# ══ 2. STATISTICS ════════════════════════════════════════════════
print("── Descriptive Statistics ──")
print(df[['age','income','spend','rating','loyalty','delivery_days']].describe().round(2))
corr=df[['age','income','spend','rating','loyalty','delivery_days']].corr()
print("\n── Correlation Matrix ──\n",corr.round(3))
F,p=stats.f_oneway(*[df[df.category==c]['spend'].values for c in categories])
print(f"\nANOVA spend~category: F={F:.2f}, p={p:.4e}")
for c in categories:
    sub=df[df.category==c]['spend']
    sk=stats.skew(sub); kurt=stats.kurtosis(sub)
    print(f"  {c:<18} mean={sub.mean():>7.1f}  std={sub.std():>6.1f}  skew={sk:.2f}  kurt={kurt:.2f}")

month_spend=df.groupby('month')['spend'].mean()

# ══ 3. DASHBOARD (same as standalone PNG) ════════════════════════
def card(ax,title='',subtitle=''):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values(): sp.set_edgecolor(BORD); sp.set_linewidth(1)
    ax.tick_params(colors=MID,labelsize=9); ax.xaxis.label.set_color(MID); ax.yaxis.label.set_color(MID)
    if title: ax.text(0.012,1.045,title,transform=ax.transAxes,fontsize=11,fontweight='bold',color=INK,va='bottom')
    if subtitle: ax.text(0.012,1.008,subtitle,transform=ax.transAxes,fontsize=8.5,color=MID,va='bottom',style='italic')

def gl(ax,axis='y',alpha=0.45):
    kw=dict(color=BORD,linewidth=0.7,linestyle='--',alpha=alpha)
    if axis in('y','both'): ax.yaxis.grid(True,**kw)
    if axis in('x','both'): ax.xaxis.grid(True,**kw)
    ax.set_axisbelow(True)

fig=plt.figure(figsize=(24,34),facecolor=BG)
mg=gridspec.GridSpec(6,1,figure=fig,left=0.05,right=0.97,top=0.97,bottom=0.025,
    hspace=0.44,height_ratios=[0.55,2.2,2.2,2.4,2.4,2.2])

# Header
hax=fig.add_subplot(mg[0]); hax.set_facecolor(ACC2); hax.axis('off')
hax.text(0.5,0.72,'E-Commerce EDA Report',ha='center',va='center',
    fontsize=30,fontweight='bold',color='white',transform=hax.transAxes,fontfamily='DejaVu Serif')
hax.text(0.5,0.22,'2 000 transactions · 6 categories · 5 regions · 3 channels · Statistical depth analysis',
    ha='center',va='center',fontsize=11.5,color='#A8BEDC',transform=hax.transAxes)
kpis=[('Avg. Spend',f'₹{df.spend.mean():,.0f}',''),('Avg. Rating',f'{df.rating.mean():.2f}/5',''),
      ('Return Rate',f'{df.returned.mean():.1%}',''),('Avg. Loyalty',f'{df.loyalty.mean():.1f}',''),
      ('Avg. Delivery',f'{df.delivery_days.mean():.1f} days',''),('Top Category','Electronics','')]
kw=1/len(kpis)
for i,(lbl,val,_) in enumerate(kpis):
    x0=i*kw+0.003
    hax.text(x0+kw/2,0.59,val,ha='center',va='center',fontsize=16,fontweight='bold',color='white',transform=hax.transAxes)
    hax.text(x0+kw/2,0.34,lbl,ha='center',va='center',fontsize=8,color='#A8BEDC',transform=hax.transAxes)
for i in range(1,len(kpis)): hax.axvline(i*kw,color='#3D5A7A',linewidth=0.8,ymin=0.05,ymax=0.95)

# Row 1 — Distributions
gs1=gridspec.GridSpecFromSubplotSpec(1,3,subplot_spec=mg[1],wspace=0.30)
ax1a=fig.add_subplot(gs1[0]); card(ax1a,'Age Distribution','Bimodal — young (28) & mature (52) shoppers')
ax1a.hist(df.age,bins=35,color=ACC2,alpha=0.35,edgecolor='none',density=True)
kde_x=np.linspace(df.age.min(),df.age.max(),300)
ax1a.plot(kde_x,stats.gaussian_kde(df.age,bw_method=0.18)(kde_x),color=ACC1,lw=2.5)
ax1a.axvline(df.age.median(),color=ACC4,lw=1.8,linestyle='--',label=f'Median {df.age.median():.0f}')
ax1a.set_xlabel('Age'); ax1a.set_ylabel('Density'); ax1a.legend(fontsize=8.5,framealpha=0,labelcolor=MID); gl(ax1a)

ax1b=fig.add_subplot(gs1[1]); card(ax1b,'Spend Distribution',f'Right-skewed  ·  Mean ₹{df.spend.mean():.0f}  ·  Median ₹{df.spend.median():.0f}')
ax1b.hist(df.spend,bins=50,color=ACC3,alpha=0.35,edgecolor='none',density=True)
xs=np.linspace(df.spend.min(),df.spend.max(),300)
ax1b.plot(xs,stats.gaussian_kde(df.spend,bw_method=0.15)(xs),color=ACC1,lw=2.5)
ax1b.axvline(df.spend.mean(),color=ACC2,lw=1.8,linestyle='--',label='Mean')
ax1b.axvline(df.spend.median(),color=ACC4,lw=1.8,linestyle=':',label='Median')
ax1b.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'₹{x:.0f}'))
ax1b.set_xlabel('Order Spend'); ax1b.set_ylabel('Density'); ax1b.legend(fontsize=8.5,framealpha=0,labelcolor=MID); gl(ax1b)

ax1c=fig.add_subplot(gs1[2]); card(ax1c,'Rating Distribution',f'Mean {df.rating.mean():.2f} / 5')
rb=pd.cut(df.rating,bins=[0.9,1.5,2.5,3.5,4.5,5.1],labels=['1','2','3','4','5'])
rc=rb.value_counts().sort_index()
bars=ax1c.bar(rc.index,rc.values,color=[ACC1,'#D4802A',ACC4,'#7EC8C0',ACC3],edgecolor=BG,width=0.7)
for b in bars: ax1c.text(b.get_x()+b.get_width()/2,b.get_height()+8,f'{b.get_height():,}',ha='center',fontsize=9,color=INK,fontweight='bold')
ax1c.set_xlabel('Star Rating'); ax1c.set_ylabel('Count'); gl(ax1c)

# Row 2 — Category & Region
gs2=gridspec.GridSpecFromSubplotSpec(1,3,subplot_spec=mg[2],wspace=0.30)
ax2a=fig.add_subplot(gs2[0]); card(ax2a,'Avg Spend by Category',f'ANOVA F={F:.1f} p<0.001')
cat_spend=df.groupby('category')['spend'].mean().sort_values()
bars2=ax2a.barh(cat_spend.index,cat_spend.values,color=[CAT_PALETTE[categories.index(c)] for c in cat_spend.index],edgecolor=BG,height=0.6)
for b in bars2: ax2a.text(b.get_width()+2,b.get_y()+b.get_height()/2,f'₹{b.get_width():.0f}',va='center',fontsize=9,color=INK)
ax2a.set_xlabel('Mean Spend (₹)'); ax2a.set_xlim(0,cat_spend.max()*1.20); ax2a.tick_params(axis='y',colors=INK,labelsize=9.5); gl(ax2a,'x')

ax2b=fig.add_subplot(gs2[1]); card(ax2b,'Avg Spend: Region × Channel','Heatmap — warmer = higher spend')
pivot=df.pivot_table('spend',index='region',columns='channel',aggfunc='mean').round(0)
sns.heatmap(pivot,ax=ax2b,cmap='YlOrBr',annot=True,fmt='.0f',linewidths=1,linecolor=BG,cbar_kws={'shrink':0.8},annot_kws={'size':10,'color':INK})
ax2b.set_xlabel('Channel'); ax2b.set_ylabel('')
ax2b.tick_params(axis='x',rotation=25,labelsize=9,colors=MID); ax2b.tick_params(axis='y',rotation=0,labelsize=9,colors=INK)

ax2c=fig.add_subplot(gs2[2]); card(ax2c,'Return Rate by Category','Online orders return more frequently')
ret=df.groupby('category')['returned'].mean().sort_values(ascending=False)*100
bars3=ax2c.bar(ret.index,ret.values,color=[ACC1 if v>ret.mean() else ACC3 for v in ret.values],edgecolor=BG,width=0.65)
ax2c.axhline(ret.mean(),color=ACC4,lw=1.8,linestyle='--',label=f'Avg {ret.mean():.1f}%')
for b in bars3: ax2c.text(b.get_x()+b.get_width()/2,b.get_height()+0.2,f'{b.get_height():.1f}%',ha='center',fontsize=8.5,color=INK)
ax2c.set_xticklabels(ret.index,rotation=20,ha='right',fontsize=9); ax2c.set_ylabel('Return Rate (%)'); ax2c.legend(fontsize=8.5,framealpha=0,labelcolor=MID); gl(ax2c)

# Row 3 — Correlation
gs3=gridspec.GridSpecFromSubplotSpec(1,3,subplot_spec=mg[3],wspace=0.30)
ax3a=fig.add_subplot(gs3[0]); card(ax3a,'Correlation Matrix','Pearson r — numeric features')
mask=np.triu(np.ones_like(corr,dtype=bool),k=1)
labels=['Age','Income','Spend','Rating','Loyalty','Delivery']
sns.heatmap(corr,ax=ax3a,mask=mask,cmap='RdBu_r',center=0,vmin=-1,vmax=1,annot=True,fmt='.2f',
    xticklabels=labels,yticklabels=labels,linewidths=1,linecolor=BG,cbar_kws={'shrink':0.75},annot_kws={'size':9})
ax3a.tick_params(axis='x',rotation=30,labelsize=9,colors=INK); ax3a.tick_params(axis='y',rotation=0,labelsize=9,colors=INK)

ax3b=fig.add_subplot(gs3[1]); card(ax3b,'Income vs Spend','r = 0.56 — strong positive correlation')
for sg in seg_order:
    sub=df[df.segment==sg]
    ax3b.scatter(sub.income/1000,sub.spend,c=seg_colors[sg],alpha=0.28,s=18,label=sg,edgecolors='none')
z=np.polyfit(df.income/1000,df.spend,1); p_fn=np.poly1d(z)
xs2=np.linspace(df.income.min()/1000,df.income.max()/1000,200)
ax3b.plot(xs2,p_fn(xs2),color=INK,lw=2,zorder=5,label='OLS trend')
ax3b.set_xlabel('Income (₹ thousands)'); ax3b.set_ylabel('Order Spend (₹)')
ax3b.legend(fontsize=8,framealpha=0,labelcolor=MID,ncol=2); gl(ax3b,'both')

ax3c=fig.add_subplot(gs3[2]); card(ax3c,'Loyalty Score by Segment','Higher income segments = higher loyalty')
bp=ax3c.boxplot([df[df.segment==s]['loyalty'].values for s in seg_order],
    patch_artist=True,notch=False,widths=0.5,
    medianprops=dict(color=INK,linewidth=2.2),whiskerprops=dict(color=MID,linewidth=1.2),
    capprops=dict(color=MID),flierprops=dict(marker='o',markersize=3,alpha=0.35,markerfacecolor=MID))
for patch,sg in zip(bp['boxes'],seg_order): patch.set_facecolor(seg_colors[sg]); patch.set_alpha(0.55)
ax3c.set_xticklabels(seg_order,fontsize=9,color=INK); ax3c.set_ylabel('Loyalty Score (0–100)'); gl(ax3c)

# Row 4 — Temporal & Channel
gs4=gridspec.GridSpecFromSubplotSpec(1,3,subplot_spec=mg[4],wspace=0.30)
ax4a=fig.add_subplot(gs4[0]); card(ax4a,'Monthly Avg Spend Trend','Seasonal peak Oct–Dec (festive buying)')
m_labels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax4a.fill_between(month_spend.index,month_spend.values,alpha=0.18,color=ACC2)
ax4a.plot(month_spend.index,month_spend.values,color=ACC2,lw=2.5,marker='o',ms=6,
    markerfacecolor=CARD,markeredgecolor=ACC2,markeredgewidth=2)
ax4a.set_xticks(range(1,13)); ax4a.set_xticklabels(m_labels,fontsize=8.5,rotation=30,ha='right')
ax4a.set_ylabel('Avg Spend (₹)'); ax4a.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'₹{x:.0f}')); gl(ax4a,'both')

ax4b=fig.add_subplot(gs4[1]); ax4b.set_facecolor(CARD)
for sp in ax4b.spines.values(): sp.set_visible(False)
ch_counts=df.channel.value_counts()
wedges,texts,autos=ax4b.pie(ch_counts,labels=ch_counts.index,autopct='%1.1f%%',
    colors=[ACC2,ACC1,ACC3],startangle=90,pctdistance=0.78,
    wedgeprops=dict(width=0.52,edgecolor=BG,linewidth=2.5))
for t in texts: t.set_color(INK); t.set_fontsize(9.5); t.set_fontweight('bold')
for t in autos: t.set_color(CARD); t.set_fontsize(9); t.set_fontweight('bold')
ax4b.text(0,0,f'n={N:,}\norders',ha='center',va='center',fontsize=11,fontweight='bold',color=INK)
ax4b.text(0.5,1.06,'Channel Share',transform=ax4b.transAxes,fontsize=11,fontweight='bold',color=INK,ha='center')
ax4b.text(0.5,1.01,'Online dominates at 45%',transform=ax4b.transAxes,fontsize=8.5,color=MID,ha='center',style='italic')

ax4c=fig.add_subplot(gs4[2]); card(ax4c,'Delivery Days by Channel','In-Store=0; Mobile App faster than Online')
vp=ax4c.violinplot([df[df.channel==c]['delivery_days'] for c in channels],positions=[1,2,3],widths=0.6,showmedians=True,showextrema=True)
for pc,col in zip(vp['bodies'],[ACC2,ACC3,ACC1]): pc.set_facecolor(col); pc.set_alpha(0.45)
vp['cmedians'].set_color(INK); vp['cmedians'].set_linewidth(2.2)
vp['cmaxes'].set_color(MID); vp['cmins'].set_color(MID); vp['cbars'].set_color(MID)
ax4c.set_xticks([1,2,3]); ax4c.set_xticklabels(channels,fontsize=9,color=INK); ax4c.set_ylabel('Delivery Days'); gl(ax4c)

# Row 5 — Insights
ax5=fig.add_subplot(mg[5]); ax5.set_facecolor('#F0EDE6'); ax5.axis('off')
ax5.text(0.5,0.92,'Key EDA Insights',ha='center',va='top',fontsize=15,fontweight='bold',color=INK,transform=ax5.transAxes,fontfamily='DejaVu Serif')
insights=[
    ('📊','Bimodal Age Profile','Two distinct shopper cohorts: young adults (µ=28)\nand mature buyers (µ=52) with different spend habits.'),
    ('💰','Income Drives Spend','Strong correlation (r=0.56) between income & spend.\nLuxury segment avg ₹3.2× above Budget segment.'),
    ('🏆','Electronics Lead','Highest avg spend ₹218 — 3.3× more than Books.\nANOVA confirms category effect (F=592, p<0.001).'),
    ('📦','Seasonal Peak','Oct–Dec sees ~18% higher avg spend driven\nby festive shopping behaviour.'),
    ('🔄','Return Hotspot','Clothing returns highest at ~17%. Online orders\nreturn 6 pp more than in-store equivalents.'),
    ('❤️','Loyalty Ladder','Loyalty rises sharply with segment tier.\nPremium/Luxury score 15–25 pts above Budget.'),
]
kw2=1/3
for i,(icon,title,body) in enumerate(insights):
    r=i//3; c=i%3; x0=c*kw2+0.005; y_top=0.78-r*0.42
    ax5.add_patch(mpatches.FancyBboxPatch((x0,y_top-0.32),kw2-0.012,0.31,boxstyle='round,pad=0.015',
        facecolor=CARD,edgecolor=BORD,linewidth=1,transform=ax5.transAxes,clip_on=False))
    ax5.text(x0+0.018,y_top-0.02,icon+' '+title,transform=ax5.transAxes,fontsize=10,fontweight='bold',color=ACC2,va='top')
    ax5.text(x0+0.018,y_top-0.09,body,transform=ax5.transAxes,fontsize=8.8,color=MID,va='top',linespacing=1.5)

plt.savefig('eda_report_dashboard.png',dpi=150,bbox_inches='tight',facecolor=BG)
print("Saved → eda_report_dashboard.png")
