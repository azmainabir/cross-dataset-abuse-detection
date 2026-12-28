"""Redraws Fig. 1 (BERTweet cross-dataset heatmap) and Fig. 2 (masking bar chart) of the ICEEICT paper
at IEEE column width (3.45 in, 600 dpi, 7.5-8.5 pt text). Values are typed from the paper's tables.
Run: python 04_make_conference_figures.py  (needs matplotlib, numpy). Recreated script."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.edgecolor':'#8a8a85','axes.linewidth':0.6})
M=np.array([[85.2,48.5,72.7,39.9],[35.8,80.3,56.4,70.3],[43.1,64.0,94.9,51.8],[31.5,55.5,63.1,53.4]])
ramp=['#cde2fb','#b7d3f6','#9ec5f4','#86b6ef','#6da7ec','#5598e7','#3987e5','#2a78d6','#256abf','#1c5cab','#184f95','#104281','#0d366b']
fig,ax=plt.subplots(figsize=(3.45,2.75)); im=ax.imshow(M,cmap=LinearSegmentedColormap.from_list('b',ramp),vmin=30,vmax=95)
for i in range(4):
    for j in range(4):
        v=M[i,j]; ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=8.5,fontweight='bold' if i==j else 'normal',color='white' if v>62 else '#1f1f1e')
ax.set_xticks(range(4)); ax.set_xticklabels(['D1','D2','D3','D4']); ax.set_yticks(range(4)); ax.set_yticklabels(['D1 Cyberbullying','D2 HateXplain','D3 Davidson','D4 HatEval'])
ax.set_xlabel('Tested on'); ax.set_ylabel('Trained on'); ax.set_xticks(np.arange(-.5,4),minor=True); ax.set_yticks(np.arange(-.5,4),minor=True)
ax.grid(which='minor',color='white',linewidth=2); ax.tick_params(which='both',length=0)
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label('Macro-F1 (%)'); cb.outline.set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig('fig1_bertweet_matrix.png',dpi=600,bbox_inches='tight',pad_inches=0.03)
prof=[-6.3,-14.8,-53.9,-1.0]; ide=[-2.1,-1.9,-0.4,0.1]; rnd=[-0.6,-0.2,-0.1,-0.5]; x=np.arange(4); w=0.26
fig,ax=plt.subplots(figsize=(3.45,2.3)); cols=['#2a78d6','#eb6834','#1baf7a']
for k,(vals,name) in enumerate([(prof,'Profanity'),(ide,'Identity terms'),(rnd,'Random words')]):
    ax.bar(x+(k-1)*w,vals,w*0.9,color=cols[k],label=name,edgecolor='white',linewidth=0.5)
for i,v in enumerate(prof): ax.text(x[i]-w,v-1.2,f'{v:.1f}'.replace('-','\u2212'),ha='center',va='top',fontsize=7,color='#3d3d3a')
ax.axhline(0,color='#5f5f5a',linewidth=0.7); ax.set_xticks(x); ax.set_xticklabels(['D1\nCyberbullying','D2\nHateXplain','D3\nDavidson','D4\nHatEval'])
ax.set_ylabel('Change in in-domain\nmacro-F1 (points)'); ax.set_ylim(-62,4); ax.yaxis.grid(True,color='#e6e5e0',linewidth=0.6); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.legend(loc='lower left',frameon=False,handlelength=1.2,title='Words hidden',title_fontsize=7.5,alignment='left')
fig.tight_layout(pad=0.3); fig.savefig('fig3_masking.png',dpi=600,bbox_inches='tight',pad_inches=0.03); print('saved')
