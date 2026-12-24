import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(figsize=(6.3,2.5))
import csv
rows=list(csv.DictReader(open('results/summary.csv')))
for key,l,m,c in [('Uniform','Uniform','o','#777777'),('TopK','TopK','^','#202020'),('GIFT','GIFT','s','#42668b'),('GIFT+time','GIFT+Time','D','#a04b26')]:
 y=[float(r['coverage_pct']) for r in rows if r['method']==key]
 ax.plot(range(4),y,marker=m,label=l,color=c,ls='--' if l in ['Uniform','TopK'] else '-')
ax.set(xticks=range(4),xticklabels=['4','8','16','32'],ylabel='Event coverage (%)',ylim=(0,106),xlabel='Frame budget');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False);fig.tight_layout(pad=.25);fig.savefig('results/coverage.png',dpi=350)
