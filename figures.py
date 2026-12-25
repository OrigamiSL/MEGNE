"""Portable scientific redraws of Figs. 1–5. No presentation software."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
import pandas as pd
import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d

BLUE, ORANGE, INK, MINT = '#087f82','#df792f','#233647','#81c5bf'
PALETTE = [BLUE,'#5180af',ORANGE,'#86549a','#889ba9']
ID,TIME,Y = 'physical_engine_id','observation_datetime','target_egthdm_c'
DAY = pd.Timedelta(days=1)


def save(fig,out,n):
    for ext in ['pdf','png']:
        fig.savefig(out/f'Figure{n}.{ext}',dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def geometry(out,ctl,t):
    samples = pd.read_csv(ctl/'gdnn_control_samples.csv')
    dist = pd.read_csv(ctl/'gdnn_illustration_distances.csv')
    f = plt.figure(figsize=(11,7.8),layout='constrained')
    grid = f.add_gridspec(3,4,height_ratios=[1,1,1.2])
    for j,(name,v) in enumerate(samples.groupby('case')):
        ax = f.add_subplot(grid[0,j])
        ax.plot(v.t,v.value,color=PALETTE[j],lw=.75)
        ax.axhline(v.value.mean(),ls='--',color=INK,lw=.8)
        for k in (-1,1):
            ax.axhline(v.value.mean()+k*v.value.std(ddof=0),color=MINT,lw=.7)
        ax.set(title=['a   P0   Reference','P1   Location and scale','P2   Shape','P3   Temporal evolution'][j],
               xlabel='Sample position',ylim=(-3.5,5.6))
    ax = f.add_subplot(grid[1,:])
    x = np.arange(3)
    for j,label in enumerate(['Local standardization','Marginal $W_2$','Common geometry']):
        vals = dist.iloc[:,[1,2,-1][j]]
        bars = ax.bar(x+.24*(j-1),vals,width=.23,color=PALETTE[j],label=label)
        ax.bar_label(bars,labels=[f'{z:.3f}' for z in vals],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=dist.pair,ylabel='Squared distance',ylim=(0,3.6))
    ax.set_title('b   Illustrative comparisons',loc='left')
    ax.legend(ncol=3,loc='upper left')
    x = np.arange(4)
    for j,method in enumerate(['GDNN','Marginal $W_2$','Volterra']):
        ax = f.add_subplot(grid[2,:2] if not j else grid[2,j+1])
        if j==0:
            low = np.zeros(4)
            for k in range(3):
                vals = t[f'D{k+1}_mean'].values
                ax.bar(x,vals,bottom=low,width=.55,color=PALETTE[k],label=f'D{k+1}')
                low+=vals
            ax.legend(ncol=3)
        else:
            vals = t[['w2_squared_mean_sensor_mean','volterra2_feature_lift_std_ordered_mean'][j-1]]
            ax.scatter(x,vals,c=[BLUE if z>1e-10 else 'white' for z in vals],edgecolors=BLUE)
            ax.set_ylim(-.05*max(vals),1.17*max(vals))
        ax.set_title(('c   ' if not j else '')+method,loc='left')
        ax.set_xticks(x,['Shift','Scale','Shape','Evolution'],rotation=30)
        ax.set_xlim(-.6,3.6)
        if not j:
            ax.set_ylabel('Mean squared distance')
    save(f,out,2)


def wash(out,ctl,obs,t,compression):
    f = plt.figure(figsize=(13,11.5))
    grid = f.add_gridspec(4,6,height_ratios=[1.15,1,1,1],hspace=.72,wspace=1.3)
    z = np.load(ctl/'heatmap.npz')
    events = pd.read_csv(ctl/'heatmap_events.csv',parse_dates=['wash_datetime'])
    heat = np.full_like(z['delta_raw_c'],np.nan)
    for i,r in events.iterrows():
        g = obs[obs.installation_id.eq(r.installation_id)]
        day = (g[TIME]-r.wash_datetime).dt.days
        baseline = g.loc[day.between(-7,-1),Y].median()
        heat[i] = g[Y].groupby(day).median().reindex(np.arange(61)).values-baseline
    heat[np.isnan(z['delta_raw_c'])] = np.nan
    np.testing.assert_allclose(heat,z['delta_raw_c'],atol=1e-9)
    ax = f.add_subplot(grid[0,:2])
    img = ax.pcolormesh(np.arange(62),np.arange(18),heat,cmap='RdBu_r',vmin=-12,vmax=12)
    ax.invert_yaxis()
    ax.set(xlabel='Days after wash',ylabel='Wash event',yticks=[.5,8.5,16.5],yticklabels=[1,9,17])
    ax.set_title('a   Margin change',loc='left')
    f.colorbar(img,ax=ax,label='°C',shrink=.8)
    reports = pd.read_csv(ctl/'wash_pairs.csv',parse_dates=['wash_datetime','post_datetime'])
    g = obs[obs[ID].eq('E022')]
    h = reports[reports[ID].eq('E022')]
    ax = f.add_subplot(grid[0,2:5])
    t0 = g[TIME].min()
    ax.plot((g[TIME]-t0)/DAY,g[Y],'.',color='#98a6b4',ms=2.5,label='Reference')
    for c,dt,label,color in [('pre_c','wash_datetime','Pre',BLUE),('post_c','post_datetime','Post',ORANGE)]:
        ax.scatter((h[dt]-t0)/DAY,h[c],s=17,label=label,color=color)
    ax.set(xlabel='Days since first observation',ylabel='EGT margin (°C)',title='Engine E022')
    ax.legend(ncol=3,fontsize=8)
    ax = f.add_subplot(grid[0,5])
    delta = reports.post_c-reports.pre_c
    print('Recorded pairs, range:',len(delta),delta.min(),delta.max())
    ax.boxplot(delta,showfliers=False,widths=.6)
    ax.scatter(1+np.random.default_rng(42).uniform(-.18,.18,len(delta)),delta,s=4,color=BLUE,alpha=.45)
    ax.set(xticks=[],title='327 washes',ylabel='Post − pre (°C)')
    griddata = np.load(ctl/'grid.npz')
    x,rates = griddata['time'],griddata['rate']
    gates = pd.read_csv(ctl/'gates.csv')
    eta = expit(gates.logit_coupling).max()
    np.testing.assert_allclose(rates[[0,-1]],[1-eta,1+eta])
    exact = np.exp(-rates[:,None]*x)
    approx,term,err = np.zeros_like(exact),np.exp(-x)[None,:],{}
    for j in range(4):
        approx += term
        term = term*(1-rates[:,None])*x/(j+1)
        if j+1 in griddata['orders']:
            err[f'p{j+1}'] = np.abs(approx-exact).max(axis=1)
    print('Rate band and worst errors:',eta,[x.max() for x in err.values()])
    pd.DataFrame(dict(rate=rates,**err)).to_csv(out/'basis_error.csv',index=False)
    for i,(a,lab) in enumerate([(exact,'b   Normalized response'),
                                (np.array(list(err.values())).T,'Maximum normalized error')]):
        ax = f.add_subplot(grid[1,3*i:3*i+3])
        m = ax.imshow(a,origin='lower',aspect='auto',extent=[0,6 if not i else 3,rates.min(),rates.max()],
                      cmap='viridis' if not i else 'magma')
        if i:
            ax.set_xticks([.5,1.5,2.5],[1,2,4])
        ax.set_title(lab,loc='left')
        ax.set(xlabel='Memory order $p$' if i else r'Scaled elapsed time ($\lambda_c u$)',
               ylabel=r'Relative decay rate ($\lambda/\lambda_c$)')
        f.colorbar(m,ax=ax,shrink=.82)
    z = np.load(ctl/'mixture.npz')
    q = z['density_heterogeneity']
    raw = np.stack([3.2+.8*q,1.2+.3*np.sin(2*np.pi*q),1-4.5*q],-1)
    weights = raw/raw.sum(-1,keepdims=True)*z['density_total_area_c'][:,None]
    rates = .05+.03*np.stack([-.8+.2*np.sin(2*np.pi*q),-.2+.5*q,.75+.2*np.cos(2*np.pi*q)],-1)
    ax = f.add_subplot(grid[2,:3])
    xx = np.linspace(-.1,1.5,1200)
    for i,day in enumerate([3,20,120]):
        vals = (weights*np.exp(-rates*day)).sum(-1)
        np.testing.assert_allclose(vals,z['density_candidate_remaining'][z['density_candidate_elapsed_days']==day][0])
        w = z['density_weights']
        sd = np.sqrt(np.average((vals-np.average(vals,weights=w))**2,weights=w))
        bins = np.histogram(vals,bins=xx,weights=w)[0]
        density = gaussian_filter1d(bins,.16*sd/np.diff(xx)[0])
        ax.fill_between(xx[:-1],2-i,2-i+.85*density/density.max(),color=PALETTE[i],alpha=.85)
    ax.set(xlabel='Remaining response (°C)',yticks=[2,1,0],yticklabels=['3 d','20 d','120 d'])
    ax.set_title('c   Controlled responses',loc='left')
    ax = f.add_subplot(grid[2,3:])
    a = compression.query('order <= 8')
    ax.semilogy(a.order,a.mean_c,'o-',color=BLUE)
    ax.axhline(.01,color=ORANGE,ls='--',label='0.01 °C budget')
    ax.set(xlabel='Retained order',ylabel='Mean absolute difference (°C)',title='Memory-order selection')
    ax.legend()
    for i,col in enumerate(['observation_gap_mae_c','repeated_washes_mae_c']):
        ax = f.add_subplot(grid[3,3*i:3*i+3])
        ax.set_title(['d   Postwash observation gaps','Closely spaced washes'][i],loc='left')
        ax.plot(range(6),t[col],'-o',color=BLUE)
        ax.scatter(3,t[col].iloc[3],s=80,color=ORANGE,zorder=4)
        ax.set(xticks=range(6),xticklabels=t.order_p,xlabel='Memory order $p$',ylabel='MAE (°C)')
    save(f,out,4)


def performance(out,d,engines):
    f,axes = plt.subplots(2,2,figsize=(11,8),layout='constrained')
    ax = axes[0,0]
    im = ax.hist2d(d[Y],d.MAGNE,bins=100,norm=LogNorm(),cmap='viridis')
    f.colorbar(im[-1],ax=ax,label='Count')
    ax.plot([0,120],[0,120],'--',color=INK,lw=.8)
    ax.set(xlabel='Reference margin (°C)',ylabel='Estimated margin (°C)')
    ax.set_title(f'a   MAE {(d.MAGNE-d[Y]).abs().mean():.2f} °C',loc='left')
    inset = ax.inset_axes([.62,.12,.34,.24])
    inset.hist(d.MAGNE-d[Y],bins=51,density=True,color=BLUE)
    inset.set(yticks=[],xlabel='Error (°C)')
    for rect,x,orientation in [([0,1,1,.04],d[Y],'vertical'),([1,0,.04,1],d.MAGNE,'horizontal')]:
        side = ax.inset_axes(rect)
        side.hist(x,bins=100,density=True,orientation=orientation,color=MINT)
        if orientation=='vertical':
            side.set_xlim(ax.get_xlim())
        else:
            side.set_ylim(ax.get_ylim())
        side.axis('off')
    ax = axes[0,1]
    ax.plot([0,12],[0,12],'--',color='#8e9dab',lw=.9)
    for i,m in enumerate(['o','s','^','D'],1):
        en = engines.loc[d.loc[d.fold.eq(i),ID].unique()]
        ax.scatter(en.wasserstein2,en.MAGNE,label=f'Fold {i}',marker=m,color=PALETTE[i-1])
    ax.set(xlabel='Marginal $W_2$ MAE (°C)',ylabel='MAGNE MAE (°C)')
    ax.set_title('b   Paired engines',loc='left')
    ax.legend(ncol=2)
    ax = axes[1,0]
    for j,k in enumerate(['MAGNE','wasserstein2','volterra2','nonstationary']):
        x = engines[k]
        q = x.quantile([.25,.5,.75]).values
        ax.scatter(x,j+np.linspace(-.15,.15,len(x)),color=PALETTE[j],s=15,alpha=.75)
        ax.plot(q[[0,2]],[j,j],lw=5,color=INK)
        ax.scatter(q[1],j,c='white',edgecolor=INK,zorder=4)
    ax.set(xscale='log',yticks=range(4),yticklabels=['MAGNE','Marginal $W_2$','Volterra','Non-stationary Transformer'],xlabel='Engine MAE (°C)')
    ax.invert_yaxis()
    ax.set_title('c   Per-engine errors',loc='left')
    ax = axes[1,1]
    keys = ['MAGNE','only_d1','only_d2','only_d3','no_gdnn']
    x = d[keys].sub(d[Y],axis=0).abs().groupby(d.fold).mean().T.values
    ax.imshow(x,cmap='Blues',aspect='auto',vmin=0)
    ax.set(xticks=range(4),xticklabels=range(1,5),yticks=range(5),
           yticklabels=['MAGNE','D1 only','D2 only','D3 only','Sensor-free'],xlabel='Fold')
    for (i,j),v in np.ndenumerate(x):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>x.max()*.6 else INK)
    ax.set_title('d   MAE by fold (°C)',loc='left')
    save(f,out,3)


def longitudinal(out,g,obs,w):
    f = plt.figure(figsize=(13,5.7),layout='constrained')
    grid = f.add_gridspec(2,3,height_ratios=[1,3],width_ratios=[1.5,1,1])
    ax = f.add_subplot(grid[0,:])
    e = g[ID].iloc[0]
    o = obs[obs[ID].eq(e)]
    t0 = o[TIME].min().normalize()
    days = ((o[TIME]-t0)/DAY).values
    wash = ((w.loc[w[ID].eq(e),'wash_datetime']-t0)/DAY).values
    ax.vlines(days,0,1,color=MINT,lw=1,label='Recorded day')
    ax.scatter(wash,np.ones(len(wash)),marker='v',color=ORANGE,label='Wash')
    ax.set(yticks=[],xlabel='Days since first recorded day',ylim=(0,1.3))
    ax.set_title('Observation calendar   ·   Engine '+e,loc='left')
    ax.legend(loc='upper right',ncol=2)
    for j,(title,part) in enumerate([('Full history',g),('Wash neighbourhood',g[g.wash]),('Installation transition',g[g.reinstallation])]):
        ax = f.add_subplot(grid[1,j])
        for _,v in part.groupby('installation_rank'):
            x = (v[TIME]-t0)/DAY
            if j==2 and v.installation_rank.iloc[0]==2:
                x = x-500
            ax.scatter(x,v[Y],color='#8e9aa3',s=10,label='Reference')
            ax.plot(x,v.MAGNE,color=BLUE,lw=1.4,label='MAGNE')
            ax.plot(x,v.prediction_egthdm_c_reference,color=ORANGE,ls='--',lw=1.3,label='Known-reference model')
            r = v.is_installation_reference.astype(bool)
            ax.scatter(x[r],v.loc[r,'prediction_egthdm_c_reference'],facecolor='white',edgecolor=ORANGE,marker='D',zorder=5)
        ax.set(xlabel='Elapsed days',ylabel='EGT margin (°C)')
        ax.set_title(title,loc='left')
        if j==0:
            handles,labels = ax.get_legend_handles_labels()
            ax.legend(handles[:3],labels[:3],fontsize=8)
        if j==1:
            for day in wash:
                if x.min()<=day<=x.max():
                    ax.axvline(day,ls=':',color=INK)
            ax.vlines(x,0,.04,color=BLUE,transform=ax.get_xaxis_transform())
        if j==2:
            edge = ((part.loc[part.installation_rank.eq(1),TIME].max()-t0)/DAY)
            ax.axvspan(edge+1,edge+part.gap.max()-501,color='#eff3f5')
            ax.set_xlabel('Elapsed days (500 d omitted at break)')
            ticks = ax.get_xticks()
            ticks = [v for v in ticks if v<=edge or v>=edge+part.gap.max()-500]
            lo,hi = ax.get_xlim()
            ax.set_xticks(ticks,[str(int(v if v<=edge else v+500)) for v in ticks])
            ax.set_xlim(lo,hi)
            ax.text(.5,.55,f'{part.gap.max():.2f} d gap',transform=ax.transAxes,ha='center')
    save(f,out,5)


def render(out,data,obs,w,d,engines,tables,c,g):
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold',
                         'axes.spines.right':False,'axes.spines.top':False,'text.color':INK,
                         'axes.edgecolor':'#9bacb4','axes.titlepad':12,'legend.frameon':False,
                         'pdf.fonttype':42})
    from overview import overview
    overview(out,data,obs,w,g)
    geometry(out,data/'controls',tables[0])
    performance(out,d,engines)
    wash(out,data/'controls',obs,tables[2],c)
    longitudinal(out,g,obs,w)

