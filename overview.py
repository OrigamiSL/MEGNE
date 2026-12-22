"""Rebuild the data graphics in Fig. 1 using the same case as Fig. 5."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
from magne.data.access import SENSORS, TARGET
from magne.data.scaling import Scaler

ID, TIME = 'physical_engine_id', 'observation_datetime'
DAY = pd.Timedelta(days=1)
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
COLOURS = LinearSegmentedColormap.from_list('sensors', [
    (0., '#0A2B55'), (.25, '#0D5986'), (.43, '#268FB6'), (.50, '#D5EBE9'),
    (.57, '#58CEC5'), (.75, '#00AAA7'), (1., '#007F92')])
PALETTE = [to_hex(c) for c in COLOURS(np.arange(256))]
ROWS = ['ZT49','ZPCN25','ZVSV','ZVBV','ZPCN12','ZVB1F','ZVB1R','ZVB2F','ZPHSR','ZPHSF']
LEFT, RIGHT = 189.732, 648.567


def svg(w, h, content):
    return f'<svg xmlns="{SVG}" width="{w}px" height="{h}px" viewBox="0 0 {w} {h}">{content}</svg>'


def trace(x, y, col, width, dots=0):
    points = ' '.join(f'{a:.3f},{b:.3f}' for a,b in zip(x,y))
    line = (f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round"/>') if width else ''
    if dots:
        line += ''.join(f'<circle cx="{a:.3f}" cy="{b:.3f}" r="{dots}" fill="{col}"/>'
                        for a,b in zip(x,y))
    return line


def heat(z, left, right, w, h):
    parts = []
    for j, row in enumerate(np.clip((z.T+2)*64, 0, 255).astype(int)):
        y = j*h/10
        for l,r,v in zip(left,right,row):
            parts.append(f'<rect x="{l:.3f}" y="{y:.3f}" width="{r-l+.03:.3f}" '
                         f'height="{h/10+.03:.3f}" fill="{PALETTE[v]}"/>')
    return svg(w,h,''.join(parts))


def graphics(data, obs, washes, case):
    engine = case[ID].unique().item()
    d = obs.loc[obs[ID].eq(engine)].sort_values(TIME).reset_index(drop=True)
    w = washes.loc[washes[ID].eq(engine)].sort_values('wash_datetime')
    # The first supplied margin is shown in Fig. 1 but is never scored in Fig. 5.
    assert engine == 'E006' and len(d)==724 and len(w)==10
    assert d.is_initial_reference.iloc[0] == 1
    np.testing.assert_array_equal(d[TIME].values[1:],case[TIME].values)
    np.testing.assert_allclose(d[TARGET].values[1:],case[TARGET].values,rtol=0,atol=1e-10)
    fold = json.loads((data/'splits/fold_4.json').read_text())
    assert engine in fold['test']
    scale = Scaler.fit(obs[obs[ID].isin(fold['outer_train'])])
    z = scale.sensors(d)[:,[SENSORS.index(k) for k in ROWS]]
    t = ((d[TIME]-d[TIME][0])/DAY).to_numpy()
    wt = ((w.wash_datetime-d[TIME][0])/DAY).to_numpy()
    y = d[TARGET].to_numpy()
    i,j = np.where(np.diff(t)>100)[0]
    assert (i,j)==(48,603)
    # One elapsed-time scale for both installations and all measurement gaps.
    x = LEFT+(RIGHT-LEFT)*t/t[-1]
    wx = LEFT+(RIGHT-LEFT)*wt/t[-1]
    gaps = np.flatnonzero(np.diff(t)>7)+1
    # Both installations use one vertical scale in degrees Celsius.
    yy = 173 - (y-y.min())*34/(y.max()-y.min())
    parts = {}
    a,b = x.copy(),x.copy()
    lines = []
    for k in np.split(np.arange(len(t)),gaps):
        u = x[k]
        a[k] = np.r_[u[0],(u[1:]+u[:-1])/2]
        b[k] = np.r_[(u[1:]+u[:-1])/2,u[-1]]
        lines.append(trace(u-188.976,yy[k]-136.063,'#1a2836',1.04,.54))
    # Match the decimal sensor values exported in Figure1_history.csv.
    parts[18] = heat(z.astype(str).astype(float),a-LEFT,b-LEFT,RIGHT-LEFT,43.465)
    parts[20] = svg(461.102,41.575,''.join(lines))
    for n,samples,width,height in [(28,z[:-1:8],73.701,22.299),(32,z[-1:],4.724,17.008),
                                    (34,z[:-1:50],24.189,16.63)]:
        edges = np.linspace(0,width,len(samples)+1)
        parts[n] = heat(samples,edges[:-1],edges[1:],width,height)

    # Highlighted windows use zero-based, half-open row indices in the E006 history.
    windows = [(55,310),(320,480),(485,604),(604,724)]
    bounds = [(a[lo],b[hi-1]) for lo,hi in windows]
    for n,idx,col,width,colour in [(6,0,'ZT49',120.189,'#006788'),(8,1,'ZPCN12',132.283,'#00877e')]:
        sl = slice(*windows[idx])
        vals = d[col].values[sl]
        u = 2+(width-4)*(t[sl]-t[sl][0])/np.ptp(t[sl])
        v = 26-22*(vals-vals.min())/np.ptp(vals)
        # Keep the selected windows, but never join or smooth across a gap.
        cuts = gaps[(gaps>sl.start)&(gaps<sl.stop)]-sl.start
        content = ''.join(f'<rect x="{u[j-1]}" y="1" width="{u[j]-u[j-1]}" '
                          'height="26.8" fill="#e2e8ed"/>' for j in cuts)
        for k in np.split(np.arange(len(v)),cuts):
            if idx==0:
                trend = gaussian_filter1d(v[k], min(10,max(1,len(k)/5)))
                content += trace(u[k],v[k],colour,0,.5)+trace(u[k],trend,colour,1.6)
            else:
                content += trace(u[k],v[k],colour,1.05)
        parts[n] = svg(width,28.724,content)
    grid = np.linspace(-3.6,3.6,125)
    phase = []
    for lo,hi in windows[2:]:
        v = d.ZPHSR.values[lo:hi]
        v = (v-v.mean())/v.std()
        phase.append((v,gaussian_kde(v)(grid)))
    peak = max(k.max() for _,k in phase)
    extent = max(abs(v).max() for v,_ in phase)
    for (v,density),n in zip(phase,[14,10]):
        u = np.linspace(.7,33.3,len(grid))
        v1 = 12.6-11*density/peak
        fill = '<polygon points="0.7,12.6 '+' '.join(f'{l:.2f},{r:.2f}' for l,r in zip(u,v1))
        parts[n] = svg(34.016,13.417,fill+' 33.3,12.6" fill="#acd3d3"/>'+trace(u,v1,'#006f79',1.1))
        parts[n+2] = svg(125.102,13.417,trace(np.linspace(.8,124.3,len(v)),6.7-6*v/extent,'#00797d',.95))
    for n,event in [(24,2),(26,3)]:
        sel = (t>=wt[event]-10)&(t<=wt[event]+20)
        u,v = t[sel],y[sel]
        parts[n] = svg(18.898,18.898,trace(2+14.9*(u-u.min())/np.ptp(u),
                         14.6-10.3*(v-v.min())/np.ptp(v),'#19334c',1.1,.95))
    frame = d[[ID,'installation_id',TIME,TARGET]].copy()
    frame['x_px'] = x
    frame[["z_"+k for k in ROWS]] = z
    return parts,wx,bounds,yy,frame


def render_browser(out):
    # Use the local Chromium print engine for vector PDF. SVG is always produced.
    browser = os.environ.get('MAGNE_BROWSER') or next((shutil.which(b) for b in
        ('google-chrome','chromium','chromium-browser','chrome','msedge') if shutil.which(b)),None)
    if not browser:
        browser = next((p for p in [r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'] if Path(p).is_file()),None)
    if not browser:
        print('Figure1.svg ready. Set MAGNE_BROWSER to a Chrome/Chromium executable for PDF and PNG.')
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        doc = Path(tmp)/'figure.html'
        content = (out/'Figure1.svg').read_text(encoding='utf8')
        doc.write_text('<!doctype html><meta charset="utf-8"><style>@page{size:179.98722mm 81.73861mm;margin:0}'
                       'body{margin:0}svg{display:block}body>svg{width:100vw;height:auto}'
                       '@media print{body>svg{width:179.98722mm;height:81.73861mm}}</style>'+content,encoding='utf8')
        args = [browser,'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
                '--no-pdf-header-footer','--hide-scrollbars','--window-size=2041,927',f'--user-data-dir={tmp}/profile']
        for flag,ext in [('print-to-pdf','pdf'),('screenshot','png')]:
            dest = Path(tmp)/('Figure1.'+ext)
            subprocess.run([*args,f'--{flag}={dest}',doc.as_uri()],check=True,timeout=60)
            shutil.copyfile(dest,out/dest.name)


def overview(out,data,obs,washes,case):
    parts,wx,_,_,frame = graphics(data,obs,washes,case)
    frame.to_csv(out/'Figure1_history.csv',index=False)
    layout = ET.parse(Path(__file__).with_name('overview_layout.svg')).getroot()
    times = frame[TIME].diff()/DAY
    x = frame.x_px.to_numpy()
    gap_indices = list(frame.index[times>7])
    bands = layout.findall('./{*}g[@data-gap]')
    assert len(bands) == len(gap_indices)
    for band,j in zip(bands,gap_indices):
        band[0].set('x',str(x[j-1]))
        band[0].set('width',str(x[j]-x[j-1]))
    for label in layout.findall('./{*}g[@data-duration]'):
        j = int(label.get('data-duration'))
        label.find('.//{*}tspan').text = f'{times[j]:.0f}-day observation gap'
    slots = layout.findall('./{*}svg[@data-slot]')
    assert len(slots)==len(parts)
    for slot in slots:
        chart = ET.fromstring(parts[int(slot.get('data-slot'))])
        slot.set('viewBox',chart.get('viewBox'))
        slot.extend(chart)
    for marker in layout.findall('./{*}g[@data-wash]'):
        dx = wx[int(marker.get('data-wash'))]-float(marker.get('data-origin'))
        marker.set('transform',f'translate({dx:.6f} 0)')
    (out/'Figure1.svg').write_text(ET.tostring(layout,encoding='unicode'),encoding='utf8')
    try:
        render_browser(out)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'Figure1.svg ready. Browser export unavailable ({exc}).')
