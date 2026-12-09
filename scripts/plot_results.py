# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Plot bundled progress with faint seed traces, means, and sample SD bands."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'Baseline': '#297F86', 'PPO': '#8A639C', 'SFT': '#CA784E', 'SFT+GAIL-PPO': '#4F658A'}
STYLES = {'Baseline': '-', 'PPO': '--', 'SFT': '-.', 'SFT+GAIL-PPO': ':'}
GAMES = ('game1-1-easy', 'game2-1-easy', 'game3-2-easy')
LIMIT = 2048


def series(row, metric):
    points = {p['action']: p for p in row['progress_points']}
    keys = tools = 0
    values = []
    for action in range(LIMIT+1):
        if action in points:
            keys, tools = points[action]['key_steps'], points[action]['tools_collected']
        if metric == 'progress':
            value = 100*(keys+tools)/(row['total_key_steps']+row['total_tools'])
        elif metric == 'tools':
            value = tools
        else:
            value = keys
        values.append(value)
    return values


def render(rows, output, metric):
    labels = {'progress': ('Escape progress', 'Progress (%)'),
              'tools': ('Tools collected', 'Cumulative tools collected'),
              'keys': ('Key steps completed', 'Completed key steps')}
    title, ylabel = labels[metric]
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.labelcolor':'#4B515B', 'text.color':'#303640',
                         'xtick.color':'#69727D', 'ytick.color':'#69727D',
                         'svg.fonttype':'none', 'pdf.fonttype':42})
    fig, axes = plt.subplots(1,3,figsize=(14.4,4.7),sharey=metric=='progress')
    fig.patch.set_facecolor('white')
    diagnostics=[]
    for ax,game in zip(axes,GAMES):
        ax.set_facecolor('#FAFAFC')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DEE2E8',linewidth=.7,alpha=.75)
        for edge in ('top','right'):ax.spines[edge].set_visible(False)
        for edge in ('bottom','left'):ax.spines[edge].set_color('#D4D9E0')
        for policy,color in COLORS.items():
            group=sorted([r for r in rows if r['game']==game and r['policy']==policy],key=lambda r:r['seed'])
            if [r['seed'] for r in group] != [1601,1602,1603,1604]:
                raise ValueError('Expected four evaluation seeds per group.')
            for row in group:
                if not row['actual_escape'] and row['total_steps'] != LIMIT:
                    raise ValueError('Incomplete trajectories cannot be carried forward.')
            curves=[series(row,metric) for row in group]
            mean=[statistics.mean(v) for v in zip(*curves)]
            sd=[statistics.stdev(v) for v in zip(*curves)]
            ceiling = 100 if metric=='progress' else group[0]['total_tools' if metric=='tools' else 'total_key_steps']
            ax.fill_between(range(LIMIT+1),[max(0,m-s) for m,s in zip(mean,sd)],
                            [min(ceiling,m+s) for m,s in zip(mean,sd)],
                            step='post',color=color,alpha=.10,linewidth=0,zorder=1)
            for row,values in zip(group,curves):
                end=row['total_steps']
                ax.step(range(end+1),values[:end+1],where='post',color=color,alpha=.22,linewidth=.8,zorder=2)
            ax.step(range(LIMIT+1),mean,where='post',color=color,linewidth=2.4,
                    linestyle=STYLES[policy],zorder=3)
            diagnostics.append(dict(game=game,policy=policy,metric=metric,
                                    final_mean=mean[-1],final_sample_sd=sd[-1],n=4))
        ax.set_title(f"{game[4:-5]}  |  {'Test' if game=='game3-2-easy' else 'Train'}",loc='left',fontsize=12,fontweight='bold',pad=12)
        ax.set_xlim(0,LIMIT)
        ax.set_xticks([0,512,1024,1536,2048])
        ax.set_ylim(0,ceiling*1.04)
        ax.set_xlabel('Environment actions',labelpad=9)
    axes[0].set_ylabel(ylabel,labelpad=10)
    fig.suptitle(title,x=.065,y=.985,ha='left',fontsize=17,fontweight='bold')
    handles=[Line2D([0],[0],color=c,lw=2.4,linestyle=STYLES[p],label=p) for p,c in COLORS.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.92),ncol=4,frameon=False,fontsize=10)
    fig.text(.065,.025,'Faint lines: 4 individual seeds  |  Shading: ±1 sample SD (not CI)  |  Escaped runs retain final progress in the mean',fontsize=8.3,color='#68717E')
    fig.subplots_adjust(left=.065,right=.985,top=.77,bottom=.18,wspace=.18)
    stem={'progress':'progress_summary','tools':'tools_summary','keys':'key_steps_summary'}[metric]
    for ext in ('png','svg','pdf'):
        fig.savefig(output/f'{stem}.{ext}',dpi=200,facecolor='white')
    plt.close(fig)
    return diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy_metrics')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/policy_metrics/metrics.json'
    rows=json.loads(source.read_text())
    summary=json.loads((ROOT/'results/policy_metrics/summary.json').read_text())
    expected={(r['game'],r['policy']):r for r in summary['aggregates']}
    checks=[]
    for metric,field in [('progress','progress_pct'),('tools','tools_collected'),('keys','key_steps')]:
        diagnostics=render(rows,args.output,metric)
        for row in diagnostics:
            target=expected[(row['game'],row['policy'])][field]
            assert abs(row['final_mean']-target['mean'])<1e-9
            assert abs(row['final_sample_sd']-target['sample_sd'])<1e-9
        checks.extend(diagnostics)
    (args.output/'plot_summary_metadata.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),colors=COLORS,
        band='sample mean +/- 1 sample SD, clipped to physical bounds; not a confidence interval',
        terminal_handling='individual traces end at termination; means retain terminal progress for escaped runs until action 2048',
        smoothing='none; post-step interpolation',validation=checks),indent=2)+'\n')
    print('Created progress, tools, key-step figures (PNG/SVG/PDF); all 36 final mean/SD pairs match tables.')


if __name__=='__main__':main()
