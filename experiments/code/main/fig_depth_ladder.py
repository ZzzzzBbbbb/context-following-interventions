import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['mathtext.default'] = 'bf'
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, '8page_A_Rank_Based_Audit_of_Release_Consistency_in_Steering_Induced_Answer_Flips')
DATA = os.path.join(HERE, 'analysis', 'push_route', 'target_geometry', 'depth_ladder.json')
BUCKETS = ['D1', 'D2', 'D3-10', 'D11-100', 'D100+']
BUCKET_X = [0, 1, 2, 3, 4]
ARMS = [('push', 'push', '#c23b22', 's', '-'), ('grad_ct', 'grad_ct', '#1f77b4', 'o', '--'), ('wu', 'wu', '#2ca02c', '^', '-.')]
POOLED_N = {'D1': '5.5k', 'D2': '2.4k', 'D3-10': '6.1k', 'D11-100': '7.9k', 'D100+': '5.4k'}
with open(DATA) as fh:
    data = json.load(fh)
abs_table = data['f_route_absolute_pooled']
fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=150)
for arm, label, color, marker, ls in ARMS:
    xs, ys, is_d100 = ([], [], [])
    for i, b in enumerate(BUCKETS):
        blk = abs_table[arm][b]
        n = blk['n']
        if n == 0:
            continue
        xs.append(i)
        ys.append(blk['f'])
        is_d100.append(i == 4)
    ax.plot(xs, ys, ls, color=color, linewidth=1.8, zorder=2)
    for x, y, hollow in zip(xs, ys, is_d100):
        if hollow:
            ax.plot([x], [y], marker=marker, color=color, markersize=9, markerfacecolor='none', markeredgewidth=1.6, zorder=3)
        else:
            ax.plot([x], [y], marker=marker, color=color, markersize=9, markerfacecolor=color, zorder=3)
handles = []
for arm, label, color, marker, ls in ARMS:
    h_line, = ax.plot([], [], ls, color=color, linewidth=1.8, marker=marker, markersize=6.5, markerfacecolor=color, label=label)
    handles.append(h_line)
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False, fontsize=12, handlelength=2.2, columnspacing=1.6, prop={'weight': 'bold', 'size': 12})
ax.set_xticks(BUCKET_X)
ax.set_xticklabels([])
ax.set_ylim(-0.02, 1.24)
ax.set_xlim(-0.3, 4.7)
ax.set_ylabel('absolute conversion', fontsize=13.5)
ax.tick_params(labelsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
xt = ax.get_xaxis_transform()
for i, b in enumerate(BUCKETS):
    ax.text(i, -0.093, b, transform=xt, ha='center', va='top', fontsize=12, color='black')
for i, b in enumerate(BUCKETS):
    ax.text(i, -0.258, f'$n \\approx$ {POOLED_N[b]}', transform=xt, ha='center', va='top', fontsize=11, color='#333333')
ax.text(2.0, -0.427, 'baseline-rank bucket', transform=xt, ha='center', va='top', fontsize=13.5, color='black')
fig.subplots_adjust(bottom=0.3, top=0.83)
ax.text(0.98, 0.9, 'D100+ exploratory (hollow)', transform=ax.transAxes, ha='right', va='top', fontsize=10.5, style='italic', color='#555555')
fig.savefig(os.path.join(PAPER, 'fig_depth_ladder.pdf'))
fig.savefig(os.path.join(PAPER, 'fig_depth_ladder.png'), dpi=300)
print('wrote fig_depth_ladder.pdf / fig_depth_ladder.png')
