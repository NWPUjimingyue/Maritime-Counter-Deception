"""Common style of all result figures (maritime version).

Look of common numerical software as used in recent Expert Systems with Applications articles: boxed axes
with inward ticks, light dotted major grid, Times-like serif text, thin black legend frames, and a short
sub-caption '(a) title' centred below each panel. Colours follow the
deep default palette of common numerical software without green or pale tints; every method also keeps one marker and one
line style, so the figures stay readable in greyscale. No annotations are drawn inside the axes.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

import os as _os
TW = float(_os.environ.get('FIG_TW', 7.16))   # text width (in): 7.16 for IEEE, 6.47 for elsarticle 3p
from paths import FIG_DIR as FIG_OUT, CACHE as _CACHE
CHECK = None   # optional layout check (callable); None skips it
CW = 3.5       # IEEE column width (in)
FS = 8.0

rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.0,
    'axes.linewidth': 0.6, 'axes.edgecolor': 'black', 'axes.labelpad': 2.0,
    'axes.spines.top': True, 'axes.spines.right': True,
    'axes.grid': True, 'axes.grid.which': 'major', 'axes.axisbelow': True,
    'grid.color': '#BDBDBD', 'grid.linestyle': (0, (1, 2)), 'grid.linewidth': 0.5,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
    'lines.linewidth': 1.2, 'lines.markersize': 3.8, 'lines.markeredgewidth': 0.7,
    'legend.frameon': True, 'legend.framealpha': 1.0, 'legend.edgecolor': 'black', 'legend.fancybox': False,
    'legend.borderpad': 0.3, 'legend.handlelength': 2.0, 'legend.handletextpad': 0.4,
    'legend.columnspacing': 0.8, 'legend.labelspacing': 0.2, 'legend.borderaxespad': 0.4,
    'patch.linewidth': 0.6, 'hatch.linewidth': 0.5, 'hatch.color': 'black',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400, 'figure.dpi': 150,
})

# deep palette of common numerical software, green and pale tints removed
PAL = dict(blue='#0072BD', orange='#D95319', gold='#B07D00', purple='#7E2F8E', red='#A2142F',
           black='#000000', grey='#595959', brown='#8C564B', navy='#1F3A93')

# observers: (colour, marker, line style, label). Colour encodes the depth family (O1 orange, O2 fleet, commitment
# check navy, proposed observer observer, baselines black, grey, brown, purple, gold); line style and marker the variant.
OBS = {
    'R0': (PAL['grey'], 'v', (0, (1, 1.5)), 'O0'),
    'IPOMDP': (PAL['black'], 'x', (0, (4, 1.5)), 'I-POMDP'),
    'SPRT': (PAL['black'], 'P', (0, (2, 1.5)), 'SPRT'),
    'aleph': (PAL['brown'], 'D', (0, (5, 2)), r'$\aleph$-IPOMDP'),
    'MARL': (PAL['purple'], '*', ':', 'MARL'),
    'Hedge': (PAL['grey'], 'h', (0, (1, 1)), 'Even split'),
    'Late': (PAL['gold'], '<', (0, (4, 1.2, 1, 1.2)), 'Late commit'),
    'R1': (PAL['orange'], 'o', '--', 'O1'),
    'R1-M1': (PAL['orange'], '^', '-.', 'O1-M1'),
    'R2': (PAL['blue'], 's', '--', 'O2'),
    'R2-Mix': (PAL['blue'], 'd', ':', 'O2-Mix'),
    'R1-FE': (PAL['orange'], 'o', '-', 'O1-FE'),
    'R2-FE': (PAL['blue'], 's', '-', 'O2-FE'),
    'R2-FE-C': (PAL['navy'], 'p', '-', 'O2-FE-CC'),
    'R2-FE-CA': (PAL['red'], 'H', '-', 'O2-FE-CCA'),
}
# fleet policies
FLT = {'B0': (PAL['black'], 'o', 'F0'), 'DPP': (PAL['brown'], 'v', 'DPP'), 'MARL-B': (PAL['grey'], '*', 'MARL-F'),
       'B1': (PAL['purple'], '^', 'F1'), 'B2': (PAL['blue'], 's', 'F2'), 'B2-A': (PAL['gold'], 'D', 'F2-A'),
       'B2-MA': (PAL['orange'], 'h', 'F2-WB'), 'Q': (PAL['red'], 'P', 'F2-Q'), 'TA': (PAL['grey'], 'X', 'TA')}
# detectors
DET = {'meta': (PAL['red'], 'o', '-', 'Meta-level'), 'cusum': (PAL['blue'], 's', '--', 'CUSUM'),
       'unif': (PAL['brown'], '^', '-.', 'Uniform alt.'), 'esurp': (PAL['black'], 'v', (0, (4, 1.2, 1, 1.2)), 'Excess surprise'),
       'typ': (PAL['gold'], 'D', ':', 'Typicality'), 'surp': (PAL['black'], 'v', (0, (4, 1.2, 1, 1.2)), 'Surprise'),
       'gsurp': (PAL['purple'], '*', ':', 'GRU surprise'), 'gflip': (PAL['orange'], '<', (0, (5, 2)), 'GRU drop'),
       'gsw': (PAL['grey'], 'P', '-.', 'GRU switch')}
HATCH = ['', '////', 'xxxx', '....', '\\\\\\\\', '++']


def grid_fig(nr, nc, w=TW, h_panel=1.75, wspace=0.32, hspace=0.62, left=0.065, right=0.985, bottom=None, top=0.985):
    """Equal panels; returns fig and axes array. Space below each row holds the panel label."""
    h = nr * h_panel + 0.32 * nr + 0.05
    fig, axs = plt.subplots(nr, nc, figsize=(w, h), squeeze=False)
    b = bottom if bottom is not None else 0.36 / h + 0.02
    fig.subplots_adjust(left=left, right=right, bottom=b, top=top, wspace=wspace, hspace=hspace)
    return fig, axs


def label_panels(fig, axs, titles=None, letters='abcdefghij', dy=0.30):
    """Sub-captions '(a) title' centred below each axes, under the x-axis label; aligned within each row."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axl = list(np.ravel(axs))
    y0 = [ax.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for ax in axl]
    rows = {}
    for i, ax in enumerate(axl):
        rows.setdefault(round(ax.get_position().y0, 3), []).append(i)
    ylab = {}
    for idx in rows.values():
        m = min(y0[i] for i in idx)
        for i in idx:
            ylab[i] = m
    for i, ax in enumerate(axl):
        pos = ax.get_position()
        txt = '(%s)' % letters[i] if not titles else '(%s) %s' % (letters[i], titles[i])
        fig.text((pos.x0 + pos.x1) / 2, ylab[i] - 0.006, txt, ha='center', va='top', fontsize=FS)


def med_iqr(ax, x, data, color, marker, ls, label=None, axis=0, lw=1.0, capsize=1.8, ms=3.5, off=0.0):
    data = np.asarray(data, float)
    m = np.nanmedian(data, axis=axis)
    lo, hi = np.nanpercentile(data, 25, axis=axis), np.nanpercentile(data, 75, axis=axis)
    xx = np.asarray(x, float) + off
    ax.errorbar(xx, m, yerr=[m - lo, hi - m], color=color, marker=marker, ls=ls, lw=lw, ms=ms,
                capsize=capsize, elinewidth=0.6, capthick=0.6, mfc='white', mew=0.8, label=label)
    return m


def _tex_aleph(fig):
    """Draw the aleph of the aleph-IPOMDP label with the Computer Modern glyph used in the manuscript."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    for t in fig.findobj(mtext.Text):
        if '\\aleph' in t.get_text():
            t.set_math_fontfamily('cm')


def save(fig, name, check=None):
    import os
    _tex_aleph(fig)
    os.makedirs(FIG_OUT, exist_ok=True)
    os.makedirs(_CACHE, exist_ok=True)
    fig.savefig(f'{FIG_OUT}/{name}.pdf', bbox_inches='tight', pad_inches=0.01)
    fig.savefig(f'{_CACHE}/{name}.png', dpi=200, bbox_inches='tight', pad_inches=0.01)
    out = check(fig, bbox_inches='tight', final_width_in=fig.get_size_inches()[0], min_pt=7) if check else None
    plt.close(fig)
    return out


def dot_rows(ax, labels, series, specs, xlabel, xlim=None, connect=True):
    """Horizontal dot plot: one row per category, one marker per series, joined by a thin range line."""
    n = len(labels)
    y = np.arange(n)[::-1]
    vals = np.array(series, float)            # shape (n_series, n)
    if connect:
        for j in range(n):
            col = vals[:, j][np.isfinite(vals[:, j])]
            if col.size > 1:
                ax.plot([col.min(), col.max()], [y[j], y[j]], color='0.35', lw=0.6, zorder=1)
    for k, (c, m, filled, lab) in enumerate(specs):
        ax.plot(vals[k], y, ls='none', marker=m, color=c, mec=c, mfc=c if filled else 'white', ms=4.5, mew=0.9,
                label=lab, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', which='both', right=False, left=False)
    ax.set_ylim(-0.6, n - 0.4)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
