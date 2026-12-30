"""
Library_plotting.py - Plotting class for the learning curves of a trial.

Contents
--------
LearningCurvePlot    - Loss and accuracy learning curves of one trial, side by side.
plot_learning_curves - Draws, saves to plots/ and shows one trial's curves, or a winner against a baseline
                       in the same subplots. Experiment_Task1.py, Experiment_Task2.py and the Image_Prediction files all go
                       through it, so every plot looks the same. The Experiment files only save them
                       (show=False), no windows.
HP_LEGEND_PARAMETERS - The legend label of every HP, for all the plots of the project.
format_legend_value  - One HP value for a legend, numbers in their shorter form e.g. 1e-3.
build_hp_legend_labels - "<name>, act:gelu, lr:1e-3, ..." labels with the HPs that differ
                       between the curves (legend style of the DeepRL_TSP HPO plots).
hp_legend_text       - "act:gelu, lr:1e-3, ..." with all the HPs of one config, for the plot of one trial.
plot_validation_comparison - Validation curves of the same configs on several datasets,
                       one subplot per dataset and one shared legend on top.
plot_hp_sweep        - Validation curves of all the values tried for one HP, the best one named in the legend.
plot_bar_grid        - Grouped bars in a grid of subplots sharing the y-axis, e.g. the Task 2 test
                       error near 12:00 and elsewhere per loss function.
plot_curve_grid      - Curves over the same x in a grid of subplots sharing both axes, e.g. the Task 2
                       test error over the time of day; a curve keeps its color in every subplot.
plot_overfitting     - Training and validation loss of one trial in one plot, the epochs after the lowest
                       validation loss shaded: training still improves there while validation gets worse.
"""
import os
import re
import textwrap

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from Library_paths import project_path

# one figure per trial adds up to more than 20 open windows, which is fine here
plt.rcParams['figure.max_open_warning'] = 0

# file names of plots that a notebook also draws under its cell, e.g. the plots of the report's former appendix
# (Task1 and Task2 of the Experiment files with report_appendix=True); every other plot is only saved
SHOW_INLINE = set()


def _show_or_close(fig, output_path, show):
    ''' show: a window at the end of a run; a plot named in SHOW_INLINE goes under the notebook cell;
        any other one is closed once it is saved '''
    if show:
        plt.show(block=True)
    elif os.path.basename(output_path) in SHOW_INLINE:
        plt.show()
    else:
        plt.close(fig)


def _output_path(name, out_dir) :
    ''' where a figure is saved: name itself when absolute, otherwise inside out_dir of the project
        folder. The folder is made here when it is missing '''
    output_path = name if os.path.isabs(name) else os.path.join(project_path(out_dir), os.path.basename(name))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    return output_path


def _set_yscale( ax, yscale):
    ''' a log axis gets plain numbers on a 1, 2, 5 grid e.g. 2, 5, 10, 20, 50, 100; left alone it writes powers
        of ten only, so a range inside one power of ten would have a single label '''
    ax.set_yscale(yscale)
    if yscale == 'log' :
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
        ax.yaxis.set_minor_formatter(NullFormatter())


def _place_shared_legend(fig, handles, labels, fontsize, ncol=1, title=None, title_fontsize=None, emphasis=None):
    ''' one legend for all subplots, upper center with the compact DeepRL_TSP spacing;
        the subplots start below the legend box, so no curve hides under it
        emphasis: a line of its own under the first line of the title, slightly bigger and bold '''
    first_line, _, other_lines = (title or '').partition('\n')
    if emphasis is not None:
        title = first_line
    # a label longer than the figure goes on over two lines instead of being cut at the edge
    labels = [textwrap.fill(label, width=100) for label in labels]
    legend= fig.legend(handles, labels, loc="upper center", ncol=ncol, fontsize=fontsize, title=title,
                        title_fontsize=title_fontsize, handlelength=1.2, handletextpad=0.4, borderpad=0.25,
                        labelspacing=0.25, borderaxespad=0.3, columnspacing=1.2, alignment="center")
    # every line of a title of several lines is centered too
    legend.get_title().set_multialignment("center")
    if emphasis is not None:
        # a legend title has one font, so these lines are text boxes of their own, right under it in the legend box
        boxes = [TextArea(emphasis, textprops=dict(fontsize=title_fontsize + 1.5, fontweight="bold")),
                 TextArea(other_lines, textprops=dict(fontsize=title_fontsize, multialignment="center"))]
        for box in boxes:
            box.set_figure(fig)
        legend._legend_box.get_children()[1:1] = boxes
    fig.canvas.draw( )
    legend_height = legend.get_window_extent( fig.canvas.get_renderer()).height / fig.bbox.height
    fig.tight_layout(rect= (0, 0, 1, 1 - legend_height - 0.02))


# Begin Class LearningCurvePlot ##############################################################
class LearningCurvePlot:
    ''' Class for plotting the learning curves of one trial '''
    def __init__(self, title=None, title_fontsize=9, fontsize=8, figsize=(6.75,3.4 ), metric_label='Accuracy (%)'):
        ###### full template width and 8-9 point fonts, so the figure reads well in the report
        plt.rc('font', size=fontsize)
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=figsize)
        #loss on the left, accuracy (or the Task 2 common sense error) on the right
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_acc.set_xlabel( 'Epoch')
        self.ax_acc.set_ylabel(metric_label)
        for ax in (self.ax_loss, self.ax_acc):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
        self.title, self.title_fontsize, self.fontsize = title , title_fontsize, fontsize

    def add_curve(self, ax, x, y, label=None, ls="solid", color=None):
        ''' ax: self.ax_loss or self.ax_acc
        y: one value per epoch
        label: string to appear as label in plot legend '''
        ax.plot(x, y, label=label, linestyle=ls, color=color, marker='o',markersize=2)

    def save(self, name='test.pdf', out_dir="plots"):
        ''' name: string for filename of saved figure
            out_dir: directory to save into when ``name`` is not absolute '''
        for ax in (self.ax_loss, self.ax_acc):
            ax.grid(alpha=0.3)
        handles,labels = self.ax_loss.get_legend_handles_labels()
        _place_shared_legend(self.fig, handles, labels, self.fontsize, ncol=len(labels), title=self.title,
                             title_fontsize=self.title_fontsize)
        output_path = _output_path(name, out_dir)
        # vector pdf, so LaTeX can scale it without blur
        self.fig.savefig(output_path)
        return output_path

    def show(self, block=False):
        ''' block: True only for the last plot of the run, so every window stays open at the end '''
        plt.show(block=block)
        if not block :
            plt.pause(0.1)  # a moment for the window to draw before training goes on
# End Class LearningCurvePlot ##############################################################


def _plot_title(run_name, details=None):
    ''' Title of a plot: run_name without _ and -, apart from the assignment tag it starts with e.g. Image_Prediction_T1_2_1,
        then the details in parentheses on the next line and an empty line after them '''
    tag= re.match(r'Image_Prediction_T\d+(?:_\d+)*', run_name)
    tag = tag.group() if tag else ''
    words = re.sub(r'[_-]+', ' ', run_name[len(tag):]).strip()
    title = f"{tag} {words}".strip()
    if details is not None:
        title += f"\n({details})"
    return title + "\n"


def plot_learning_curves(run_name, train_loss=None, train_acc=None, val_loss=None, val_acc=None,
                         test_acc=None, block=False, show=True,out_dir="plots",
                         metric_name='Accuracy', metric_unit='%', hyperparams=None,
                         optimal=None, baseline= None, metric_key='acc', one_figure=False):
    ''' One value per epoch in every list; curves left as None are not drawn.
        run_name: name of the plot and of its pdf, e.g. Image_Prediction_T1_2_1_cnn_HPO_Optimal
        block: True only for the last plot of the run
        show: False just saves the pdf and closes the figure, no window pops up
        out_dir: folder of the pdf, e.g. plots/Task1/HPO
        metric_name, metric_unit: what train_acc / val_acc / test_acc hold, e.g. 'Common sense error'
        and 'min' for Task 2
        hyperparams: the HPs of this trial, written under the title in the legend box
        optimal, baseline: instead of the lists, two trials (results with their 'hyperparams') drawn in the same
        subplots so they compare directly, loss left and metric right. That makes two plots,
        <run_name>_Validation and <run_name>_Training
        metric_key: the curves of optimal and baseline are <split>_<metric_key> and their test number
        test_<metric_key>, e.g. 'acc' or 'cse'
        one_figure: with optimal and baseline, one 2x2 plot <run_name> instead of the two, training on top and
        validation below, so a report fits it in half the space '''
    # '%' sticks to the number, any other unit gets a space
    unit_text = metric_unit if metric_unit == '%' else f' {metric_unit}'
    if optimal is not None:
        # the baseline first, so it is the dashed black curve
        trials = (baseline, optimal)
        labels = build_hp_legend_labels(['Baseline', 'Optimal'], [trial['hyperparams'] for trial in trials] )
        test_text = ', '.join(f"{name} {trial[f'test_{metric_key}']:.2f}{unit_text}"
                              for name, trial in zip(('Baseline', 'Optimal'), trials))
        if one_figure:
            # the subplot titles say which split is which, so the title has no Training or Validation line
            panels = [(f'{split_name} {what}', [trial[f'{split}_{key}'] for trial in trials])
                      for split, split_name in (('train', 'Training'), ('val', 'Validation'))
                      for what, key in (('loss', 'loss'), (f'{metric_name.lower()} ({metric_unit})', metric_key))]
            return plot_validation_comparison(panels, labels, name=f"{run_name}.pdf", reference_index=0, ylabel='',
                                              out_dir=out_dir, show=show, ncols=2, figsize=(6.75, 3.9), fontsize=9,
                                              title=_plot_title(run_name, f"test {metric_name.lower()}: {test_text}"))
        paths = []
        for split, split_name in (( 'val', 'Validation'), ('train', 'Training')):
            name = f"{run_name}_{split_name}"
            paths.append(plot_validation_comparison(
                [(f'{split_name} loss', [trial[f'{split}_loss'] for trial in trials]),
                 (f'{split_name} {metric_name.lower()} ({metric_unit})',
                  [trial[f'{split}_{metric_key}'] for trial in trials])],
                labels, name=f"{name}.pdf", reference_index=0, ylabel='' , out_dir=out_dir, show=show,
                title=_plot_title(run_name, f"test {metric_name.lower()}: {test_text}"), title_emphasis=split_name ))
        return paths
    # epochs on the x-axis, test accuracy in the title when there is one
    epochs = range(1, len(train_loss) + 1)
    title = _plot_title( run_name, None if test_acc is None else f"test {metric_name.lower()} {test_acc:.2f}{unit_text}")
    if hyperparams is not None:
        title += "\n" + textwrap.fill(hp_legend_text(hyperparams), width=110)
    plot =LearningCurvePlot(title=title, metric_label=f'{metric_name} ({metric_unit})')
    # same color per split in every figure
    for ax, train_values, val_values in ((plot.ax_loss, train_loss, val_loss), (plot.ax_acc, train_acc, val_acc)):
        plot.add_curve(ax,epochs, train_values, label="Training", color="tab:blue")
        if val_values is not None:
            plot.add_curve(ax, epochs, val_values, label="Validation", color="tab:orange")
    path = plot.save(name=f"{run_name}.pdf", out_dir=out_dir)
    if show:
        plot.show(block=block)
    else:
        plt.close(plot.fig)  # saved already, so free it instead of piling up open figures
    return path


# legend of every plot, as in DeepRL_TSP: {hp: [label, show]}
HP_LEGEND_PARAMETERS = {
    "n_classes" : ["classes:", True],
    "loss_name": ["loss:", True],
    "boundary_continuity" : ["b_continuity:",True],
    "alpha": ["alpha:", True],
    "minute_head": ["m_head:", True],
    "activation": ["act:", True],
    "init_name": ["init:", True],
    "optimizer_name": ["opt:", True],
    "learning_rate": ["lr:", True],
    "momentum": ["mom:", False],
    "weight_decay": ["w_decay:", True ],
    "dropout": ["drop:", True],
    "hidden_size": ["width:", True],
    "n_hidden_layers": ["depth:", True],
    "channels": ["kernels:",True],
    "kernel_size": ["k_size:", True],
    "n_conv_layers": ["conv_depth:", True],
    "scheduler_name": ["sched:", True],
    "augmentation": ["aug:", True],
}


def format_legend_value( value):
    ''' Numbers in the shorter of their normal and scientific form (ties keep the normal one),
        e.g. 0.001 -> 1e-3 but 0.01 -> 0.01; tuples without spaces, e.g. (32, 64) -> (32,64) '''
    if isinstance(value, (list, tuple)):
        return "(" + ",".join(format_legend_value(item) for item in value) + ")"
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float) and np.isfinite(value):
        normal = np.format_float_positional(value, trim="-")
        mantissa, exponent = np.format_float_scientific(value, trim="-").split("e")
        scientific =f"{mantissa}e{int(exponent)}"
        return scientific if len(scientific) < len(normal) else normal
    return str(value )


def build_hp_legend_labels(names, configs, legend_parameters=HP_LEGEND_PARAMETERS):
    ''' One label per config, "<name>, label:value, ..." joined with ", " like the DeepRL_TSP HPO legends.
        legend_parameters: {hp: [label, show]}; an HP is in the labels only when show is True and
        its value is not the same in every config, so the legend lists just the HPs that differ '''
    shown = [(key, label ) for key, (label, show) in legend_parameters.items()
             if show and len({format_legend_value(config.get( key)) for config in configs}) > 1]
    labels= []
    for name , config in zip(names, configs ):
        parts = [str(name)] + [f"{label}{format_legend_value(config[key])}" for key, label in shown
                               if config.get( key) is not None]
        labels.append(", ".join(parts))
    return labels


def hp_legend_text(config, legend_parameters=HP_LEGEND_PARAMETERS):
    ''' All the shown HPs of one config, "label:value" joined with ", " '''
    return ", ".join(f"{label}{format_legend_value(config[key])}" for key, (label, show) in legend_parameters.items()
                     if show and config.get(key) is not None)


def plot_validation_comparison(panels, labels, name="validation_curves.pdf", reference_index=None,
                               ylabel="Validation accuracy (%)", out_dir="plots", show=False,
                               figsize=(6.75, 3.4), fontsize=8, title=None, title_emphasis=None, yscale='linear',
                               ncols=None):
    ''' panels: (title, curves) per subplot, one curve (one value per epoch) per config
        labels: one legend label per config, in the order of the curves
        reference_index: the curve drawn dashed black in every subplot, e.g. the baseline
        show: False just saves the pdf and closes the figure
        title: of the whole figure, in the legend box
        title_emphasis: a line of its own in that title, slightly bigger and bold
        yscale: 'log' when the curves span orders of magnitude, e.g. errors from 1 to 180 min
        ncols: subplots per row, e.g. 2 for a 2x2 grid of four panels; None keeps them all in one row '''
    plt.rc('font', size=fontsize)
    ncols = ncols or len(panels)
    fig, axes = plt.subplots((len(panels) + ncols - 1) // ncols, ncols, figsize=figsize, squeeze=False)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    handles= []
    for ax, (panel_title, curves) in zip(axes.flat, panels) :
        handles= []
        color_index = 0
        for i, curve in enumerate(curves):
            epochs = range(1, len(curve) + 1)
            #the same config keeps the same color in every subplot
            if i == reference_index:
                line, = ax.plot(epochs, curve, linestyle='--', color='k', marker='o', markersize=2)
            else:
                line, = ax.plot(epochs, curve, color=colors[color_index % len(colors)], marker='o', markersize= 2)
                color_index += 1
            handles.append(line)
        ax.set_title(panel_title, fontsize=fontsize+ 1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        _set_yscale(ax, yscale)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
        ax.grid(alpha=0.3)

    _place_shared_legend(fig, handles, labels, fontsize, title=title, title_fontsize=fontsize + 1,
                         emphasis=title_emphasis)
    output_path = _output_path(name, out_dir)
    fig.savefig(output_path)
    _show_or_close(fig, output_path, show)
    return output_path


def plot_hp_sweep(key, values, results, name, out_dir, metric_key='val_acc',
                  metric_label= 'Validation accuracy (%)', maximize=True):
    ''' Validation loss left and validation metric right, one curve per value tried for the HP ``key``
        results: one result per value, in the order of the values
        metric_key, maximize: the last epoch of this curve picks the value that is named Best in the legend '''
    scores= [result[metric_key][-1] for result in results]
    best = scores.index(max(scores) if maximize else min(scores))
    labels = build_hp_legend_labels(['Best' if i == best else 'Tried' for i in range(len(values))],
                                    [{key: value} for value in values])
    return plot_validation_comparison(
        [('Validation loss', [result['val_loss'] for result in results]),
         (metric_label, [result[metric_key] for result in results])],
        labels, name=name, ylabel='',out_dir=out_dir)


def _shared_legend_and_save(fig, handles, labels, name, out_dir, show, fontsize):
    ''' one legend in a single row on top of all subplots (same spacing as above), subplots below it, then save '''
    _place_shared_legend(fig, handles, labels, fontsize, ncol=len(labels))
    output_path = _output_path(name, out_dir)
    fig.savefig(output_path)
    _show_or_close(fig, output_path, show)
    return output_path


def plot_bar_grid(grid, groups, bar_labels, titles, name, ylabel='', reference=None, out_dir="plots", show=False,
                  fontsize=8, row_height=1.9, bar_colors=('tab:red', 'tab:gray')):
    ''' grid[row][col][group][bar]: bar heights, e.g. per subplot the test error of every loss function (groups,
        the x tick labels) near 12:00 and elsewhere (bars, in the legend)
        titles[row][col]: subplot titles; the subplots share the y-axis, so their bars compare directly
        reference: (y, label) dotted gray line in every subplot, e.g. the error of random guessing '''
    plt.rc('font', size=fontsize)
    n_rows, n_cols = len(grid), len(grid[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.75, 0.6 + row_height * n_rows), sharey=True, squeeze=False)
    positions = np.arange(len(groups))
    width = 0.8 / len( bar_labels)
    # room above the tallest bar for its number
    top = max(max(bars) for row in grid for panel in row for bars in panel)
    if reference is not None :
        top = max(top, reference[0])
    handles= []
    for r in range(n_rows) :
        for c in range(n_cols):
            ax =axes[r][c]
            handles= []
            for b in range(len(bar_labels)) :
                offset = (b - (len(bar_labels) - 1) / 2) * width
                bars = ax.bar(positions + offset, [grid[r][c][g][b] for g in range(len(groups))], width,
                              color=bar_colors[b % len(bar_colors)])
                ax.bar_label(bars, fmt='%.0f', fontsize=fontsize - 1, padding=1)
                handles.append( bars)
            if reference is not None :
                handles.append(ax.axhline(reference[0],color='0.4', linestyle=':', linewidth=1))
            ax.set_xticks(positions, groups)
            ax.set_ylim(0, top * 1.12)
            ax.set_title(titles[r][c], fontsize=fontsize + 1)
            if c == 0 :
                ax.set_ylabel(ylabel)
            ax.grid( axis='y', alpha=0.3)
            ax.set_axisbelow(True)
    labels = list(bar_labels) + ([reference[1]] if reference is not None else [])
    return _shared_legend_and_save(fig, handles, labels, name, out_dir, show, fontsize)


def plot_curve_grid(grid, x, labels, titles, name, xlabel='', ylabel='', xticks=None, xlim=None, reference=None,
                    shade=None, out_dir="plots", show=False, fontsize=8, row_height=1.9, yscale='linear'):
    ''' grid[row][col]: one curve (one value per x) per label; a label keeps its color in every subplot
        titles[row][col]: subplot titles; the subplots share both axes
        xticks: (positions, texts); reference: (y, label) dotted gray line, e.g. random guessing
        shade: (label, [(x0, x1), ...]) x ranges drawn light red, e.g. the times near 12:00
        yscale: 'log' when the curves span orders of magnitude '''
    plt.rc('font', size=fontsize)
    n_rows, n_cols = len(grid), len(grid[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.75, 0.6 + row_height * n_rows), sharex=True, sharey=True,
                             squeeze=False)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    handles= []
    for r in range(n_rows) :
        for c in range(n_cols):
            ax =axes[r][c]
            handles= []
            for i, curve in enumerate(grid[r][c]):
                line, = ax.plot(x, curve, color=colors[i % len(colors)], marker='o', markersize=2 )
                handles.append(line)
            if reference is not None :
                handles.append(ax.axhline(reference[0],color='0.4', linestyle=':', linewidth=1))
            if shade is not None :
                for x0, x1 in shade[1]:
                    span = ax.axvspan(x0, x1, color='tab:red', alpha=0.12, linewidth=0)
                handles.append(span)
            if xticks is not None :
                ax.set_xticks( *xticks)
            if xlim is not None:
                ax.set_xlim(*xlim)
            _set_yscale(ax, yscale)
            ax.set_title(titles[r][c], fontsize=fontsize + 1)
            if r == n_rows -1:
                ax.set_xlabel(xlabel)
            if c == 0 :
                ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    legend_labels = (list(labels) + ([reference[1]] if reference is not None else [] )
                     + ( [shade[0]] if shade is not None else []))
    return _shared_legend_and_save(fig, handles, legend_labels, name, out_dir,show, fontsize)


def plot_overfitting(run_name, trial, out_dir="plots", show=False, fontsize=8, figsize=(6.75, 3.0), yscale='linear'):
    ''' Training and validation loss of one trial in the same plot, to show overfitting
        trial: a result with its 'hyperparams', what run_task1_trial and run_task2_trial give back
        The epochs after the lowest validation loss are shaded red: there the training loss still goes down
        but the validation loss goes up again, so the network learns its own training images by heart
        instead of what carries over to new images
        yscale: 'log' when a spike of the validation loss would squeeze the rest of the curves '''
    train_loss, val_loss = trial['train_loss'], trial['val_loss']
    epochs = range(1, len(train_loss) + 1)
    # epoch index of the lowest validation loss, the best network early stopping on the loss would keep
    lowest = int(np.argmin(val_loss))

    plt.rc('font', size=fontsize)
    fig, ax = plt.subplots(figsize=figsize)
    handles = [ax.plot(epochs, train_loss, color='tab:blue', marker='o', markersize=2)[0],
               ax.plot(epochs, val_loss, color='tab:orange', marker='o', markersize=2)[0]]
    labels = ['Training loss', 'Validation loss']
    if lowest < len(val_loss) - 1:
        handles.append(ax.axvspan(lowest + 1, len(val_loss), color='tab:red', alpha=0.12, linewidth=0))
        labels.append(f'Overfitting (after epoch {lowest + 1})')
        details = (f"after epoch {lowest + 1}: training loss {train_loss[lowest]:.3f} → {train_loss[-1]:.3f}, "
                   f"validation loss {val_loss[lowest]:.3f} → {val_loss[-1]:.3f}")
    else:
        # nothing to shade, the plot still comes out so it is clear the run did not overfit
        details = "lowest validation loss at the last epoch, no overfitting yet"
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    _set_yscale(ax, yscale)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
    ax.grid(alpha=0.3)

    # the title lines wrap at the width of the figure, 110 characters at the full 6.75 inches
    wrap = int(110 * figsize[0] / 6.75)
    title = (_plot_title(run_name, textwrap.fill(details, width=wrap)) + "\n"
             + textwrap.fill(hp_legend_text(trial['hyperparams']), width=wrap))
    # a plot one report column wide has no room for the labels side by side
    _place_shared_legend(fig, handles, labels, fontsize, ncol=len(labels) if figsize[0] > 5 else 1, title=title,
                         title_fontsize=fontsize + 1)
    output_path = _output_path(f"{run_name}.pdf", out_dir)
    fig.savefig(output_path)
    if show:
        plt.show(block=True)
    else:
        plt.close(fig)
    return output_path
