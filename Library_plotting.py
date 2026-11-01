"""
Library_plotting.py - Plotting class for the learning curves of a trial.

Contents
--------
LearningCurvePlot    - Loss and accuracy learning curves of one trial, side by side.
plot_learning_curves - Draws, saves to plots/ and shows one trial's curves. Experiment.py
                       and the A1 files all go through it, so every plot looks the same.
                       Experiment.py only saves them (show=False), no windows.
format_legend_value  - One HP value for a legend, numbers in their shorter form e.g. 1e-3.
build_hp_legend_labels - "<name>, act:gelu, lr:1e-3, ..." labels with the HPs that differ
                       between the curves (legend style of the DeepRL_TSP HPO plots).
plot_validation_comparison - Validation curves of the same configs on several datasets,
                       one subplot per dataset and one shared legend on top.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# one figure per trial adds up to more than 20 open windows, which is fine here
plt.rcParams['figure.max_open_warning'] = 0


# Begin Class LearningCurvePlot ##############################################################
class LearningCurvePlot:
    ''' Class for plotting the learning curves of one trial '''
    def __init__(self, title=None, title_fontsize=9, fontsize=8, figsize=(6.75, 2.6), metric_label='Accuracy (%)'):
        ###### full template width and 8-9 point fonts, so the figure reads well in the report
        plt.rc('font', size=fontsize)
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=figsize)
        # loss on the left, accuracy (or the Task 2 common sense error) on the right
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_acc.set_xlabel('Epoch')
        self.ax_acc.set_ylabel(metric_label)
        for ax in (self.ax_loss, self.ax_acc):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
        if title is not None:
            self.fig.suptitle(title, fontsize=title_fontsize)

    def add_curve(self, ax, x, y, label=None, ls="solid", color=None):
        ''' ax: self.ax_loss or self.ax_acc
        y: one value per epoch
        label: string to appear as label in plot legend '''
        ax.plot(x, y, label=label, linestyle=ls, color=color, marker='o', markersize=2)

    def save(self, name='test.pdf', out_dir="plots"):
        ''' name: string for filename of saved figure
            out_dir: directory to save into when ``name`` is not absolute '''
        for ax in (self.ax_loss, self.ax_acc):
            ax.legend(loc="best")
            ax.grid(alpha=0.3)
        self.fig.tight_layout()
        output_path = name
        if not os.path.isabs(name):
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, os.path.basename(name))
        # vector pdf, so LaTeX can scale it without blur
        self.fig.savefig(output_path)
        return output_path

    def show(self, block=False):
        ''' block: True only for the last plot of the run, so every window stays open at the end '''
        plt.show(block=block)
        if not block:
            plt.pause(0.1)  # a moment for the window to draw before training goes on
# End Class LearningCurvePlot ##############################################################


def plot_learning_curves(run_name, train_loss, train_acc, val_loss=None, val_acc=None,
                         test_acc=None, block=False, show=True, out_dir="plots",
                         metric_name='Accuracy', metric_unit='%'):
    ''' One value per epoch in every list; curves left as None are not drawn.
        block: True only for the last plot of the run
        show: False just saves the pdf and closes the figure, no window pops up
        out_dir: folder of the pdf, e.g. plots/Task1/HPO for the Task 1 HP sweep trials
        metric_name, metric_unit: what train_acc / val_acc / test_acc hold, e.g. 'Common sense error'
        and 'min' for Task 2 '''
    # epochs on the x-axis, test accuracy in the title when there is one
    epochs = range(1, len(train_loss) + 1)
    # '%' sticks to the number, any other unit gets a space
    unit_text = metric_unit if metric_unit == '%' else f' {metric_unit}'
    title = run_name if test_acc is None else f"{run_name} (test {metric_name.lower()} {test_acc:.2f}{unit_text})"
    plot = LearningCurvePlot(title=title, metric_label=f'{metric_name} ({metric_unit})')
    # same color per split in every figure
    for ax, train_values, val_values in ((plot.ax_loss, train_loss, val_loss), (plot.ax_acc, train_acc, val_acc)):
        plot.add_curve(ax, epochs, train_values, label="Training", color="tab:blue")
        if val_values is not None:
            plot.add_curve(ax, epochs, val_values, label="Validation", color="tab:orange")
    path = plot.save(name=f"{run_name}.pdf", out_dir=out_dir)
    if show:
        plot.show(block=block)
    else:
        plt.close(plot.fig)  # saved already, so free it instead of piling up open figures
    return path


def format_legend_value(value):
    ''' Numbers in the shorter of their normal and scientific form (ties keep the normal one),
        e.g. 0.001 -> 1e-3 but 0.01 -> 0.01; tuples without spaces, e.g. (32, 64) -> (32,64) '''
    if isinstance(value, (list, tuple)):
        return "(" + ",".join(format_legend_value(item) for item in value) + ")"
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float) and np.isfinite(value):
        normal = np.format_float_positional(value, trim="-")
        mantissa, exponent = np.format_float_scientific(value, trim="-").split("e")
        scientific = f"{mantissa}e{int(exponent)}"
        return scientific if len(scientific) < len(normal) else normal
    return str(value)


def build_hp_legend_labels(names, configs, legend_parameters):
    ''' One label per config, "<name>, label:value, ..." joined with ", " like the DeepRL_TSP HPO legends.
        legend_parameters: {hp: [label, show]}; an HP is in the labels only when show is True and
        its value is not the same in every config, so the legend lists just the HPs that differ '''
    shown = [(key, label) for key, (label, show) in legend_parameters.items()
             if show and len({format_legend_value(config.get(key)) for config in configs}) > 1]
    labels = []
    for name, config in zip(names, configs):
        parts = [str(name)] + [f"{label}{format_legend_value(config[key])}" for key, label in shown
                               if config.get(key) is not None]
        labels.append(", ".join(parts))
    return labels


def plot_validation_comparison(panels, labels, name="transfer_validation_curves.pdf", reference_index=None,
                               ylabel="Validation accuracy (%)", out_dir="plots", show=False,
                               figsize=(6.75, 3.4), fontsize=8):
    ''' panels: (title, curves) per subplot, one curve (one value per epoch) per config
        labels: one legend label per config, in the order of the curves
        reference_index: the curve drawn dashed black in every subplot, e.g. the baseline
        show: False just saves the pdf and closes the figure '''
    plt.rc('font', size=fontsize)
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, squeeze=False)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    handles = []
    for ax, (title, curves) in zip(axes[0], panels):
        handles = []
        color_index = 0
        for i, curve in enumerate(curves):
            epochs = range(1, len(curve) + 1)
            # the same config keeps the same color in every subplot
            if i == reference_index:
                line, = ax.plot(epochs, curve, linestyle='--', color='k', marker='o', markersize=2)
            else:
                line, = ax.plot(epochs, curve, color=colors[color_index % len(colors)], marker='o', markersize=2)
                color_index += 1
            handles.append(line)
        ax.set_title(title, fontsize=fontsize + 1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
        ax.grid(alpha=0.3)

    # one legend for all subplots, upper center with the compact DeepRL_TSP spacing
    legend = fig.legend(handles, labels, loc="upper center", fontsize=fontsize, handlelength=1.2,
                        handletextpad=0.4, borderpad=0.25, labelspacing=0.25, borderaxespad=0.3)
    # the subplots start below the legend box, so no curve hides under it
    fig.canvas.draw()
    legend_height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_height - 0.02))

    output_path = name
    if not os.path.isabs(name):
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, os.path.basename(name))
    fig.savefig(output_path)
    if show:
        plt.show(block=True)
    else:
        plt.close(fig)
    return output_path
