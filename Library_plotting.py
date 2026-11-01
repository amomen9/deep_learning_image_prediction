"""
Library_plotting.py - Plotting class for the learning curves of a trial.

Contents
--------
LearningCurvePlot    - Loss and accuracy learning curves of one trial, side by side.
plot_learning_curves - Draws, saves to plots/ and shows one trial's curves. Experiment.py
                       and the A1 files all go through it, so every plot looks the same.
                       Experiment.py only saves them (show=False), no windows.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# one figure per trial adds up to more than 20 open windows, which is fine here
plt.rcParams['figure.max_open_warning'] = 0


# Begin Class LearningCurvePlot ##############################################################
class LearningCurvePlot:
    ''' Class for plotting the learning curves of one trial '''
    def __init__(self, title=None, title_fontsize=9, fontsize=8, figsize=(6.75, 2.6)):
        ###### full template width and 8-9 point fonts, so the figure reads well in the report
        plt.rc('font', size=fontsize)
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=figsize)
        # loss on the left, accuracy on the right
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_acc.set_xlabel('Epoch')
        self.ax_acc.set_ylabel('Accuracy (%)')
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
                         test_acc=None, block=False, show=True):
    ''' One value per epoch in every list; curves left as None are not drawn.
        block: True only for the last plot of the run
        show: False just saves the pdf and closes the figure, no window pops up '''
    # epochs on the x-axis, test accuracy in the title when there is one
    epochs = range(1, len(train_loss) + 1)
    title = run_name if test_acc is None else f"{run_name} (test accuracy {test_acc:.2f}%)"
    plot = LearningCurvePlot(title=title)
    # same color per split in every figure
    for ax, train_values, val_values in ((plot.ax_loss, train_loss, val_loss), (plot.ax_acc, train_acc, val_acc)):
        plot.add_curve(ax, epochs, train_values, label="Training", color="tab:blue")
        if val_values is not None:
            plot.add_curve(ax, epochs, val_values, label="Validation", color="tab:orange")
    path = plot.save(name=f"{run_name}.pdf")
    if show:
        plot.show(block=block)
    else:
        plt.close(plot.fig)  # saved already, so free it instead of piling up open figures
    return path
