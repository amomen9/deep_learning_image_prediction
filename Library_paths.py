"""
Library_paths.py - Where the project saves its files.

project_path gives the full path of something inside the project folder, so whatever is
saved ends up there no matter which folder the script was started from.
"""
import os

# this file sits in the project folder
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def project_path(*parts):
    ''' e.g. project_path("plots", "Task1") -> <project folder>/plots/Task1 '''
    return os.path.join(PROJECT_DIR, *parts)
