"""Shared progress display for data preparation and training."""


def progress_options():
    return dict(ncols=None, dynamic_ncols=False, mininterval=1.0,
                maxinterval=3.0, miniters=1, ascii=True,
                bar_format="{desc} {n_fmt}/{total_fmt} {elapsed}{postfix}")
