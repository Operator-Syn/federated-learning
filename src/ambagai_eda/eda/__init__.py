"""Exploratory analysis of the processed station-medicine-month table.

The EDA notebook (``notebooks/01-lrd-eda.ipynb``) holds configuration and calls; the work is here,
one concern per module:

``load``       read what ``ambagai data build`` and ``ambagai data report`` wrote, nothing earlier
``reconcile``  compare the notebook's counts with the data report and stop on a difference
``coverage``   what was recorded: fields, medicines, months, relabelled bands, stations
``levels``     the demand levels under the Chapter 3 rule, and the checks around that rule
``figures``    one function per figure, each returning an unshown figure
``render``     Markdown tables, worked arithmetic examples and the list of findings

Labels, splits, tiers and characterization come from ``ambagai.data`` and
``ambagai.availability``. Nothing here restates a rule that the pipeline already implements.
Stations appear by ``station_id`` only, because partner station names stay out of outputs.
"""
