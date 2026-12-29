"""Validation check 4: every mechanism behaves as its paper says (Ch3 3.5.5, issue #96).

There is no training and no real data here, only made-up stations:

* :mod:`.stages` makes the stations and says who is online in every round.
* :mod:`.play` lets a mechanism of the simulator play a stage and writes down what it did.
* :mod:`.paper` holds the equations of the papers, written a second time.
* :mod:`.subjects` puts the settings of the three papers beside those of the study.
* :mod:`.judge_f3ast`, :mod:`.judge_rbcs_f` and :mod:`.judge_e3cs` compare the two, one rule each.
* :mod:`.faults` breaks every mechanism on purpose, to show that the rules notice.
* :mod:`.run` does it all, and :mod:`.report` and :mod:`.figure` write it down.
"""
