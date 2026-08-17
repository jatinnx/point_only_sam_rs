"""E4 — E3 + prototype regularisation + memory bank.

Pseudo pixels that pass the gate feed a per-class FIFO memory bank (fixed
capacity); the bank mean updates the class prototypes (EMA). A cosine
regularisation loss aligns the student's features of confident pseudo pixels
with the (detached) class prototypes.
"""
from dataclasses import replace

from e3_teacher_student import CONFIG as E3

CONFIG = replace(E3, experiment="E4", use_proto_reg=True)
