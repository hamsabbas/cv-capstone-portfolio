"""Geometry of the bubble sheet, shared by the sheet generator and the grader.
All positions are in millimetres on an A4 page (210 x 297 mm)."""
PAGE_W, PAGE_H = 210.0, 297.0
MARKER = 12.0                                   # black corner squares, side in mm
MARKER_CENTERS = [(20, 20), (190, 20), (190, 277), (20, 277)]   # TL, TR, BR, BL
N_QUESTIONS = 20
OPTIONS = "ABCD"
BUBBLE_R = 3.6                                  # bubble radius in mm
COL_X0 = [45.0, 125.0]                          # x of option A in each column
ROW_Y0, ROW_DY, OPT_DX = 85.0, 17.0, 11.0       # first row y, row spacing, option spacing


def bubble_center(q, opt):
    """Centre (mm) of bubble `opt` (0..3) for question `q` (0..19)."""
    col, row = divmod(q, 10)
    return COL_X0[col] + opt * OPT_DX, ROW_Y0 + row * ROW_DY
