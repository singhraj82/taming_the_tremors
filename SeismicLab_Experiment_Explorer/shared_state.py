"""Runtime context populated by app.py before tab modules render.

Tab modules import the values they need inside render_tab(), after app.py
has initialized this module. Keeping this module lightweight avoids circular
imports between app.py and the tab modules.
"""
